"""Stream module weights from safetensors files to the GPU, unit by unit.

A *unit* is a module (a transformer block, a text-encoder layer, the VAE decoder)
whose parameters are copied verbatim from the checkpoint bytes into a GPU buffer
and bound as views just before the module runs. The module's own forward code is
untouched; only where its weights live changes.

Data path for a streamed unit::

    file --(pread, optionally O_DIRECT)--> pinned staging --(copy stream)--> GPU slot

A background thread reads units in the order they will run and copies them on a
dedicated CUDA stream, so transfers overlap computation on the default stream.
Events order every reuse: a slot is overwritten only after the compute stream has
finished with it, and a staging buffer only after its copies completed. An
optional pinned RAM cache keeps the bytes of some units to skip the disk.
"""

import collections
import os
import threading
import time

import torch

FILE_ALIGN = 4096  # O_DIRECT offset, length and buffer alignment
DEVICE_ALIGN = 256  # each tensor starts at a 256-byte boundary in its GPU buffer
MERGE_GAP = 1 << 20  # read across gaps up to 1 MiB between a unit's tensors


def _round_up(value, multiple):
    return (value + multiple - 1) // multiple * multiple


def _owner(module, dotted):
    *path, attribute = dotted.split(".")
    for element in path:
        module = getattr(module, element)
    return module, attribute


class Unit:
    """The parameters of one module and where their bytes are in the checkpoint."""

    def __init__(self, name, module, refs_by_parameter, partial=False):
        self.name = name
        self.module = module
        self.entries = []
        for parameter_name, ref in refs_by_parameter.items():
            owner, attribute = _owner(module, parameter_name)
            current = owner._parameters[attribute]
            if tuple(current.shape) != ref.shape or current.dtype != ref.dtype:
                raise ValueError(f"{name}.{parameter_name}: model {tuple(current.shape)} {current.dtype}, "
                                 f"checkpoint {ref.shape} {ref.dtype}")
            self.entries.append((owner, attribute, ref, current))
        missing = {n for n, _ in module.named_parameters()} - set(refs_by_parameter)
        if missing and not partial:
            raise ValueError(f"{name}: parameters without checkpoint tensors: {sorted(missing)}")

        offset, self.device_offsets = 0, []
        for _, _, ref, _ in self.entries:
            offset = _round_up(offset, DEVICE_ALIGN)
            self.device_offsets.append(offset)
            offset += ref.nbytes
        self.device_bytes = offset

        # File spans: per file, tensor ranges merged when the gap is small, aligned for O_DIRECT.
        by_file = {}
        for _, _, ref, _ in self.entries:
            by_file.setdefault(ref.path, []).append((ref.offset, ref.offset + ref.nbytes))
        self.spans, host = [], 0  # (path, aligned file offset, aligned length, host offset)
        for path, ranges in by_file.items():
            merged = []
            for low, high in sorted(ranges):
                if merged and low - merged[-1][1] <= MERGE_GAP:
                    merged[-1][1] = max(merged[-1][1], high)
                else:
                    merged.append([low, high])
            for low, high in merged:
                start = low // FILE_ALIGN * FILE_ALIGN
                length = _round_up(high, FILE_ALIGN) - start
                self.spans.append((path, start, length, host))
                host += length
        self.host_bytes = host
        self.host_offsets = []
        for _, _, ref, _ in self.entries:
            for path, start, length, host_offset in self.spans:
                if path == ref.path and start <= ref.offset and ref.offset + ref.nbytes <= start + length:
                    self.host_offsets.append(host_offset + ref.offset - start)
                    break
            else:
                raise AssertionError(f"{ref.name} outside the spans of {name}")
        self.weight_bytes = sum(ref.nbytes for _, _, ref, _ in self.entries)

    def bind(self, buffer):
        for (owner, attribute, ref, _), offset in zip(self.entries, self.device_offsets):
            view = buffer[offset:offset + ref.nbytes].view(ref.dtype).view(ref.shape)
            owner._parameters[attribute] = torch.nn.Parameter(view, requires_grad=False)

    def unbind(self):
        for owner, attribute, _, placeholder in self.entries:
            owner._parameters[attribute] = placeholder


class Stats:
    def __init__(self):
        self.disk_bytes = 0
        self.disk_seconds = 0.0
        self.cache_bytes = 0
        self.h2d_bytes = 0
        self.wait_seconds = 0.0  # compute thread blocked waiting for a unit
        self.units_streamed = 0
        self.units_synchronous = 0

    def as_dict(self):
        return {k: round(v, 3) if isinstance(v, float) else v for k, v in vars(self).items()}


class Reader:
    """Reads unit bytes from the checkpoint files into host buffers."""

    def __init__(self, io="direct"):
        if io not in ("direct", "buffered"):
            raise ValueError(io)
        self.io = io
        self.descriptors = {}
        self.sizes = {}
        self.lock = threading.Lock()

    def _descriptor(self, path):
        with self.lock:
            if path not in self.descriptors:
                flags = os.O_RDONLY
                if self.io == "direct":
                    flags |= os.O_DIRECT
                self.descriptors[path] = os.open(path, flags)
                self.sizes[path] = os.path.getsize(path)
            return self.descriptors[path]

    def read(self, unit, host, stats):
        """Fill ``host`` (pinned uint8 tensor, page aligned) with the unit's spans."""
        array = host.numpy()
        started = time.perf_counter()
        for path, start, length, host_offset in unit.spans:
            descriptor = self._descriptor(path)
            view = memoryview(array[host_offset:host_offset + length])
            done = 0
            while done < length:
                count = os.preadv(descriptor, [view[done:]], start + done)
                if count <= 0:
                    if start + done >= self.sizes[path]:
                        break  # aligned span past the end of the file
                    raise OSError(f"short read from {path} at {start + done}")
                done += count
            stats.disk_bytes += done
        stats.disk_seconds += time.perf_counter() - started

    def close(self):
        for descriptor in self.descriptors.values():
            os.close(descriptor)
        self.descriptors.clear()


def copy_unit(unit, host, device):
    """Queue the per-tensor host-to-device copies on the current stream."""
    for (_, _, ref, _), host_offset, device_offset in zip(unit.entries, unit.host_offsets, unit.device_offsets):
        device[device_offset:device_offset + ref.nbytes].copy_(host[host_offset:host_offset + ref.nbytes],
                                                               non_blocking=True)


class HostPool:
    """Pinned staging buffers plus an optional pinned cache of unit bytes."""

    def __init__(self, buffer_bytes, count, cache_bytes=0):
        self.buffers = [torch.empty(buffer_bytes, dtype=torch.uint8, pin_memory=True) for _ in range(count)]
        self.events = [None] * count
        self.next = 0
        self.cache = {}
        self.cache_budget = cache_bytes
        self.cache_used = 0

    def staging(self):
        index = self.next
        self.next = (self.next + 1) % len(self.buffers)
        if self.events[index] is not None:
            self.events[index].synchronize()
            self.events[index] = None
        return index, self.buffers[index]

    def cached(self, unit):
        return self.cache.get(unit.name)

    def maybe_cache(self, unit, host):
        if unit.name in self.cache or self.cache_used + unit.host_bytes > self.cache_budget:
            return
        copy = torch.empty(unit.host_bytes, dtype=torch.uint8, pin_memory=True)
        copy.copy_(host[:unit.host_bytes])
        self.cache[unit.name] = copy
        self.cache_used += unit.host_bytes


class Engine:
    """Shared reader, host buffers, copy stream and statistics."""

    def __init__(self, max_host_bytes, io="direct", staging_count=2, cache_bytes=0):
        self.reader = Reader(io)
        self.host = HostPool(max_host_bytes, staging_count, cache_bytes)
        self.copy_stream = torch.cuda.Stream()
        self.stats = Stats()
        self.lock = threading.Lock()  # host buffers are shared by the loader and synchronous loads

    def fetch(self, unit):
        """Host tensor with the unit bytes and the staging index to guard, if any."""
        cached = self.host.cached(unit)
        if cached is not None:
            self.stats.cache_bytes += unit.host_bytes
            return cached, None
        index, buffer = self.host.staging()
        self.reader.read(unit, buffer, self.stats)
        self.host.maybe_cache(unit, buffer)
        return buffer, index

    def load_resident(self, unit):
        """Synchronously copy a unit into its own GPU buffer and bind it."""
        buffer = torch.empty(unit.device_bytes, dtype=torch.uint8, device="cuda")
        # The copy stream must not write the new buffer before the compute stream allocated it.
        allocated = torch.cuda.Event()
        allocated.record(torch.cuda.current_stream())
        with self.lock:
            host, index = self.fetch(unit)
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(allocated)
                copy_unit(unit, host, buffer)
                event = torch.cuda.Event()
                event.record(self.copy_stream)
            if index is not None:
                self.host.events[index] = event
        torch.cuda.current_stream().wait_event(event)
        self.stats.h2d_bytes += unit.weight_bytes
        unit.bind(buffer)
        return buffer

    def close(self):
        self.reader.close()


class Slot:
    def __init__(self, nbytes):
        self.buffer = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
        # Recorded on the compute stream when the last user finished (and, initially,
        # once the allocation is ordered before any copy into it).
        self.free_event = torch.cuda.Event()
        self.free_event.record(torch.cuda.current_stream())


class StreamPhase:
    """Streams a sequence of units through a few GPU slots with a loader thread.

    ``extend`` appends units in the order they will be acquired. ``acquire`` (from a
    forward pre-hook) waits for the unit and binds it; ``release`` (forward hook)
    hands its slot back once the compute stream is done with it. A unit acquired
    out of the planned order is loaded synchronously instead.
    """

    def __init__(self, engine, units, slot_count):
        self.engine = engine
        slot_bytes = max(unit.device_bytes for unit in units)
        self.slots = [Slot(slot_bytes) for _ in range(slot_count)]
        self.free = collections.deque(self.slots)
        self.plan = collections.deque()
        self.loaded = collections.deque()  # (unit, slot, event) in plan order
        self.inflight = None  # taken from the plan, not yet in loaded
        self.active = {}
        self.condition = threading.Condition()
        self.stopping = False
        self.error = None
        self.thread = threading.Thread(target=self._run, name="weight-loader", daemon=True)
        self.thread.start()

    def extend(self, units):
        with self.condition:
            self.plan.extend(units)
            self.condition.notify_all()

    def _next_job(self):
        with self.condition:
            while not self.stopping and not (self.plan and self.free):
                self.condition.wait()
            if self.stopping:
                return None, None
            self.inflight = self.plan.popleft()
            return self.inflight, self.free.popleft()

    def _run(self):
        engine = self.engine
        try:
            # Inference mode is thread local; slots may be inference tensors.
            with torch.inference_mode():
                self._load_loop(engine)
        except BaseException as error:  # surfaced to the compute thread
            with self.condition:
                self.error = error
                self.condition.notify_all()

    def _load_loop(self, engine):
        while True:
            unit, slot = self._next_job()
            if unit is None:
                return
            with engine.lock:
                host, index = engine.fetch(unit)
                with torch.cuda.stream(engine.copy_stream):
                    engine.copy_stream.wait_event(slot.free_event)
                    copy_unit(unit, host, slot.buffer)
                    event = torch.cuda.Event()
                    event.record(engine.copy_stream)
                if index is not None:
                    engine.host.events[index] = event
            engine.stats.h2d_bytes += unit.weight_bytes
            engine.stats.units_streamed += 1
            with self.condition:
                self.loaded.append((unit, slot, event))
                self.inflight = None
                self.condition.notify_all()

    def acquire(self, unit):
        started = time.perf_counter()
        with self.condition:
            while True:
                if self.error is not None:
                    raise RuntimeError("weight loader failed") from self.error
                if self.loaded and self.loaded[0][0] is unit:
                    _, slot, event = self.loaded.popleft()
                    break
                if (self.inflight is not unit and not any(u is unit for u in self.plan)
                        and not any(u is unit for u, _, _ in self.loaded)):
                    slot, event = None, None
                    break
                if not self.condition.wait(timeout=120):
                    raise RuntimeError(
                        f"waited 120 s for {unit.name}; loaded={[u.name for u, _, _ in self.loaded]} "
                        f"plan_head={[u.name for u in list(self.plan)[:5]]} free={len(self.free)} "
                        f"active={[u.name for u in self.active]}")
        self.engine.stats.wait_seconds += time.perf_counter() - started
        if slot is None:  # not planned: load it now into a temporary buffer
            buffer = self.engine.load_resident(unit)
            self.engine.stats.units_synchronous += 1
            self.active[unit] = buffer
            return
        torch.cuda.current_stream().wait_event(event)
        unit.bind(slot.buffer)
        self.active[unit] = slot

    def release(self, unit):
        holder = self.active.pop(unit)
        unit.unbind()
        if isinstance(holder, Slot):
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream())
            holder.free_event = event
            with self.condition:
                self.free.append(holder)
                self.condition.notify_all()

    def close(self):
        with self.condition:
            self.stopping = True
            self.condition.notify_all()
        self.thread.join()
        torch.cuda.synchronize()
        for unit in list(self.active):
            self.release(unit)
        self.slots.clear()
        self.free.clear()
        self.loaded.clear()
        self.plan.clear()
