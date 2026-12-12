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
optional pinned RAM cache keeps the bytes of chosen units to skip the disk.

A compressed unit (``compress.py``, written by ``tools/convert_lossless.py``) moves
fewer bytes along that path: its compressed tensors are copied into the end of the
slot and decoded, on the copy stream, into their places at the start of the slot,
the same places and bytes as the bf16 unit's. The RAM cache keeps the compressed
bytes.

Host memory is pinned with ``cudaHostRegister`` on page-aligned anonymous
mappings rather than with torch's pinned allocator, which rounds every
allocation up to a power of two (a 362 MiB block would hold 512 MiB of RAM).
"""

import collections
import mmap
import threading
import time

import torch

from . import compress
from .fileio import PositionalFile
from .weights import PackedRef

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
    """The parameters of one module and where their bytes are in the checkpoint.

    ``scales`` (optional profile) maps parameter names stored as float8 e4m3 to
    their per-row bf16 scales. Those parameters are dequantized on the GPU into a
    shared bf16 work buffer when the unit is bound; the others are bound as views
    of the raw bytes.

    A parameter whose ref is a ``PackedRef`` is stored compressed. Its parts are
    copied into a packed region and decoded into the parameter's place: the first
    ``device_bytes`` of the buffer hold the same bytes, at the same offsets, as for
    the bf16 unit. In a streaming slot the packed region is the slot's end, and the
    slot is ``slot_bytes`` long: enough that each tensor, decoded in turn, ends
    before its own parts begin (the parts of the tensors decoded before it may be
    overwritten). A resident buffer is ``device_bytes`` long and decodes from a
    separate scratch region.
    """

    def __init__(self, name, module, refs_by_parameter, partial=False, scales=None):
        self.name = name
        self.module = module
        scales = scales or {}
        self.entries = []  # (owner, attribute, ref, placeholder, scale ref or None)
        for parameter_name, ref in refs_by_parameter.items():
            owner, attribute = _owner(module, parameter_name)
            current = owner._parameters[attribute]
            scale = scales.get(parameter_name)
            if scale is not None and isinstance(ref, PackedRef):
                raise ValueError(f"{name}.{parameter_name}: compressed and quantized")
            expected = torch.float8_e4m3fn if scale is not None else current.dtype
            if tuple(current.shape) != ref.shape or ref.dtype != expected:
                raise ValueError(f"{name}.{parameter_name}: model {tuple(current.shape)} {expected}, "
                                 f"checkpoint {ref.shape} {ref.dtype}")
            self.entries.append((owner, attribute, ref, current, scale))
        missing = {n for n, _ in module.named_parameters()} - set(refs_by_parameter)
        if missing and not partial:
            raise ValueError(f"{name}: parameters without checkpoint tensors: {sorted(missing)}")

        # Tensors at their places in the buffer: every parameter, plus the scales.
        tensors = [entry[2] for entry in self.entries] + [entry[4] for entry in self.entries if entry[4] is not None]
        offset, device_offsets = 0, {}
        for ref in tensors:
            offset = _round_up(offset, DEVICE_ALIGN)
            device_offsets[ref.name] = offset
            offset += ref.nbytes
        self.device_bytes = offset

        # Compressed tensors: their parts in the packed region, decoded in buffer order.
        packed = sorted((ref for ref in tensors if isinstance(ref, PackedRef)), key=lambda r: device_offsets[r.name])
        region, part_offsets, self.decodes, reach = 0, {}, [], 0
        for ref in packed:
            offsets = {}
            for part_name, part in zip(compress.PARTS, ref.parts):
                region = _round_up(region, DEVICE_ALIGN)
                offsets[part_name] = (region, part.nbytes)
                part_offsets[part.name] = region
                region += part.nbytes
            self.decodes.append((ref, device_offsets[ref.name], offsets))
            # Packed region of length P at slot end S: this tensor's parts start at
            # S - P + first, after the end of its output.
            reach = max(reach, device_offsets[ref.name] + ref.nbytes - offsets["lut"][0])
        self.packed_bytes = _round_up(region, DEVICE_ALIGN)
        self.slot_bytes = max(self.device_bytes, _round_up(reach + self.packed_bytes, DEVICE_ALIGN))
        raw = [part for ref in tensors for part in (ref.parts if isinstance(ref, PackedRef) else (ref,))]

        # Dequantized parameters: their place in the bf16 work buffer.
        offset, self.work_offsets = 0, {}
        for _, _, ref, _, scale in self.entries:
            if scale is not None:
                offset = _round_up(offset, DEVICE_ALIGN)
                self.work_offsets[ref.name] = offset
                offset += ref.nbytes * 2
        self.work_bytes = offset
        self.quantized = offset > 0
        # Largest temporary of a dequantization (the bf16 copy of one tensor).
        self.dequant_temp_bytes = max((ref.nbytes * 2 for _, _, ref, _, s in self.entries if s is not None),
                                      default=0)

        # File spans: per file, tensor ranges merged when the gap is small, aligned for O_DIRECT.
        by_file = {}
        for ref in raw:
            by_file.setdefault(ref.path, []).append((ref.offset, ref.offset + ref.nbytes))
        self.spans, host = [], 0  # (path, aligned file offset, aligned length, host offset)
        self.span_needed = []  # per span, the bytes that hold tensor data (the rest is alignment)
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
                self.span_needed.append(high - start)
                host += length
        self.host_bytes = host
        self.raw = []  # (ref, host offset, device offset): tensors copied to their places
        self.packed_copies = []  # (part ref, host offset, offset in the packed region)
        for ref in raw:
            for path, start, length, host_offset in self.spans:
                if path == ref.path and start <= ref.offset and ref.offset + ref.nbytes <= start + length:
                    host_at = host_offset + ref.offset - start
                    if ref.name in part_offsets:
                        self.packed_copies.append((ref, host_at, part_offsets[ref.name]))
                    else:
                        self.raw.append((ref, host_at, device_offsets[ref.name]))
                    break
            else:
                raise AssertionError(f"{ref.name} outside the spans of {name}")
        self.device_offsets = device_offsets
        self.weight_bytes = sum(ref.nbytes for ref in raw)  # bytes read and copied to the GPU

    def _view(self, buffer, ref, offset):
        return buffer[offset:offset + ref.nbytes].view(ref.dtype).view(ref.shape)

    def bind(self, buffer, work=None):
        for owner, attribute, ref, _, scale in self.entries:
            tensor = self._view(buffer, ref, self.device_offsets[ref.name])
            if scale is not None:
                if work is None:
                    raise RuntimeError(f"{self.name}: quantized unit bound without a work buffer")
                factor = self._view(buffer, scale, self.device_offsets[scale.name])
                offset = self.work_offsets[ref.name]
                out = work[offset:offset + ref.nbytes * 2].view(torch.bfloat16).view(ref.shape)
                torch.mul(tensor.to(torch.bfloat16), factor, out=out)
                tensor = out
            owner._parameters[attribute] = torch.nn.Parameter(tensor, requires_grad=False)

    def unbind(self):
        for owner, attribute, _, placeholder, _ in self.entries:
            owner._parameters[attribute] = placeholder


def spread_order(count):
    """Indices ``0..count-1`` ordered so that every prefix is spread evenly (bit reversal)."""
    bits = max(1, (count - 1).bit_length())
    return sorted(range(count), key=lambda i: (int(format(i, f"0{bits}b")[::-1], 2), i))


class PinnedBuffer:
    """Exactly ``nbytes`` of page-aligned host memory, pinned for asynchronous copies."""

    def __init__(self, nbytes):
        self.nbytes = nbytes
        self.mapping = mmap.mmap(-1, nbytes)
        self.tensor = torch.frombuffer(self.mapping, dtype=torch.uint8)
        error = torch.cuda.cudart().cudaHostRegister(self.tensor.data_ptr(), nbytes, 0)
        if int(getattr(error, "value", error)) != 0:
            self.tensor = None
            self.mapping.close()
            raise RuntimeError(f"cudaHostRegister({nbytes}) failed: {error}")

    def close(self):
        if self.tensor is None:
            return
        torch.cuda.cudart().cudaHostUnregister(self.tensor.data_ptr())
        self.tensor = None
        try:
            self.mapping.close()
        except BufferError:  # a view still exists; the mapping goes with it
            pass


class Stats:
    def __init__(self):
        self.disk_bytes = 0
        self.disk_seconds = 0.0
        self.cache_bytes = 0
        self.cache_fill_bytes = 0
        self.pin_seconds = 0.0  # cudaHostRegister of new cache entries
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
        self.files = {}
        self.lock = threading.Lock()
        self.total_bytes = 0  # since start, for the bandwidth estimate of the cache planner
        self.total_seconds = 0.0

    def _file(self, path):
        with self.lock:
            if path not in self.files:
                self.files[path] = PositionalFile(path, direct=self.io == "direct")
            return self.files[path]

    def read(self, unit, host, stats):
        """Fill ``host`` (pinned uint8 tensor, page aligned) with the unit's spans.

        The end of the file may only cut the alignment padding after the last tensor of a span:
        a file shorter than its tensors is an error, never bytes left over in a reused buffer.
        """
        array = host.numpy()
        started = time.perf_counter()
        needed_by_span = getattr(unit, "span_needed", None)
        for number, (path, start, length, host_offset) in enumerate(unit.spans):
            file = self._file(path)
            needed = needed_by_span[number] if needed_by_span is not None else min(length, file.size - start)
            view = memoryview(array[host_offset:host_offset + length])
            done = 0
            while done < length:
                count = file.readinto(view[done:], start + done)
                if count <= 0:
                    if done >= needed:
                        break  # only alignment padding is past the end of the file
                    raise OSError(f"{path} ends at byte {start + done}, before the tensor data that ends at "
                                  f"{start + needed}: the file is truncated")
                done += count
            stats.disk_bytes += done
            self.total_bytes += done
        elapsed = time.perf_counter() - started
        stats.disk_seconds += elapsed
        self.total_seconds += elapsed

    def bandwidth(self):
        """Measured read bandwidth in bytes per second, once enough has been read."""
        return self.total_bytes / self.total_seconds if self.total_bytes >= 2**30 else None

    def close(self):
        for file in self.files.values():
            file.close()
        self.files.clear()


def copy_unit(unit, host, device, packed=None):
    """Queue the per-tensor host-to-device copies on the current stream, and the decodes
    of the compressed tensors: from ``packed`` (at least ``unit.packed_bytes``), or by
    default from the end of ``device``, a slot of at least ``unit.slot_bytes``."""
    if unit.decodes:
        if packed is None:
            packed = device[unit.slot_bytes - unit.packed_bytes:unit.slot_bytes]
        for ref, host_offset, offset in unit.packed_copies:
            packed[offset:offset + ref.nbytes].copy_(host[host_offset:host_offset + ref.nbytes], non_blocking=True)
        for ref, out, offsets in unit.decodes:
            parts = {part: packed[at:at + size] for part, (at, size) in offsets.items()}
            compress.decode_into(device[out:out + ref.nbytes], parts)
    # After the decodes: in a slot, these places may overlap the packed region.
    for ref, host_offset, device_offset in unit.raw:
        device[device_offset:device_offset + ref.nbytes].copy_(host[host_offset:host_offset + ref.nbytes],
                                                               non_blocking=True)


class HostPool:
    """Pinned staging buffers, reused in turn once their copies have completed."""

    def __init__(self, buffer_bytes, count):
        self.buffers = []
        try:
            for _ in range(count):
                self.buffers.append(PinnedBuffer(buffer_bytes))
        except BaseException:  # the ones already pinned are released, not left to the collector
            self.close()
            raise
        self.events = [None] * count
        self.next = 0

    def close(self):
        for buffer in self.buffers:
            buffer.close()
        self.buffers = []

    def staging(self):
        index = self.next
        self.next = (self.next + 1) % len(self.buffers)
        if self.events[index] is not None:
            self.events[index].synchronize()
            self.events[index] = None
        return index, self.buffers[index].tensor


class Engine:
    """Shared reader, host buffers, RAM cache, copy stream and statistics.

    ``cache_plan`` names the units whose bytes are kept in pinned RAM. Each is read
    from disk straight into its own cache buffer the first time it is needed.
    """

    def __init__(self, max_host_bytes, io="direct", staging_count=2, cache_plan=()):
        self.reader = Reader(io)
        self.host = HostPool(max_host_bytes, staging_count)
        try:  # the staging is pinned now: nothing after it may leave it registered
            self.cache_plan = set(cache_plan)
            self.cache = {}
            self.copy_stream = torch.cuda.Stream()
            self.stats = Stats()
            self.lock = threading.Lock()  # host buffers are shared by the loader and synchronous loads
        except BaseException:
            self.host.close()
            raise

    def set_cache_plan(self, names):
        """Change the cached units; evicted entries are freed. Call with no copies in flight."""
        with self.lock:
            self.cache_plan = set(names)
            for name in [n for n in self.cache if n not in self.cache_plan]:
                self.cache.pop(name).close()

    @property
    def cache_bytes(self):
        return sum(buffer.nbytes for buffer in self.cache.values())

    def fetch(self, unit):
        """Host tensor with the unit bytes and the staging index to guard, if any."""
        cached = self.cache.get(unit.name)
        if cached is not None:
            self.stats.cache_bytes += unit.host_bytes
            return cached.tensor, None
        if unit.name in self.cache_plan:
            started = time.perf_counter()
            buffer = PinnedBuffer(unit.host_bytes)
            self.stats.pin_seconds += time.perf_counter() - started
            try:
                self.reader.read(unit, buffer.tensor, self.stats)
            except BaseException:  # not in the cache yet: nothing else would unpin it
                buffer.close()
                raise
            self.stats.cache_fill_bytes += unit.host_bytes
            self.cache[unit.name] = buffer
            return buffer.tensor, None
        index, buffer = self.host.staging()
        self.reader.read(unit, buffer, self.stats)
        return buffer, index

    def load_resident(self, unit, work=None, bind=True):
        """Copy a unit into its own GPU buffer, ordered before later work, and bind it.

        A compressed unit is decoded from a temporary one."""
        buffer = torch.empty(unit.device_bytes, dtype=torch.uint8, device="cuda")
        scratch = None
        if unit.decodes:
            scratch = torch.empty(unit.packed_bytes, dtype=torch.uint8, device="cuda")
        # The copy stream must not write the new buffer before the compute stream allocated it.
        allocated = torch.cuda.Event()
        allocated.record(torch.cuda.current_stream())
        with self.lock:
            host, index = self.fetch(unit)
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(allocated)
                copy_unit(unit, host, buffer, scratch)
                event = torch.cuda.Event()
                event.record(self.copy_stream)
            if index is not None:
                self.host.events[index] = event
        if scratch is not None:
            scratch.record_stream(self.copy_stream)  # freed only once the decodes are done
        torch.cuda.current_stream().wait_event(event)
        self.stats.h2d_bytes += unit.weight_bytes
        if bind:
            unit.bind(buffer, work)
        return buffer

    def close(self):
        """Unpin the RAM cache and the staging buffers and close the files. Idempotent."""
        for name in list(self.cache):
            self.cache.pop(name).close()
        self.host.close()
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

    ``residents`` are the units that stay on the GPU for the phase. The loader brings each
    one, once, at its turn in the plan, into a buffer of its own; ``arrive`` waits for it
    at its first use. So their loads too run beside the computation, instead of before it.
    """

    def __init__(self, engine, units, slot_count, residents=()):
        self.engine = engine
        self.residents = {unit: Slot(unit.device_bytes) for unit in residents}
        slot_bytes = max(unit.slot_bytes for unit in units)
        self.slots = [Slot(slot_bytes) for _ in range(slot_count)]
        self.free = collections.deque(self.slots)
        self.plan = collections.deque()
        self.loaded = collections.deque()  # (unit, slot, event) in plan order
        self.inflight = None  # taken from the plan, not yet in loaded
        self.active = {}
        self.work = None  # bf16 buffer for dequantized weights, if any unit is quantized
        self.condition = threading.Condition()
        self.stopping = False
        self.error = None
        self.thread = threading.Thread(target=self._run, name="weight-loader", daemon=True)
        self.thread.start()

    def extend(self, units):
        with self.condition:
            self.plan.extend(units)
            self.condition.notify_all()

    def _needs_slot(self, unit):
        """A resident goes to its own buffer; a compressed one is decoded from a slot."""
        return unit not in self.residents or bool(unit.decodes)

    def _next_job(self):
        with self.condition:
            while not self.stopping and not (self.plan and (self.free or not self._needs_slot(self.plan[0]))):
                self.condition.wait()
            if self.stopping:
                return None, None
            self.inflight = self.plan.popleft()
            return self.inflight, self.free.popleft() if self._needs_slot(self.inflight) else None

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
            own = self.residents.get(unit)
            with engine.lock:
                host, index = engine.fetch(unit)
                with torch.cuda.stream(engine.copy_stream):
                    for used in (own, slot):
                        if used is not None:
                            engine.copy_stream.wait_event(used.free_event)
                    if own is None:
                        copy_unit(unit, host, slot.buffer)
                    else:
                        copy_unit(unit, host, own.buffer, None if slot is None else slot.buffer)
                    event = torch.cuda.Event()
                    event.record(engine.copy_stream)
                if index is not None:
                    engine.host.events[index] = event
            engine.stats.h2d_bytes += unit.weight_bytes
            engine.stats.units_streamed += 1
            with self.condition:
                if own is not None and slot is not None:
                    self.free.append(slot)  # what follows on the copy stream runs after the decode
                self.loaded.append((unit, own or slot, event))
                self.inflight = None
                self.condition.notify_all()

    def arrive(self, unit):
        """Wait for a resident at its first use; returns its buffer."""
        slot, event = self._take(unit)
        if slot is None:
            raise RuntimeError(f"{unit.name}: a resident block outside the plan")
        torch.cuda.current_stream().wait_event(event)
        return slot.buffer

    def _take(self, unit):
        """The loaded ``unit``'s (slot, event), waited for; (None, None) when it is not planned."""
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
        return slot, event

    def acquire(self, unit):
        slot, event = self._take(unit)
        if slot is None:  # not planned: load it now into a temporary buffer
            buffer = self.engine.load_resident(unit, self.work)
            self.engine.stats.units_synchronous += 1
            self.active[unit] = buffer
            return
        torch.cuda.current_stream().wait_event(event)
        unit.bind(slot.buffer, self.work)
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

    def stop(self):
        """Stop the loader thread and wait for it; touches no GPU state. Idempotent."""
        with self.condition:
            self.stopping = True
            self.condition.notify_all()
        self.thread.join()

    def close(self):
        self.stop()
        torch.cuda.synchronize()
        for unit in list(self.active):
            self.release(unit)
        self.residents.clear()
        self.slots.clear()
        self.free.clear()
        self.loaded.clear()
        self.plan.clear()
