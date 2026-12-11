"""The exact VAE decode, planned operation by operation.

``overflow.py`` made the full-frame decode exact under any VRAM limit by letting
every allocation that does not fit fall into mapped host RAM. What landed there was
decided by PyTorch's caching allocator, and the worst case was common: a cuDNN
workspace (as large as a convolution's input plus its output, see docs/budget.md)
in host RAM, which the kernels write at 2.7 GB/s many times over.

Here the decoder runs as an explicit sequence of the same operations, and each one
places its tensors before it starts:

- cuDNN's workspace stays in VRAM whenever it fits there by itself;
- tensors needed later (the residual branch), then the operation's input, move to
  host RAM with a copy when VRAM is short;
- an output goes to VRAM if it fits beside the workspace, otherwise into mapped
  host RAM, which the next kernels read at PCIe speed.

The kernels and their arguments are those of diffusers' ``Decoder.forward``:
``F.conv2d`` is ``cudnn_convolution`` plus the bias, here with the output given
(``cudnn_convolution.out``); the nearest upsampling is a copy; SiLU and the
residual add run in place, which gives the same values. Only the addresses of the
tensors change, never the algorithms, so the result is the original's bit for bit.

Host tensors are pinned, mapped buffers outside PyTorch's allocator, so they do not
count against the VRAM cap (``torch.cuda.memory_allocated`` is VRAM only).

The decisions depend only on the shapes and the limit, so ``PlannedDecode.plan``
runs the same code without computing (``dry``): the planner gets the host RAM,
the copies and the slow convolutions of a decode before running it.
"""

import ctypes
import time
import weakref

import torch
import torch.nn.functional as F

from .overflow import OverflowPool, _cudart

MiB = 1 << 20
MARGIN = 64 * MiB  # small allocations beside the planned tensors (norm statistics)
_HOST_ALLOC_PORTABLE = 1
_HOST_ALLOC_MAPPED = 2


def _bytes(shape):
    n = 2  # bf16
    for s in shape:
        n *= s
    return n


def conv_output_shape(conv, shape):
    n, _, h, w = shape
    kh, kw = conv.kernel_size
    ph, pw = conv.padding
    sh, sw = conv.stride
    return (n, conv.out_channels, (h + 2 * ph - kh) // sh + 1, (w + 2 * pw - kw) // sw + 1)


def conv_workspace(conv, shape):
    """cuDNN's workspace for a bf16 NCHW convolution: it computes in NHWC and holds
    transposed copies of input and output (measured: docs/budget.md)."""
    return _bytes(shape) + _bytes(conv_output_shape(conv, shape))


class _HostBuffer:
    """Pinned, mapped host memory seen by PyTorch as a CUDA tensor (zero copy).
    PyTorch keeps this object alive as long as any view of the memory exists."""

    def __init__(self, memory, pointer, size):
        self.memory, self.pointer, self.size = memory, pointer, size
        self.__cuda_array_interface__ = {"shape": (size // 2,), "typestr": "<i2", "data": (pointer, False),
                                         "version": 3, "strides": None}

    def __del__(self):
        self.memory.release(self.pointer, self.size)


class HostMemory:
    """Pinned host buffers, kept for reuse during a decode: pinning costs about as
    much as copying the data, and the decoder asks for the same few sizes many times.
    A free buffer that does not fit a request is returned to the system before new
    memory is pinned, so the RAM held stays close to the RAM in use.
    ``dry``: no memory, only the bookkeeping (on meta tensors)."""

    def __init__(self, dry=False):
        self.dry = dry
        self.cuda = None if dry else _cudart()
        self.free = {}  # size -> [pointer]
        self.live = self.peak = self.pinned = 0
        self.held = self.held_peak = 0  # pinned, in use or free
        self.pointers = set()
        self.dry_ids = set()  # ids of live meta tensors standing for host buffers
        self.next_fake = 1

    def empty(self, shape):
        size = _bytes(shape)
        # Best fit among the free buffers, if not more than twice the size.
        fitting = [s for s, pointers in self.free.items() if pointers and size <= s <= 2 * size]
        if fitting:
            held = min(fitting)
            pointer = self.free[held].pop()
        else:
            self._free_all()
            held = size
            self.pinned += size
            self.held += size
            self.held_peak = max(self.held_peak, self.held)
            if self.dry:
                pointer, self.next_fake = self.next_fake, self.next_fake + 1
            else:
                p = ctypes.c_void_p()
                if self.cuda.cudaHostAlloc(ctypes.byref(p), size, _HOST_ALLOC_PORTABLE | _HOST_ALLOC_MAPPED) != 0:
                    self.cuda.cudaGetLastError()
                    raise torch.OutOfMemoryError(f"cudaHostAlloc of {size >> 20} MiB failed")
                pointer = p.value
        self.live += held
        self.peak = max(self.peak, self.live)
        if self.dry:
            tensor = torch.empty(shape, dtype=torch.bfloat16, device="meta")
            self.dry_ids.add(id(tensor))
            weakref.finalize(tensor, self._dry_release, id(tensor), pointer, held)
            return tensor
        self.pointers.add(pointer)
        buffer = _HostBuffer(self, pointer, held)
        return torch.as_tensor(buffer, device="cuda").view(torch.bfloat16)[:size // 2].view(shape)

    def owns(self, tensor):
        return id(tensor) in self.dry_ids if self.dry else tensor.data_ptr() in self.pointers

    def _dry_release(self, ident, pointer, size):
        self.dry_ids.discard(ident)
        self.release(pointer, size)

    def release(self, pointer, size):
        self.live -= size
        self.pointers.discard(pointer)
        self.free.setdefault(size, []).append(pointer)

    def _free_all(self):
        """Return the free buffers to the system (after the kernels using them)."""
        if not any(self.free.values()):
            return
        if not self.dry:
            torch.cuda.synchronize()
        for size, pointers in self.free.items():
            for pointer in pointers:
                if not self.dry:
                    self.cuda.cudaFreeHost(ctypes.c_void_p(pointer))
                self.held -= size
        self.free = {}

    def clear(self):
        self._free_all()


class Value:
    """Holder of one tensor, so that an operation can move or free it."""

    __slots__ = ("tensor",)

    def __init__(self, tensor):
        self.tensor = tensor

    def take(self):
        tensor, self.tensor = self.tensor, None
        return tensor


class PlannedDecode:
    layout = torch.contiguous_format  # of every tensor, as in the original

    def __init__(self, decoder, cap_fraction=None, dry=False):
        """``cap_fraction``: the per-process VRAM fraction the caller has set, if any.
        ``dry``: decide everything, compute nothing (see ``plan``)."""
        self.decoder = decoder
        self.cap_fraction = cap_fraction
        self.dry = dry
        self.profile = False
        self.host = HostMemory(dry)
        self.scratch = None if dry else OverflowPool()  # a workspace that does not fit in VRAM
        self.names = {m: n for n, m in decoder.named_modules()}
        self.log = []

    @classmethod
    def plan(cls, decoder, latent_shape, limit):
        """The decisions of a decode of latents of ``latent_shape`` under ``limit``,
        without computing: see ``report``."""
        planner = cls(decoder, dry=True)
        planner(torch.empty(latent_shape, dtype=torch.bfloat16, device="meta"), limit)
        return planner.report()

    # -- memory ------------------------------------------------------------------

    def used(self):
        if self.dry:
            return self.dry_device
        return torch.cuda.memory_allocated() - self.base

    def fits(self, nbytes):
        return self.used() + nbytes + MARGIN <= self.limit

    def is_host(self, tensor):
        return self.host.owns(tensor)

    def device_empty(self, shape):
        if self.dry:
            return self.track(torch.empty(shape, dtype=torch.bfloat16, device="meta"))
        return torch.empty(shape, dtype=torch.bfloat16, device="cuda", memory_format=self.layout)

    def host_empty(self, shape):
        if self.dry or self.layout == torch.contiguous_format:
            return self.host.empty(shape)
        n, c, h, w = shape
        return self.host.empty((n, h, w, c)).permute(0, 3, 1, 2)

    def workspace(self, conv, shape):
        return conv_workspace(conv, shape)

    def track(self, tensor):
        """Dry runs: count a new VRAM tensor until it is freed."""
        if self.dry:
            self.dry_device += tensor.nbytes
            weakref.finalize(tensor, self._dry_free, tensor.nbytes)
        return tensor

    def _dry_free(self, nbytes):
        self.dry_device -= nbytes

    def empty(self, shape, on_host):
        return self.host_empty(shape) if on_host else self.device_empty(shape)

    def to_host(self, tensor):
        """A copy of a device tensor in host RAM; host tensors are returned as they are."""
        if self.is_host(tensor):
            return tensor
        out = self.host_empty(tensor.shape)
        if not self.dry:
            out.copy_(tensor)
        self.moved += tensor.nbytes
        return out

    def to_device(self, tensor):
        if not self.is_host(tensor):
            return tensor
        out = self.device_empty(tensor.shape)
        if not self.dry:
            out.copy_(tensor)
        self.moved_in += tensor.nbytes
        return out

    def make_room(self, nbytes, values):
        """Move the tensors of ``values`` to host RAM, in order, until ``nbytes`` fit.
        A value is the only owner of its tensor, so the VRAM is freed at once."""
        for value in values:
            if not self.fits(nbytes) and value.tensor is not None and not self.is_host(value.tensor):
                value.tensor = self.to_host(value.tensor)

    def record(self, name, **flags):
        if self.profile and not self.dry:  # time of the previous operation (synchronizes)
            torch.cuda.synchronize()
            now = time.perf_counter()
            if self.log:
                self.log[-1]["seconds"] = round(now - self.clock, 4)
            self.clock = now
        self.log.append({"op": name, "device_MiB": self.used() >> 20, **flags})

    # -- operations ----------------------------------------------------------------
    # Each takes ``Value`` holders and owns what it consumes: a tensor moved to host
    # RAM leaves no reference behind in VRAM.

    def conv(self, conv, source, keep=()):
        """``conv(x)``, consuming ``source``. ``keep``: values needed later, which may
        move to host RAM to make room for the output and cuDNN's workspace."""
        in_shape = source.tensor.shape
        out_shape = conv_output_shape(conv, in_shape)
        out_bytes, work = _bytes(out_shape), self.workspace(conv, in_shape)
        self.make_room(out_bytes + work, [*keep, source])
        out_on_host = not self.fits(out_bytes + work)
        work_on_host = out_on_host and not self.fits(work)
        out = self.empty(out_shape, out_on_host)
        x = source.take()
        self.record(self.names[conv], in_bytes=x.nbytes, out_bytes=out_bytes, work_bytes=work,
                    in_host=self.is_host(x), out_host=out_on_host, work_host=work_on_host)
        if work_on_host:
            self.scratch_ops += 1
            self.scratch_bytes += work
            self.scratch_peak = max(self.scratch_peak, work)
            self.scratch_need = max(self.scratch_need, self.base + self.used() + work)
        if not self.dry:
            args = (conv.weight, conv.padding, conv.stride, conv.dilation, conv.groups,
                    torch.backends.cudnn.benchmark,
                    torch.backends.cudnn.deterministic or torch.are_deterministic_algorithms_enabled(),
                    torch.backends.cudnn.allow_tf32)
            if work_on_host:
                def run():  # returns nothing: the pool would copy a result out
                    torch.ops.aten.cudnn_convolution.out(x, *args, out=out)
                self.scratch_run(run, work)
            else:
                torch.ops.aten.cudnn_convolution.out(x, *args, out=out)
            if conv.bias is not None:
                out.add_(conv.bias.reshape(1, -1, 1, 1))
        del x
        return Value(out)

    def scratch_run(self, function, nbytes):
        """Run with this thread's allocations in VRAM up to the limit, then host RAM.

        PyTorch counts the pool's host segments against the device's memory (its
        per-process fraction check), so VRAM in use plus this allocation must not
        exceed the device: otherwise cuDNN would fall back to another algorithm."""
        torch.cuda.empty_cache()
        total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        if self.cap_fraction is not None and torch.cuda.memory_reserved() + nbytes + MARGIN > total:
            raise torch.OutOfMemoryError(
                f"exact decode: {nbytes >> 20} MiB of cuDNN workspace in host RAM beside "
                f"{torch.cuda.memory_reserved() >> 20} MiB in VRAM exceed the device's {total >> 20} MiB")
        if self.cap_fraction is not None:  # the pool keeps to the limit itself
            torch.cuda.set_per_process_memory_fraction(1.0)
        try:
            self.scratch.run(max(0, self.limit - self.used() - MARGIN), function)
        finally:
            if self.cap_fraction is not None:
                torch.cuda.set_per_process_memory_fraction(self.cap_fraction)

    def norm(self, norm, source, keep=(), consume=True):
        """GroupNorm then SiLU (in place), in VRAM when the output fits there."""
        nbytes = source.tensor.nbytes
        self.make_room(nbytes, [*keep, source])
        x = source.take() if consume else source.tensor
        on_host = not self.fits(nbytes)
        if self.dry:
            out = self.empty(x.shape, on_host)
        elif not on_host:
            out = F.group_norm(x, norm.num_groups, norm.weight, norm.bias, norm.eps)
        else:  # rare: not even the output fits in VRAM
            out = self.host_empty(x.shape)
            def run():  # returns nothing: the pool would copy a result out
                out.copy_(F.group_norm(x, norm.num_groups, norm.weight, norm.bias, norm.eps))
            self.scratch_run(run, nbytes)
        if not self.dry:
            F.silu(out, inplace=True)
        self.record(self.names[norm], in_bytes=nbytes, out_bytes=nbytes, in_host=self.is_host(x), out_host=on_host)
        return Value(out)

    def add(self, a, b):
        """``b + a`` (the residual sum; the same in either order), consuming both."""
        a, b = a.take(), b.take()
        if self.is_host(a) and not self.is_host(b):
            a, b = b, a
        if self.is_host(a) and self.fits(a.nbytes):  # both in host RAM: write the sum to VRAM
            out = self.device_empty(a.shape) if self.dry else torch.add(a, b)
        else:
            out = a if self.dry else a.add_(b)
        host_in = a.nbytes * self.is_host(a) + b.nbytes * self.is_host(b)
        self.record("add", in_bytes=host_in or 2 * a.nbytes, out_bytes=a.nbytes, in_host=host_in > 0,
                    out_host=self.is_host(out))
        return Value(out)

    def resnet(self, block, x):
        assert block.output_scale_factor == 1 and block.upsample is None and block.downsample is None
        assert block.time_emb_proj is None
        h = self.norm(block.norm1, x, keep=[x], consume=False)
        h = self.conv(block.conv1, h, keep=[x])
        h = self.norm(block.norm2, h, keep=[x])
        h = self.conv(block.conv2, h, keep=[x])
        if block.conv_shortcut is not None:
            x = self.conv(block.conv_shortcut, x, keep=[h])
        return self.add(h, x)

    def upsample(self, upsampler, source):
        """Nearest upsampling by 2 (a copy of each value into a 2x2 block), then the conv.
        The upsampled tensor goes straight to host RAM if the conv could not keep it in
        VRAM."""
        assert upsampler.interpolate and not upsampler.use_conv_transpose and upsampler.norm is None
        n, c, h, w = source.tensor.shape
        shape = (n, c, 2 * h, 2 * w)
        conv_needs = _bytes(conv_output_shape(upsampler.conv, shape)) + conv_workspace(upsampler.conv, shape)
        on_host = not self.fits(_bytes(shape) + conv_needs)
        up = self.empty(shape, on_host)
        x = source.take()
        if not self.dry:
            up.view(n, c, h, 2, w, 2).copy_(x[:, :, :, None, :, None].expand(n, c, h, 2, w, 2))
        self.record("upsample", in_bytes=x.nbytes, out_bytes=up.nbytes, in_host=self.is_host(x), out_host=on_host)
        del x
        return self.conv(upsampler.conv, Value(up))

    def attention(self, attention, source):
        """The mid-block attention as diffusers runs it (at 1/64 of the pixels)."""
        t = self.to_device(source.take())
        out = self.device_empty(t.shape) if self.dry else attention(t)
        self.record("mid_block.attention")
        return Value(out)

    # -- the decoder -------------------------------------------------------------------

    def __call__(self, z, limit):
        """``decoder(z)`` using at most ``limit`` bytes of VRAM beyond what is already
        allocated (the decoder weights and ``z``)."""
        assert not torch.is_grad_enabled() and not self.decoder.training
        self.limit = limit
        self.base = 0 if self.dry else torch.cuda.memory_allocated()
        self.dry_device = 0
        self.moved = self.moved_in = self.scratch_ops = self.scratch_bytes = 0
        self.scratch_peak = self.scratch_need = 0
        self.log = []
        self.host.peak = self.host.live
        self.host.held_peak = self.host.held
        self.host.pinned = 0
        self.clock = time.perf_counter()
        try:
            h = self.norm(self.decoder.conv_norm_out, self.body(self.conv(self.decoder.conv_in, Value(z.contiguous(memory_format=self.layout)))))
            out = self.to_device(self.conv(self.decoder.conv_out, h).take())  # the result leaves in VRAM
            self.record("end")
            return out
        finally:
            self.host.clear()

    def mid(self, block, x):
        x = self.resnet(block.resnets[0], x)
        for attention, resnet in zip(block.attentions, block.resnets[1:]):
            x = self.attention(attention, x)
            x = self.resnet(resnet, x)
        return x

    def body(self, x):
        x = self.mid(self.decoder.mid_block, x)
        for block in self.decoder.up_blocks:
            for resnet in block.resnets:
                x = self.resnet(resnet, x)
            if block.upsamplers is not None:
                x = self.upsample(block.upsamplers[0], x)
        return x

    def report(self):
        """What the decode did: host RAM (peak of the planned tensors, pinned during
        the decode), copies, and the bytes kernels read and wrote in host RAM."""
        ops = [e for e in self.log if "in_bytes" in e]
        return {"host_peak_bytes": self.host.held_peak, "host_live_peak_bytes": self.host.peak,
                "pinned_bytes": self.host.pinned,
                "moved_bytes": self.moved + self.moved_in,
                "host_read_bytes": sum(e["in_bytes"] for e in ops if e["in_host"]),
                "host_write_bytes": sum(e["out_bytes"] for e in ops if e["out_host"]),
                "scratch_ops": self.scratch_ops, "scratch_bytes": self.scratch_bytes,
                "scratch_peak_bytes": self.scratch_peak, "scratch_device_need_bytes": self.scratch_need,
                "device_peak_bytes": max((e["device_MiB"] for e in self.log), default=0) * MiB}


class PlannedEncode(PlannedDecode):
    """The VAE encoder (image to image), planned with the same operations:
    ``PlannedEncode(encoder)(pixels, limit)`` is diffusers' ``Encoder.forward`` bit for bit.

    diffusers' image processor makes the pixels from a numpy image, height x width x
    channels, and PyTorch keeps that layout (``channels_last``) through the encoder: cuDNN
    then runs other kernels than in the decoder, with other last bits, and needs no
    workspace for transposed copies (measured: docs/img2img.md). The same layout here."""

    layout = torch.channels_last

    def workspace(self, conv, shape):
        return 0

    def downsample(self, downsampler, source):
        """One row and one column of zeros at the bottom and the right, then the conv of stride 2."""
        assert downsampler.use_conv and downsampler.padding == 0 and downsampler.norm is None
        n, c, h, w = source.tensor.shape
        shape = (n, c, h + 1, w + 1)
        conv_needs = _bytes(conv_output_shape(downsampler.conv, shape))
        on_host = not self.fits(_bytes(shape) + conv_needs)
        padded = self.empty(shape, on_host)
        x = source.take()
        if not self.dry:
            padded[:, :, h:].zero_()
            padded[:, :, :, w:].zero_()
            padded[:, :, :h, :w].copy_(x)
        self.record("downsample", in_bytes=x.nbytes, out_bytes=padded.nbytes, in_host=self.is_host(x),
                    out_host=on_host)
        del x
        return self.conv(downsampler.conv, Value(padded))

    def body(self, x):
        for block in self.decoder.down_blocks:
            for resnet in block.resnets:
                x = self.resnet(resnet, x)
            if block.downsamplers is not None:
                x = self.downsample(block.downsamplers[0], x)
        return self.mid(self.decoder.mid_block, x)


# ---- tiles -----------------------------------------------------------------------------

# diffusers' AutoencoderKL tiling: tiles of sample_size pixels (1024 for this VAE) with
# a quarter of overlap, used when the latents are larger than one tile.
TILE_OVERLAP = 0.25


def tile_shapes(latent_h, latent_w, tile_latent):
    """Latent shapes of the decoder calls of diffusers' tiled decode, in order (the
    whole latent when it fits one tile, as diffusers then does not tile)."""
    if latent_h <= tile_latent and latent_w <= tile_latent:
        return [(latent_h, latent_w)]
    stride = int(tile_latent * (1 - TILE_OVERLAP))
    return [(min(tile_latent, latent_h - i), min(tile_latent, latent_w - j))
            for i in range(0, latent_h, stride) for j in range(0, latent_w, stride)]


def combine_reports(reports):
    """One report for several planned decodes run one after the other (the tiles):
    traffic adds up, peaks are the largest."""
    summed = ("pinned_bytes", "moved_bytes", "host_read_bytes", "host_write_bytes", "scratch_ops", "scratch_bytes")
    peaks = ("host_peak_bytes", "host_live_peak_bytes", "scratch_peak_bytes", "scratch_device_need_bytes",
             "device_peak_bytes")
    combined = {key: sum(r[key] for r in reports) for key in summed}
    combined.update({key: max(r[key] for r in reports) for key in peaks})
    return combined
