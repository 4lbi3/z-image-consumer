"""GPU allocations that never fail: device memory up to a limit, then mapped host RAM.

Used for the exact VAE decode. When VRAM runs short, PyTorch's cuDNN convolution
does not fail: it falls back to another algorithm whose workspace fits, and the
bits change (Phase 4: 1536x1536 under a 5 GiB cap). Inside ``OverflowPool.use()``
every allocation of the current device goes to a private PyTorch memory pool
whose segments come from this allocator: ``cudaMalloc`` while the device share
stays under ``device_limit``, otherwise ``cudaHostAlloc`` (pinned, mapped). With
unified addressing the host pointer is valid on the device, so the same kernels
run on it, reading and writing over PCIe: slower, but every allocation succeeds
and cuDNN keeps its first-choice algorithm.
"""

import ctypes
import os
import threading

import torch

MAX_SPLIT_MIB = 64
UNLIMITED_SPLIT_MIB = 2**44 - 1  # PyTorch's default: no limit
_HOST_ALLOC_PORTABLE = 1
_HOST_ALLOC_MAPPED = 2


def _cudart():
    names = (["cudart64_13.dll", "cudart64_12.dll"] if os.name == "nt"
             else ["libcudart.so.13", "libcudart.so.12"])
    for name in names:
        try:
            lib = ctypes.CDLL(name)
        except OSError:
            continue
        pointer = ctypes.POINTER(ctypes.c_void_p)
        lib.cudaMalloc.argtypes = [pointer, ctypes.c_size_t]
        lib.cudaFree.argtypes = [ctypes.c_void_p]
        lib.cudaHostAlloc.argtypes = [pointer, ctypes.c_size_t, ctypes.c_uint]
        lib.cudaFreeHost.argtypes = [ctypes.c_void_p]
        lib.cudaGetLastError.argtypes = []
        return lib
    raise OSError(f"CUDA runtime library not found (tried {names})")


def _set_allocator_settings(settings):
    setter = getattr(torch._C, "_accelerator_setAllocatorSettings", None)
    if setter is None:
        torch.cuda.memory._set_allocator_settings(settings)
    else:
        setter(settings)


def _copy_out(value):
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, dict):  # diffusers BaseOutput
        return type(value)(**{key: _copy_out(item) for key, item in value.items()})
    if type(value) in (tuple, list):
        return type(value)(_copy_out(item) for item in value)
    return value


_ALLOC = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_int, ctypes.c_void_p)
_FREE = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_int, ctypes.c_void_p)


class OverflowPool:
    def __init__(self):
        self.cuda = _cudart()
        self.lock = threading.Lock()
        self.device_limit = 0
        self.failed = None  # size of the request refused once, see _allocate
        self.kinds = {}  # pointer -> ("device" | "host", size)
        self.device_bytes = self.host_bytes = 0
        self.peak_device = self.peak_host = 0
        # The callbacks must stay referenced for as long as the allocator exists.
        self._alloc = _ALLOC(self._allocate)
        self._free = _FREE(self._release)
        self.allocator = torch._C._cuda_customAllocator(ctypes.cast(self._alloc, ctypes.c_void_p).value,
                                                        ctypes.cast(self._free, ctypes.c_void_p).value)

    def _allocate(self, size, device, stream):
        pointer = ctypes.c_void_p()
        with self.lock:
            if self.device_bytes + size > self.device_limit and self.failed != size:
                # Refuse once: PyTorch then frees the pool's unused cached segments
                # and asks again; only what still does not fit goes to host RAM.
                self.failed = size
                return None
            self.failed = None
            if self.device_bytes + size <= self.device_limit:
                if self.cuda.cudaMalloc(ctypes.byref(pointer), size) == 0:
                    self.kinds[pointer.value] = ("device", size)
                    self.device_bytes += size
                    self.peak_device = max(self.peak_device, self.device_bytes)
                    return pointer.value
                self.cuda.cudaGetLastError()  # clear the error, then use host memory
            if self.cuda.cudaHostAlloc(ctypes.byref(pointer), size,
                                       _HOST_ALLOC_PORTABLE | _HOST_ALLOC_MAPPED) != 0:
                self.cuda.cudaGetLastError()
                return None  # PyTorch reports out of memory
            self.kinds[pointer.value] = ("host", size)
            self.host_bytes += size
            self.peak_host = max(self.peak_host, self.host_bytes)
            return pointer.value

    def _release(self, pointer, size, device, stream):
        if not hasattr(self, "lock"):  # interpreter shutdown
            return
        with self.lock:
            kind, size = self.kinds.pop(pointer)
            if kind == "device":
                self.cuda.cudaFree(pointer)
                self.device_bytes -= size
            else:
                self.cuda.cudaFreeHost(pointer)
                self.host_bytes -= size

    def run(self, device_limit, function):
        """Call ``function`` with this thread's CUDA allocations in a new pool that
        uses at most ``device_limit`` bytes of VRAM, the rest in mapped host RAM.

        The tensors of the result are copied out of the pool with the normal
        allocator; then the pool and its memory are released.
        """
        self.device_limit = device_limit
        self.peak_device = self.device_bytes
        self.peak_host = self.host_bytes
        # Large cached blocks are not split for smaller requests, so they can be
        # released: without this the pool holds 9.6 GiB for a 1536x1536 decode
        # that needs 5.5. The setting is global; it is restored afterwards.
        _set_allocator_settings(f"max_split_size_mb:{MAX_SPLIT_MIB}")
        pool = torch.cuda.MemPool(self.allocator)
        try:
            with torch.cuda.use_mem_pool(pool):
                result = function()
            return _copy_out(result)
        finally:
            result = None
            torch.cuda.synchronize()
            del pool
            torch.cuda.empty_cache()
            _set_allocator_settings(f"max_split_size_mb:{UNLIMITED_SPLIT_MIB}")

    def report(self):
        return {"overflow_peak_device_MiB": self.peak_device >> 20, "overflow_peak_host_MiB": self.peak_host >> 20,
                "overflow_held_MiB": (self.device_bytes + self.host_bytes) >> 20}
