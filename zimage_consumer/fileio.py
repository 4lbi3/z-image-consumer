"""Positional reads into caller buffers, optionally bypassing the OS file cache.

``direct=True`` uses ``O_DIRECT`` on Linux and ``FILE_FLAG_NO_BUFFERING`` on
Windows: the bytes go from the SSD to the buffer without filling the page cache
(the RAM the cache would take is RAM the process can use). Both require the
file offset, the length and the buffer address to be multiples of the sector
size; callers use 4096. A read that extends past the end of the file returns
fewer bytes, and 0 at or after the end.

``fragments(path)`` counts the pieces a file is stored in (Windows, no administrator
rights needed): a file in many small pieces reads slowly even unbuffered on an SSD.
"""

import os
import re
import subprocess

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _GENERIC_READ = 0x80000000
    _FILE_SHARE_READ = 0x00000001
    _OPEN_EXISTING = 3
    _FILE_FLAG_NO_BUFFERING = 0x20000000
    _FILE_FLAG_SEQUENTIAL_SCAN = 0x08000000
    _ERROR_HANDLE_EOF = 38
    _INVALID_HANDLE_VALUE = wintypes.HANDLE(-1).value

    class _Overlapped(ctypes.Structure):
        _fields_ = [("Internal", ctypes.c_void_p), ("InternalHigh", ctypes.c_void_p),
                    ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD), ("hEvent", wintypes.HANDLE)]

    _kernel32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                      wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    _kernel32.CreateFileW.restype = wintypes.HANDLE
    _kernel32.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                                   ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(_Overlapped)]
    _kernel32.ReadFile.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL


class PositionalFile:
    def __init__(self, path, direct):
        self.path = str(path)
        self.size = os.path.getsize(self.path)
        if os.name == "nt":
            flags = _FILE_FLAG_SEQUENTIAL_SCAN | (_FILE_FLAG_NO_BUFFERING if direct else 0)
            handle = _kernel32.CreateFileW(self.path, _GENERIC_READ, _FILE_SHARE_READ, None,
                                           _OPEN_EXISTING, flags, None)
            if handle in (None, _INVALID_HANDLE_VALUE):
                raise ctypes.WinError(ctypes.get_last_error())
            self.handle = handle
        else:
            self.handle = os.open(self.path, os.O_RDONLY | (os.O_DIRECT if direct else 0))

    def readinto(self, view, offset):
        """Read up to ``len(view)`` bytes at ``offset`` into the writable memoryview."""
        if offset >= self.size:
            return 0  # an unbuffered read at an unaligned offset past the end would fail
        if os.name != "nt":
            return os.preadv(self.handle, [view], offset)
        buffer = (ctypes.c_char * len(view)).from_buffer(view)
        overlapped = _Overlapped(Offset=offset & 0xFFFFFFFF, OffsetHigh=offset >> 32)
        count = wintypes.DWORD()
        if not _kernel32.ReadFile(self.handle, buffer, len(view), ctypes.byref(count), ctypes.byref(overlapped)):
            error = ctypes.get_last_error()
            if error == _ERROR_HANDLE_EOF:
                return 0
            raise ctypes.WinError(error)
        return count.value

    def close(self):
        if self.handle is None:
            return
        if os.name == "nt":
            _kernel32.CloseHandle(self.handle)
        else:
            os.close(self.handle)
        self.handle = None


def extents(path, cluster=4096):
    """``[(file offset, length)]`` of each piece the file is stored in, from ``fsutil file
    queryextents`` (Windows, no administrator rights); None elsewhere or when it cannot tell."""
    if os.name != "nt":
        return None
    try:
        out = subprocess.run(["fsutil", "file", "queryextents", os.path.abspath(path)],
                             capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    # "VCN: 0x0  Clusters: 0x60  LCN: 0x591b2dc"; the middle word is localized ("Cluster" in Italian)
    runs = [(int(v, 16) * cluster, int(c, 16) * cluster)
            for v, c in re.findall(r"VCN:\s*(0x[0-9a-fA-F]+)\s+\w+:\s*(0x[0-9a-fA-F]+)\s+LCN", out)]
    return runs or None
