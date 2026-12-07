"""Small C ABI wrapper; users build and explicitly opt in to the shared library."""
import ctypes
from functools import lru_cache
from pathlib import Path
import torch


@lru_cache(maxsize=4)
def _load(path):
    lib = ctypes.CDLL(str(Path(path).expanduser().resolve(strict=True)))
    fn = lib.rclora_rc_f32
    fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int64] * 3
    fn.restype = None
    return fn


class NativeReservoir:
    def __init__(self, path, decay, frequency):
        self.fn = _load(str(path))
        self.c = (decay * frequency.cos()).contiguous()
        self.s = (decay * frequency.sin()).contiguous()
        self.g = (1 - decay.square()).sqrt().contiguous()

    def __call__(self, u):
        if u.device.type != "cpu" or u.dtype != torch.float32 or u.ndim != 3:
            raise ValueError("C++ reservoir expects float32 CPU input [batch, steps, channels]")
        u = u.contiguous()
        b, t, n = u.shape
        if n != self.c.numel() or min(b, t, n) < 1:
            raise ValueError("Invalid reservoir dimensions")
        out = torch.empty((b, t, 2*n), device=u.device, dtype=u.dtype)
        self.fn(u.data_ptr(), self.c.data_ptr(), self.s.data_ptr(), self.g.data_ptr(),
                out.data_ptr(), b, t, n)
        return out
