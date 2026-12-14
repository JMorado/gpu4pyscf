"""Provisional XC potential for the first few SCF builds only."""
from cpks_gpu import cp
from cupy_backends.cuda.libs import cublas as cb
import numpy as np

one = np.array(1,dtype="f")
zero = np.array(0,dtype="f")

def potential(x, w):
    # Form row-major x @ w.T via its transpose. No transposed copy.
    n, g = x.shape
    assert x.shape == w.shape and x.dtype == w.dtype == cp.float32
    assert x.flags.c_contiguous and w.flags.c_contiguous
    out = cp.empty((n,n),dtype=cp.float32)
    cb.gemmEx(cp.cuda.device.get_cublas_handle(),1,0,n,n,g,one.ctypes.data,
              w.data.ptr,0,g,x.data.ptr,0,g,zero.ctypes.data,out.data.ptr,0,n,
              cb.CUBLAS_COMPUTE_32F_FAST_TF32,99)
    return out.astype(cp.float64)
