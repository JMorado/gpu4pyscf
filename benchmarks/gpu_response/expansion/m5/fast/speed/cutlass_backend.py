"""Direct FP64 split-K product on one RTX 3090 worker."""
import ctypes as c
from pathlib import Path
from cpks_gpu import cp
lib=c.CDLL(str(Path('speed/cutlass_grid.so').resolve()))
ptr=c.c_void_p
calls=0
def reverse(a,z):
    global calls
    k,m=a.shape
    n=z.shape[1]
    assert a.dtype==z.dtype==cp.float64 and a.flags.c_contiguous and z.flags.c_contiguous
    assert len(z)==k==16384 and m*n<72000
    ws=cp.empty(16*m*n,cp.float64)
    out=cp.empty((m,n),cp.float64)
    status=lib.compute(2,ptr(a.data.ptr),ptr(z.data.ptr),ptr(out.data.ptr),m,n,k,
                       16,ptr(ws.data.ptr),c.c_size_t(ws.nbytes),ptr(cp.cuda.get_current_stream().ptr))
    if status:raise RuntimeError('CUTLASS split-K',status)
    calls+=1
    return out
