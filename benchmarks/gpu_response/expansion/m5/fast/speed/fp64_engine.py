"""Opt-in dynamic cuBLAS 13 emulation for selected double precision products."""
import ctypes as c
import os
from cpks_gpu import cp

mode = os.getenv('QM_BLAS','native')
if mode not in ('native','dynamic','range'):raise ValueError(mode)
enabled = mode!='native'
long_range = mode=='range'
_ptr = c.c_void_p
_one, _zero = c.c_double(1), c.c_double(0)
_engine = None

class Engine:
    def call(self, name, *args):
        status = getattr(self.lib, 'cublas'+name)(*args)
        if status:
            raise RuntimeError(name, status)

    def __init__(self):
        self.lib = c.CDLL('../../../benchmark/cublas13/nvidia/cu13/lib/libcublas.so.13')
        self.h = _ptr()
        self.call('Create_v2', c.byref(self.h))
        self.call('SetMathMode', self.h, 8)
        self.call('SetEmulationStrategy', self.h, 2)
        self.workspace = cp.empty(512<<20, cp.uint8)
        self.stream = None
        self.device = cp.cuda.runtime.getDevice()
        print('cuBLAS 13 dynamic FP64', flush=True)

    def run(self,a,b,out):
        assert self.device == cp.cuda.runtime.getDevice()
        s = cp.cuda.get_current_stream()
        if self.stream is None or self.stream.ptr != s.ptr:
            if self.stream is not None:
                self.stream.synchronize()
            self.call('SetStream_v2', self.h, _ptr(s.ptr))
            self.call('SetWorkspace_v2', self.h, _ptr(self.workspace.data.ptr), c.c_size_t(self.workspace.nbytes))
            self.stream = s
        m,k = a.shape
        n = b.shape[1]
        assert b.shape[0]==k and out.shape==(m,n)
        assert a.dtype==b.dtype==out.dtype==cp.float64
        assert min(a.strides)==out.strides[1]==8
        trans_a = int(a.strides[1]!=8)
        trans = int(b.strides[1]!=8)
        assert b.strides[1-trans]==8
        self.call('Dgemm_v2', self.h,trans,trans_a,n,m,k,c.byref(_one),
                  _ptr(b.data.ptr),b.strides[trans]//8,_ptr(a.data.ptr),a.strides[trans_a]//8,
                  c.byref(_zero),_ptr(out.data.ptr),out.strides[0]//8)

def product(a,b,out=None):
    global _engine
    if (enabled and a.ndim==b.ndim==2 and a.dtype==b.dtype==cp.float64
            and a.strides[1]==8 and min(b.strides)==8 and b.shape[1]>=96
            and a.shape[1]>=224 and a.size*b.shape[1]>=180000000):
        if _engine is None:
            _engine = Engine()
        if out is None:
            out = cp.empty((a.shape[0],b.shape[1]),cp.float64)
        _engine.run(a,b,out)
        return out
    if out is None:
        return a@b
    return cp.matmul(a,b,out=out)


def reverse(a,z):
    # Fit only the dispatch to microbenchmarks. Both routes compute a.T @ z.
    global _engine
    k,m = a.shape
    n = z.shape[1]
    if (enabled and k>=16384 and m*n>=90000 and n>=128
            and a.flags.c_contiguous and z.flags.c_contiguous):
        if _engine is None:
            _engine = Engine()
        out = cp.empty((m,n),cp.float64)
        _engine.run(a.T,z,out)
        return out
    return a.T@z

from contextlib import contextmanager

@contextmanager
def fixed_precision(bits):
    """Temporarily set the mantissa of a scoped matrix product."""
    global _engine
    if not bits:
        yield
        return
    if not enabled or bits not in (32,36,40,44,48,52,56,60,64,68,72,80,96):
        raise ValueError(bits)
    if _engine is None:
        _engine=Engine()
    e=_engine
    control=c.c_int()
    cap=c.c_int()
    e.call('GetFixedPointEmulationMantissaControl',e.h,c.byref(control))
    e.call('GetFixedPointEmulationMaxMantissaBitCount',e.h,c.byref(cap))
    try:
        e.call('SetFixedPointEmulationMantissaControl',e.h,1)
        e.call('SetFixedPointEmulationMaxMantissaBitCount',e.h,bits)
        yield
    finally:
        e.call('SetFixedPointEmulationMantissaControl',e.h,control.value)
        e.call('SetFixedPointEmulationMaxMantissaBitCount',e.h,cap.value)

response_cap=int(os.getenv("QM_RESPONSE_CAP","0"))
if response_cap not in (0,32,36,40,48):raise ValueError(response_cap)
if response_cap and not enabled:raise ValueError("cuBLAS emulation required")
reverse_size={0:56000,32:32000,36:36000,48:48000,40:40000}[response_cap]

response_mode=os.getenv('QM_RESPONSE_BLAS','original')
if response_mode not in ('original','fixed68','fixed60','fixed56'):raise ValueError(response_mode)

def response_product(a,b,out=None):
    """Scope fixed control to large forward grid and exchange multiplications."""
    if (response_mode.startswith('fixed') and enabled and a.ndim==b.ndim==2
            and a.dtype==b.dtype==cp.float64 and a.strides[1]==8
            and min(b.strides)==8 and b.shape[1]>=96 and a.shape[1]>=224
            and a.size*b.shape[1]>=180000000):
        with fixed_precision(response_cap or int(response_mode[5:])):
            return product(a,b,out)
    return product(a,b,out)

def occupied_product(a,b):
    """FP64 projected exchange with either row or column contiguous left operand."""
    if (enabled and a.dtype==b.dtype==cp.float64 and min(a.strides)==min(b.strides)==8
            and b.shape[1]>=96 and a.shape[1]>=224 and a.size*b.shape[1]>=180000000):
        with fixed_precision(response_cap or 60):
            out=cp.empty((a.shape[0],b.shape[1]),cp.float64)
            _engine.run(a,b,out)
            return out
    return a@b
