"""Capture the provisional GGA action with a dedicated cuBLAS stream."""
import ctypes as ct
import numpy as np
from cpks_gpu import cp
from speed.warp_grid import contract

ptr=ct.c_void_p
one,zero=ct.c_float(1),ct.c_float(0)
lib=ct.CDLL('libcublas.so.12')
def check(status):
    if status:raise RuntimeError('graph cuBLAS',status)

class Context:
    def __init__(self):
        self.stream=cp.cuda.Stream(non_blocking=True)
        self.handle=ptr()
        check(lib.cublasCreate_v2(ct.byref(self.handle)))
        check(lib.cublasSetStream_v2(self.handle,ptr(self.stream.ptr)))

_context=None
class Replay:
    def __init__(self,grid,u):
        global _context
        if _context is None:_context=Context()
        self.grid=grid
        self.shape=u.shape
        m,v,o=u.shape
        self.source=cp.empty((v,m*o),'f')
        self.result=cp.empty_like(self.source)
        self.tmp=cp.empty((2,max(v,max(a.shape[0] for _,a,_ in grid.blocks)),m*o),'f')
        self.blocks=[(occ,vir,cp.ascontiguousarray(fw)) for occ,vir,fw in grid.blocks]
        self.graph=None
        self.count=0

    def product(self,a,x,y,transpose):
        m,k=a.T.shape if transpose else a.shape
        n=x.shape[1]
        assert x.shape[0]==k and y.shape==(m,n)
        assert all(z.flags.c_contiguous and z.dtype==cp.float32 for z in (a,x,y))
        check(lib.cublasGemmEx(_context.handle,0,int(transpose),n,m,k,ct.byref(one),
            ptr(x.data.ptr),0,n,ptr(a.data.ptr),0,a.shape[1],ct.byref(zero),
            ptr(y.data.ptr),0,n,77,99))

    def launch(self):
        m,v,o=self.shape
        self.result.fill(0)
        for occ,vir,fw in self.blocks:
            g=occ.shape[1]
            change=self.tmp[0,:4*g]
            z=self.tmp[1,:4*g]
            self.product(vir,self.source,change,False)
            contract(((g*m+3)//4,),(128,),(occ,change,fw,z,np.int32(g),np.int32(m),np.int32(o)))
            back=self.tmp[0,:v]
            self.product(vir,z,back,True)
            self.result+=back

    def __call__(self,u):
        self.count+=1
        m,v,o=self.shape
        out=cp.cuda.get_current_stream()
        cp.copyto(self.source,u.transpose(1,0,2).reshape(v,-1))
        if self.count<=2:
            stream=_context.stream
            stream.wait_event(out.record())
            with stream:
                if self.count==1:self.launch()
                else:
                    stream.begin_capture()
                    try:self.launch()
                    finally:self.graph=stream.end_capture()
            out.wait_event(stream.record())
        if self.graph is not None:self.graph.launch(out)
        return self.result.reshape(v,m,o).transpose(1,0,2).copy()
