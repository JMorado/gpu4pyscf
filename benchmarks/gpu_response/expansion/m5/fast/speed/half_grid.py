"""FP16 operands with FP32 accumulation for provisional grid products."""
import numpy as np
from cpks_gpu import cp
from cupy_backends.cuda.libs import cublas as cb
from speed.warp_grid import contract

one=np.array(1,dtype='f')
zero=np.array(0,dtype='f')
# Select one power-of-two scale on the device per matrix. Leave a bit of headroom.
peak=cp.ReductionKernel('float32 x','float32 y','fabsf(x)','fmaxf(a,b)',
    'y=ldexpf(1.f, max(-100,min(100,14-ilogbf(fmaxf(a,1.e-30f)))))','0','grid_half_scale')
cast=cp.ElementwiseKernel('float32 x, float32 scale','float16 y','y=x*scale','grid_half_cast')
def scaled(x):
    scale=peak(x)
    return cast(x,scale),scale

def cache(grid):
    cost=sum(2*v.size for _,v,_ in grid.blocks)
    free=cp.cuda.runtime.memGetInfo()[0]+cp.get_default_memory_pool().free_bytes()
    if free<cost+(5<<30):
        print('half grid skipped',cost,free,flush=True)
        return
    grid.half=[scaled(v) for _,v,_ in grid.blocks]
    print('half grid cached',len(grid.half),cost,flush=True)

def mul(pair,other,trans=False):
    a,sa=pair
    b,sb=other
    m,k=a.T.shape if trans else a.shape
    assert a.flags.c_contiguous and b.flags.c_contiguous and b.shape[0]==k
    n=b.shape[1]
    out=cp.empty((m,n),'f')
    cb.gemmEx(cp.cuda.device.get_cublas_handle(),0,int(trans),n,m,k,one.ctypes.data,
              b.data.ptr,2,n,a.data.ptr,2,a.shape[1],zero.ctypes.data,out.data.ptr,0,n,
              cb.CUBLAS_COMPUTE_32F,99)
    out/=sa*sb
    return out

def apply(obj,u):
    m,v,o=u.shape
    x=scaled(cp.ascontiguousarray(u.transpose(1,0,2).reshape(v,-1)))
    result=cp.zeros((v,m*o),dtype='f')
    for (occ,vir,fw),a in zip(obj.blocks,obj.half,strict=True):
        g=occ.shape[1]
        change=mul(a,x)
        z=cp.empty_like(change)
        contract(((g*m+3)//4,),(128,),(occ,change,cp.ascontiguousarray(fw),z,np.int32(g),np.int32(m),np.int32(o)))
        result+=mul(a,scaled(z),True)
    return result.reshape(v,m,o).transpose(1,0,2).copy()
