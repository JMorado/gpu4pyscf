"""BF16 grid cache and fused BF16 weights only for provisional Krylov actions."""
import numpy as np
from cpks_gpu import cp
from cupy_backends.cuda.libs import cublas as cb
import os
from speed.warp_grid import grid_source,parallel_source
policy=os.getenv('QM_HALF_GRID','bf')
if policy in ('lanes','aligned'):
    grid_source=parallel_source

one=np.array(1,dtype='f')
zero=np.array(0,dtype='f')
cast=cp.ElementwiseKernel('float32 x','uint16 y',
    'asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(y) : "f"(x));','grid_cast_bf')
src=grid_source.replace('float* __restrict__ z','unsigned short* __restrict__ z')
for dst,val in [('z[p+k*b]','x*w[k]'),('z[p]','s')]:
    old=f'{dst}={val};'
    assert src.count(old)==1
    src=src.replace(old,f'asm("cvt.rn.bf16.f32 %0, %1;" : "=h"({dst}) : "f"({val}));')
contract=cp.RawKernel(src,'response_grid')
# Tensor-core leading dimensions in units of BF16 elements. Index the
# physical right-hand sides with their logical occupied-orbital count.
pitched=src.replace('int no){','int no,int pitch){').replace('b=a*m;', 'b=ng*pitch;').replace('p=i*no+j;', 'p=g*pitch+(i%m)*no+j;')
assert pitched.count('p=g*pitch')==2
aligned_contract=cp.RawKernel(pitched,'response_grid')

def cache(grid):
    if not grid.blocks:return
    align=8 if policy=='aligned' else 1
    width=grid.blocks[0][1].shape[1]
    rows=width+(-width)%align
    cost=sum(2*len(v)*rows for _,v,_ in grid.blocks)
    free=cp.cuda.runtime.memGetInfo()[0]+cp.get_default_memory_pool().free_bytes()
    if free<cost+(5<<30):
        print('bf16 grid skipped',cost,free,flush=True)
        return
    def encode(v):
        if width==rows:return cast(v)
        a=cp.zeros((len(v),rows),dtype=cp.uint16)
        cast(v,a[:,:width])
        return a
    grid.bfloat=[encode(v) for _,v,_ in grid.blocks]
    print('bf16 grid cached',len(grid.bfloat),cost,flush=True)

def mul(a,b,acc=None):
    trans=acc is not None
    m,k=a.T.shape if trans else a.shape
    assert a.flags.c_contiguous and b.flags.c_contiguous and b.shape[0]==k
    n=b.shape[1]
    out=acc if trans else cp.empty((m,n),'f')
    assert out.shape==(m,n) and out.flags.c_contiguous
    beta=one if trans else zero
    cb.gemmEx(cp.cuda.device.get_cublas_handle(),0,int(trans),n,m,k,one.ctypes.data,
              b.data.ptr,14,n,a.data.ptr,14,a.shape[1],beta.ctypes.data,out.data.ptr,0,n,
              cb.CUBLAS_COMPUTE_32F,99)
    return out

def apply(obj,u):
    m,v,o=u.shape
    rows=obj.bfloat[0].shape[1]
    pitch=m*o+((-m*o)%8 if policy=='aligned' else 0)
    x=cp.zeros((rows,pitch),cp.uint16)
    cast(cp.ascontiguousarray(u.transpose(1,0,2).reshape(v,-1)),x[:v,:m*o])
    result=cp.zeros((rows,pitch),dtype='f')
    for (occ,vir,fw),a in zip(obj.blocks,obj.bfloat,strict=True):
        g=occ.shape[1]
        change=mul(a,x)
        z=cp.empty(change.shape,dtype=cp.uint16)
        args=(occ,change,cp.ascontiguousarray(fw),z,np.int32(g),np.int32(m),np.int32(o))
        if pitch==m*o:
            contract(((g*m+3)//4,),(128,),args)
        else:
            z[:,m*o:]=0
            aligned_contract(((g*m+3)//4,),(128,),args+(np.int32(pitch),))
        mul(a,z,result)
    return result[:v,:m*o].reshape(v,m,o).transpose(1,0,2).copy()
