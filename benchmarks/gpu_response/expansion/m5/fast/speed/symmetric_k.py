"""Closed-shell SCF exchange Gram contraction using one triangle."""
from contextlib import contextmanager
import os
import numpy as np
from cpks_gpu import cp,now
from gpu4pyscf.df import df_jk
from cupy_backends.cuda.libs import cublas as cb
one=np.array(1.,dtype='d')
mirror=cp.ElementwiseKernel('raw float64 x, int32 n','float64 dst',
    'if(i%n<i/n) dst=x[(i%n)*n+i/n];','mirror_exchange_upper')
def triangle(a,out):
    n,k=a.shape
    # Fortran lower triangle is upper in C order.
    cb.dsyrk(cp.cuda.device.get_cublas_handle(),0,1,n,k,one.ctypes.data,
             a.data.ptr,k,one.ctypes.data,out.data.ptr,n)
    mirror(out,n,out)
    return out

def emulated(x,out,bits=68):
    from speed.fp64_engine import fixed_precision, product
    with fixed_precision(bits):
        out[0]+=product(x,x.T)
    return out

@contextmanager
def enable(mode):
    assert mode in ('syrk','probe','fixed68','fixed48','fixed40','replay48','replay40','replay68')
    flat=os.getenv("QM_DIRECT_DF")=="flat"
    original=df_jk.contract
    count=0
    def contract(pattern,a,b,*args,**kw):
        nonlocal count
        out=kw.get('out')
        if (flat and pattern=='Lij,njk->nikL' and not args and set(kw)=={'out'}
                and b.shape[0]==1 and a.transpose(1,0,2).flags.c_contiguous
                and a.dtype==b.dtype==out.dtype==cp.float64):
            p,n,_=a.shape
            # Preserve the public output layout even for nonsymmetric factors.
            tmp=a.transpose(1,0,2).reshape(n*p,n)@b[0]
            out[0]=tmp.reshape(n,p,-1).transpose(0,2,1)
            return out
        if not (pattern=='nikL,njkL->nij' and a is b and a.shape[0]==1 and
                a.dtype==cp.float64 and a.flags.c_contiguous and not args and
                set(kw)=={'out','beta'} and kw['beta']==1 and out.flags.c_contiguous
                and out.shape==(1,a.shape[1],a.shape[1]) and out.dtype==cp.float64):
            return original(pattern,a,b,*args,**kw)
        count+=1
        x=a.reshape(a.shape[1],-1)
        if mode.startswith('fixed'):
            if x.shape[0]>=(400 if mode=='fixed68' else 360) and x.size*x.shape[0]>=180000000:return emulated(x,out,int(mode[5:]))
            return original(pattern,a,b,*args,**kw)
        if mode=='syrk':return triangle(x,out)
        if count<=12 or count%5==0:
            z=cp.empty_like(out)
            def native():original(pattern,a,b,beta=1,out=z)
            def sym():
                if mode.startswith('replay'):emulated(x,z,int(mode[6:]))
                else:triangle(x,z)
            results={}
            for f in ([native,sym] if count%2 else [sym,native]):
                z.fill(0)
                f()
                t=now()
                for _ in range(3):f()
                dt=(now()-t)/3
                results[f]=(dt,z.copy())
            norm=float(cp.linalg.norm(results[native][1]-results[sym][1])/cp.linalg.norm(results[native][1]))
            print('gram',count,*x.shape,results[native][0],results[sym][0],norm,flush=True)
            assert norm<1.e-12
        return original(pattern,a,b,*args,**kw)
    df_jk.contract=contract
    try:yield
    finally:
        df_jk.contract=original
        print('exchange Gram calls',count,flush=True)

# Keep the accumulation across auxiliary panels in double precision.
one32=np.array(1.,dtype='f')
zero32=np.array(0.,dtype='f')
mirror32=cp.ElementwiseKernel('raw float32 x, int32 n','float64 dst',
    'dst+=double(x[i%n<i/n?(i%n)*n+i/n:i]);','add_exchange_upper')

def startup_triangle(a,out):
    n,k=a.shape
    assert a.flags.c_contiguous and a.dtype==cp.float32
    assert out.flags.c_contiguous and out.dtype==cp.float64 and out.shape==(n,n)
    work=cp.empty((n,n),dtype=cp.float32)
    cb.ssyrk(cp.cuda.device.get_cublas_handle(),0,1,n,k,one32.ctypes.data,
             a.data.ptr,k,zero32.ctypes.data,work.data.ptr,n)
    mirror32(work,n,out)
