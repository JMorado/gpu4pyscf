"""Signed base-254 grid adjoint for full blocks on the opt-in solver."""
import numpy as np
from cpks_gpu import cp
from cupy_backends.cuda.libs import cublas as cb
one=np.array(1,dtype='i')
zero=np.array(0,dtype='i')

maximum=cp.RawKernel(r'''
extern "C" __global__ void maximum(const double *a,double *scale,int n){
    int c=blockIdx.x*32+threadIdx.x;
    if(c>=n)return;
    int r=blockIdx.y*128+threadIdx.y;
    double v=0;
    #pragma unroll
    for(int i=0;i<128;i+=8)v=fmax(v,fabs(a[(r+i)*n+c]));
    atomicMax((unsigned long long*)(scale+c),__double_as_longlong(fmax(v/126.,1.e-300)));
}''','maximum')
split=cp.RawKernel(r'''
extern "C" __global__ void split(const double *a,const double *scale,
                                signed char *out,int n,int pad,int d){
    __shared__ double tile[32][33];
    int i=threadIdx.x, j=threadIdx.y;
    int c=32*blockIdx.x+i, r=32*blockIdx.y+j;
    #pragma unroll
    for(int l=0;l<32;l+=8)
        tile[j+l][i]=c<n?a[(r+l)*n+c]:0.;
    __syncthreads();
    r=32*blockIdx.y+i; c=32*blockIdx.x+j;
    #pragma unroll
    for(int l=0;l<32;l+=8){
        if(c+l>=pad) continue;
        double x=(c+l<n)?tile[i][j+l]/scale[c+l]:0.;
        for(int p=0;p<d;++p){
            int q=__double2int_rn(x);
            q=min(127,max(-128,q));
            out[((p*pad+c+l)<<14)+r]=(signed char)q;
            x=(x-q)*254.;
        }
    }
}''','split')
join=cp.RawKernel(r'''
extern "C" __global__ void join(const int *prod,const double *a,const double *b,
                                 double *z,int m,int n,int mp,int np,int d){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=m*n)return;
    int r=i/n,c=i%n;
    double v=0;
    for(int t=2*d-2;t>=0;--t){
        int h=0;
        for(int j=max(0,t-d+1); j<=min(t,d-1);++j)
            h+=prod[(j*mp+r)*np*d+(t-j)*np+c];
        v=v*(1./254.)+h;
    }
    z[i]=v*a[r]*b[c];
}''','join')

def encode(a,d):
    k,n=a.shape
    assert k==16384 and a.dtype==cp.float64 and a.flags.c_contiguous
    pad=(n+15)//16*16
    scale=cp.zeros(n,dtype=cp.float64)
    maximum(((n+31)//32,k//128),(32,8),(a,scale,np.int32(n)))
    out=cp.empty((pad*d,k),dtype=cp.int8)
    split(((n+31)//32,k//32),(32,8),(a,scale,out,np.int32(n),np.int32(pad),np.int32(d)))
    return out,scale,pad

def adjoint(a,b,d=5,encoded=None):
    assert d in (5,6)
    x,s,mp=encode(a,d) if encoded is None else encoded
    y,t,npad=encode(b,d)
    k,m=a.shape
    n=b.shape[1]
    z=cp.empty((mp*d,npad*d),dtype=cp.int32)
    cb.gemmEx(cp.cuda.device.get_cublas_handle(),1,0,npad*d,mp*d,k,one.ctypes.data,
              y.data.ptr,3,k,x.data.ptr,3,k,zero.ctypes.data,z.data.ptr,10,npad*d,72,99)
    out=cp.empty((m,n),dtype=cp.float64)
    join(((m*n+127)//128,),(128,),(z,s,t,out,*map(np.int32,(m,n,mp,npad,d))))
    return out

def eligible(v,z):
    m,n=v.ao.shape[1],z.shape[1]
    return (not getattr(v,'bounded',False) and 12000<=m*n<=150000
            and v.ao.shape[0]==z.shape[0]==16384 and max(m,n)<=640
            and v.ao.flags.c_contiguous and z.flags.c_contiguous
            and v.ao.dtype==z.dtype==cp.float64)

def project(v,z):
    # Only resident Factors have a stable, immutable AO array.
    if hasattr(v,'digit_buffer'):
        if v.digit_buffer is None:
            v.digit_buffer=encode(v.ao,5)
        return v.coeff.T@adjoint(v.ao,z,encoded=v.digit_buffer)
    return v.coeff.T@adjoint(v.ao,z)

def reserve(grid):
    """Limit retained digits to free memory above the response scratch budget."""
    free=cp.cuda.runtime.memGetInfo()[0]+cp.get_default_memory_pool().free_bytes()
    budget=min(2<<30,max(0,free-(6<<30)))
    stored=count=0
    for _,v,_ in grid.blocks:
        g,m=v.ao.shape
        if g!=16384 or m>640:continue
        cost=g*((m+15)//16*16)*5+8*m+1024
        if stored+cost<=budget:
            v.digit_buffer=None
            stored+=cost
            count+=1
    print('digit cache budget',count,stored,free,flush=True)
