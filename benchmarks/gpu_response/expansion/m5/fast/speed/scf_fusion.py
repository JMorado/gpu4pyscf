"""Fused orbital density reduction and direct GGA weights for SCF iterations."""
from cpks_gpu import cp
import numpy as np

_kernels={}
def density(mo):
    _,g,n=mo.shape
    assert mo.shape[0]==4
    mo=cp.ascontiguousarray(mo)
    t={np.dtype('float32'):'float',np.dtype('float64'):'double'}[mo.dtype]
    if t not in _kernels:
        _kernels[t]=cp.RawKernel(r'''
extern "C" __global__ void rho4(const TYPE *x,TYPE *out,int g,int n){
    int p=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(p>=g)return;
    int lane=threadIdx.x%32;
    TYPE s[4]={};
    for(int j=lane;j<n;j+=32){
        int a=p*n+j;
        TYPE v=x[a];
        #pragma unroll
        for(int d=0;d<4;++d)s[d]+=v*x[a+d*g*n];
    }
    #pragma unroll
    for(int d=0;d<4;++d){
        for(int r=16;r;r>>=1)s[d]+=__shfl_down_sync(0xffffffff,s[d],r);
        if(!lane)out[p+d*g]=s[d];
    }
}'''.replace('TYPE',t),'rho4')
    out=cp.empty((4,g),mo.dtype)
    _kernels[t](((g+3)//4,),(128,),(mo,out,np.int32(g),np.int32(n)))
    return out

weight=cp.ElementwiseKernel(
    'raw T ao, raw T w, int32 g, int32 size, int32 start, int32 stride','T z',
    '''int j=i%g+start;
       z=ao[i]*w[j]+ao[size+i]*w[stride+j]+ao[2*size+i]*w[2*stride+j]+ao[3*size+i]*w[3*stride+j];''',
    'scf_weight_direct')

def weighted(x,w,a):
    assert x.flags.c_contiguous and w.flags.c_contiguous
    return weight(x,w,x.shape[2],x[0].size,a,w.shape[1],size=x[0].size).reshape(x[0].shape)

# Cast only the AO values needed by the incremental FP32 contraction.
# The weights are already differences from the FP64 reference.
delta_weight=cp.ElementwiseKernel(
    'raw float64 ao, raw float32 w, int32 g, int32 size, int32 start, int32 stride','float32 z',
    '''int j=i%g+start;
       z=float(ao[i])*w[j]+float(ao[size+i])*w[stride+j]+float(ao[2*size+i])*w[2*stride+j]+float(ao[3*size+i])*w[3*stride+j];''',
    'scf_weight_delta')
def weighted_delta(ao,w,a):
    assert ao.flags.c_contiguous and w.flags.c_contiguous
    return delta_weight(ao,w,ao.shape[2],ao[0].size,a,w.shape[1],size=ao[0].size).reshape(ao[0].shape)
