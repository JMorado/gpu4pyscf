"""FP64 GGA density derivatives for four perturbations on the packed grid."""
import numpy as np
from cpks_gpu import cp

fields=cp.RawKernel(r'''
extern "C" __global__ void pair_fields(
    const double * __restrict__ p, const double * __restrict__ o,
    const double * __restrict__ t, double *pair, double *d2, int g, int h) {
    // One group of eight lanes per probe pair. Interchange probe indices
    // in shared memory to apply both terms of the gradient product rule.
    int idx=threadIdx.x>>3, lane=threadIdx.x&7;
    int i=idx>>2,j=idx&3,k=blockIdx.y,b=blockIdx.x;
    int row=k*g+b;
    double dot=0,norm=0;
    for (int a=lane;a<h;a+=8) {
        dot+=p[(row*4+i)*h+a]*p[(b*4+j)*h+a];
        if(i==j) norm+=o[row*h+a]*t[(b*4+i)*h+a];
    }
    #pragma unroll
    for(int s=4;s;s/=2){
        dot+=__shfl_down_sync(0xffffffff,dot,s,8);
        norm+=__shfl_down_sync(0xffffffff,norm,s,8);
    }
    __shared__ double tmp[16];
    if(!lane)tmp[idx]=dot;
    __syncthreads();
    if(!lane){
        pair[row*16+idx]=k ? dot+tmp[j*4+i] : dot;
        if(i==j) d2[(i*4+k)*g+b]=(k?4.:2.)*(dot-norm);
    }
}
''','pair_fields')

def evaluate(o,p,packed):
    m,channels,g,h=p.shape
    a=p.transpose(1,2,0,3)
    assert m==channels==4 and o.shape==(4,g,h) and packed.shape==(h,4*h)
    assert all(x.flags.c_contiguous and x.dtype==cp.float64 for x in (o,a,packed))
    t=o[0]@packed
    pair=cp.empty((4,g,4,4))
    d2=cp.empty((4,4,g))
    fields((g,4),(128,),(a,o,t,pair,d2,np.int32(g),np.int32(h)))
    return d2,pair
