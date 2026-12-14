"""One warp per point, independent of molecule or quadrature size."""
import numpy as np
from cpks_gpu import cp

_score=cp.RawKernel(r'''
extern "C" __global__ void density_bound(const float *occ,const float *vir,
     const double *fw, double *score, int g,int h,int v) {
    int i = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(i>=g)return;
    int lane=threadIdx.x%32;
    double o0=0,v0=0,d[4];
    #pragma unroll
    for(int k=0;k<4;k++){
        int row=k*g+i;
        float a=0,b=0;
        for(int j=lane;j<h;j+=32){float x=occ[row*h+j];a+=x*x;}
        for(int j=lane;j<v;j+=32){float y=vir[row*v+j];b+=y*y;}
        #pragma unroll
        for(int s=16;s;s/=2){
            a+=__shfl_down_sync(0xffffffff,a,s);
            b+=__shfl_down_sync(0xffffffff,b,s);
        }
        if(lane==0){
            double o=sqrt((double)a),u=sqrt((double)b);
            if(!k){o0=o;v0=u;}
            d[k]=o0*u+(k?v0*o:0.);
        }
    }
    if(lane==0){
        double sum=0;
        #pragma unroll
        for(int j=0;j<16;j++) sum+=fabs(fw[j*g+i])*d[j/4]*d[j%4];
        score[i]=isfinite(4*sum)?4*sum:1./0.;
    }
}
''','density_bound')

def score(occ,vir,fw):
    _,g,h=occ.shape
    assert occ.flags.c_contiguous and vir.flags.c_contiguous
    assert occ.dtype==vir.dtype==cp.float32 and fw.dtype==cp.float64
    assert occ.shape==(4,g,h) and vir.shape[0]==4*g and fw.shape==(4,4,g)
    out=cp.empty(g)
    _score(((g+3)//4,),(128,),(occ,vir,cp.ascontiguousarray(fw),out,
        np.int32(g),np.int32(h),np.int32(vir.shape[1])))
    return out
