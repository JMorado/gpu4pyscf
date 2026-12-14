"""FP64 GGA response, including exact-solver intermediates for nonlinear labels."""
from cpks_gpu import cp
import numpy as np
import os
source=r'''
extern "C" __global__ void checked_grid(
    const double* __restrict__ occ, const double* __restrict__ change,
    const double* __restrict__ fw, double* __restrict__ z,
    double* rho, double* weight, int ng, int m, int no){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(i>=ng*m) return;
    int g=i/m, lane=threadIdx.x%32;
    int a=ng*no, b=a*m;
    double r[4]={};
    for(int j=lane;j<no;j+=32){
        int o=g*no+j, p=i*no+j;
        double x=occ[o],y=change[p];
        r[0]+=x*y;
        #pragma unroll
        for(int k=1;k<4;k++) r[k]+=x*change[p+k*b]+occ[o+k*a]*y;
    }
    #pragma unroll
    for(int k=0;k<4;k++)
        for(int d=16;d;d>>=1) r[k]+=__shfl_down_sync(0xffffffff,r[k],d);
#ifdef PARALLEL_XC
    double val=0;
    #pragma unroll
    for(int l=0;l<4;l++){
        double t=__shfl_sync(0xffffffff,r[l],0);
        if(lane<4)val+=fw[(lane*4+l)*ng+g]*t;
    }
    double w[4];
    #pragma unroll
    for(int k=0;k<4;k++) w[k]=__shfl_sync(0xffffffff,4*val,k);
#else
    double w[4];
    #pragma unroll
    for(int k=0;k<4;k++){
        double v=0;
        if(lane==0){
            #pragma unroll
            for(int l=0;l<4;l++) v+=fw[(k*4+l)*ng+g]*r[l];
        }
        w[k]=__shfl_sync(0xffffffff,double(4*v),0);
    }
#endif
    if(lane==0){
        #pragma unroll
        for(int k=0;k<4;k++){
            rho[k*ng*m+i]=4*r[k];
            weight[k*ng*m+i]=w[k];
        }
    }
    for(int j=lane;j<no;j+=32){
        int o=g*no+j,p=i*no+j;
        double x=occ[o], s=x*w[0];
        #pragma unroll
        for(int k=1;k<4;k++){
            s+=occ[o+k*a]*w[k];
            z[p+k*b]=x*w[k];
        }
        z[p]=s;
    }
}
'''
native=cp.RawKernel(source,'checked_grid')
parallel=cp.RawKernel(source,'checked_grid',options=('-DPARALLEL_XC',))
def compare(grid,block,args):
    native(grid,block,args)
    targets=[x.copy() for x in args[3:6]]
    parallel(grid,block,args)
    for x,y in zip(targets,args[3:6]):
        assert bool(cp.array_equal(x,y))
contract={'stock':native,'parallel':parallel,'check':compare}[os.getenv('QM_FINAL_LANES','stock')]

def grid(obj,u,save=None):
    m,v,o=u.shape
    packed=u.transpose(1,0,2).reshape(v,-1)
    result=cp.zeros_like(packed)
    for occ,vir,fw in obj.blocks:
        g=occ.shape[1]
        change,rho,weight,z=fields(occ,vir,fw,packed,m,o)
        if save is not None:
            save.append((change.reshape(4,g,m,o).transpose(2,0,1,3),rho.transpose(2,0,1),weight.transpose(2,0,1)))
        result+=vir.adjoint(z)
    return result.reshape(v,m,o).transpose(1,0,2).copy()


def fields(occ,vir,fw,packed,m,o):
    g=occ.shape[1]
    assert occ.flags.c_contiguous and occ.dtype==packed.dtype==cp.float64 and fw.dtype==cp.float64
    change=cp.ascontiguousarray(vir.apply(packed))
    rho=cp.empty((4,g,m))
    weight=cp.empty_like(rho)
    z=cp.empty_like(change)
    contract(((g*m+3)//4,),(128,),(occ,change,cp.ascontiguousarray(fw),z,rho,weight,np.int32(g),np.int32(m),np.int32(o)))
    return change,rho,weight,z
