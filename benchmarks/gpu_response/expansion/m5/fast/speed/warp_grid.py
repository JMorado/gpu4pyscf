"""One warp per grid point and perturbation, FP32 inner Krylov products only."""
from cpks_gpu import cp
from speed.packed import Packed
from speed.occ_df import df,Stream
import numpy as np

grid_source=r'''
extern "C" __global__ void response_grid(
    const float* __restrict__ occ, const float* __restrict__ change,
    const double* __restrict__ fw, float* __restrict__ z,
    int ng, int m, int no){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(i>=ng*m) return;
    int g=i/m, lane=threadIdx.x%32;
    int a=ng*no, b=a*m;
    float r[4]={};
    for(int j=lane;j<no;j+=32){
        int o=g*no+j, p=i*no+j;
        float x=occ[o],y=change[p];
        r[0]+=x*y;
        #pragma unroll
        for(int k=1;k<4;k++) r[k]+=x*change[p+k*b]+occ[o+k*a]*y;
    }
    #pragma unroll
    for(int k=0;k<4;k++)
        for(int d=16;d;d>>=1) r[k]+=__shfl_down_sync(0xffffffff,r[k],d);
    float w[4];
    #pragma unroll
    for(int k=0;k<4;k++){
        double v=0;
        if(lane==0){
            #pragma unroll
            for(int l=0;l<4;l++) v+=fw[(k*4+l)*ng+g]*r[l];
        }
        w[k]=__shfl_sync(0xffffffff,float(4*v),0);
    }
    for(int j=lane;j<no;j+=32){
        int o=g*no+j,p=i*no+j;
        float x=occ[o], s=x*w[0];
        #pragma unroll
        for(int k=1;k<4;k++){
            s+=occ[o+k*a]*w[k];
            z[p+k*b]=x*w[k];
        }
        z[p]=s;
    }
}
'''
native_contract=cp.RawKernel(grid_source,'response_grid')

# Give each Cartesian component and the scalar its own lane. Keep the
# original double accumulation order for each row of the XC kernel.
parallel_source=grid_source[:grid_source.index('    float w[4];')]+r"""
    double val=0;
    #pragma unroll
    for(int l=0;l<4;l++){
        float t=__shfl_sync(0xffffffff,r[l],0);
        if(lane<4)val+=fw[(lane*4+l)*ng+g]*t;
    }
    float w[4];
    #pragma unroll
    for(int k=0;k<4;k++) w[k]=__shfl_sync(0xffffffff,float(4*val),k);
"""+grid_source[grid_source.index('    for(int j=lane;',grid_source.index('    float w[4];')):]
parallel_contract=cp.RawKernel(parallel_source,'response_grid')

# At most two occupied orbitals per lane for no <= 64. Retain the
# four orbital values in registers through the response reduction.
register_source=parallel_source.replace(
    'float r[4]={};','float r[4]={},cache[2][4];').replace(
    'for(int j=lane;j<no;j+=32){',
    '\n#pragma unroll\n    for(int t=0;t<2;t++){int j=lane+32*t;if(j>=no)continue;').replace(
    'float x=occ[o],y=change[p];',
    'float x=cache[t][0]=occ[o],y=change[p];').replace(
    'occ[o+k*a]*y','(cache[t][k]=occ[o+k*a])*y').replace(
    'float x=occ[o], s=x*w[0];','float x=cache[t][0], s=x*w[0];').replace(
    's+=occ[o+k*a]*w[k];','s+=cache[t][k]*w[k];')
_register=cp.RawKernel(register_source,'response_grid')
def register_contract(grid,block,args):
    return (_register if args[-1]<=64 else parallel_contract)(grid,block,args)

def checked_contract(grid,block,args):
    native_contract(grid,block,args)
    ref=args[3].copy()
    parallel_contract(grid,block,args)
    assert bool(cp.array_equal(args[3],ref))
    register_contract(grid,block,args)
    assert bool(cp.array_equal(args[3],ref))

import os
contract={'stock':native_contract,'parallel':parallel_contract,'register':register_contract,'check':checked_contract}[os.getenv('QM_LANES','stock')]

def grid(obj,u):
    m,v,o=u.shape
    packed=u.transpose(1,0,2).reshape(v,-1)
    if obj.blocks and obj.blocks[0][1].shape[1]>v:
        rows=obj.blocks[0][1].shape[1]
        tmp=cp.zeros((rows,m*o),dtype=packed.dtype)
        tmp[:v]=packed
        packed=tmp
    result=cp.zeros_like(packed)
    for occ,vir,fw in obj.blocks:
        g=occ.shape[1]
        assert occ.flags.c_contiguous and occ.dtype==u.dtype==cp.float32 and fw.dtype==cp.float64
        change=cp.ascontiguousarray(vir@packed)
        z=cp.empty_like(change)
        contract(((g*m+3)//4,),(128,),(occ,change,cp.ascontiguousarray(fw),z,np.int32(g),np.int32(m),np.int32(o)))
        result+=vir.T@z
    return result[:v].reshape(v,m,o).transpose(1,0,2).copy()

class Warp(Packed):
    def __init__(self,mf,retain=True):
        from cpks_gpu import Grid,orbitals
        from types import SimpleNamespace
        free=cp.cuda.runtime.memGetInfo()[0]+cp.get_default_memory_pool().free_bytes()
        self.streaming=mf.mol.nao>520 or free<(17<<30)
        if not self.streaming:
            super().__init__(mf,retain=retain)
            return
        self.calls=0
        self.mf=mf
        C,V=orbitals(mf)
        self.C,self.V=C.astype(cp.float32),V.astype(cp.float32)
        ni=mf._numint
        w,alpha,hyb=ni.rsh_and_hybrid_coeff(mf.xc,0)
        self.xc_kernel=ni.cache_xc_kernel(mf.mol,mf.grids,mf.xc,mf.mo_coeff,mf.mo_occ,0)
        g=Grid(mf,C,V,self.xc_kernel[2])
        self.grid=SimpleNamespace(blocks=[(o.astype(cp.float32),v.astype(cp.float32),fw)
                                         for o,v,fw in g.blocks])
        j=Stream(mf.with_df,C,V,hyb,True)
        self.global_df=j.single()
        with mf.with_df.range_coulomb(w,None,None) as obj:
            l=Stream(obj,C,V,alpha-hyb,False)
            self.lr_df=l.single()
        self.double=(g,j,l)
        print('streaming DF',mf.mol.nao)
    def __call__(self,r):
        self.calls+=1
        u=r.astype(cp.float32).reshape(-1,self.V.shape[1],self.C.shape[1])
        U=self.V@u
        return (grid(self.grid,u)+df(self.global_df,U)+df(self.lr_df,U)).astype(cp.float64)
