"""Tensor-core GGA matrix products limited to inner Krylov iterations."""
import numpy as np
import os
from cupy_backends.cuda.libs import cublas as cb
from cpks_gpu import cp
from speed.warp_grid import contract
from speed.occ_df import df
from speed.ao_grid import AOAction,AOSolver

ONE=np.array(1,dtype='f')
ZERO=np.array(0,dtype='f')

def product(a,x,transpose=False,acc=None):
    # Column-major BLAS computes the transpose of the C-order result.
    assert a.dtype==x.dtype==cp.float32 and a.flags.c_contiguous and x.flags.c_contiguous
    m,k=a.T.shape if transpose else a.shape
    assert x.shape[0]==k
    n=x.shape[1]
    out=cp.empty((m,n),dtype='f') if acc is None else acc
    assert out.shape==(m,n) and out.flags.c_contiguous and out.dtype==cp.float32
    beta=ZERO if acc is None else ONE
    handle=cp.cuda.device.get_cublas_handle()
    cb.gemmEx(handle,0,int(transpose),n,m,k,ONE.ctypes.data,x.data.ptr,0,n,
              a.data.ptr,0,a.shape[1],beta.ctypes.data,out.data.ptr,0,n,
              cb.CUBLAS_COMPUTE_32F_FAST_TF32,99)
    return out

def grid(obj,u):
    m,v,o=u.shape
    packed=cp.ascontiguousarray(u.transpose(1,0,2).reshape(v,-1))
    if obj.blocks and obj.blocks[0][1].shape[1]>v:
        rows=obj.blocks[0][1].shape[1]
        tmp=cp.zeros((rows,m*o),dtype=packed.dtype)
        tmp[:v]=packed
        packed=tmp
    result=cp.zeros_like(packed)
    accumulate=os.getenv('QM_GRID_ACC')=='1'
    for occ,vir,fw in obj.blocks:
        g=occ.shape[1]
        assert occ.flags.c_contiguous and occ.dtype==cp.float32 and fw.dtype==cp.float64
        change=product(vir,packed)
        z=cp.empty_like(change)
        contract(((g*m+3)//4,),(128,),(occ,change,cp.ascontiguousarray(fw),z,np.int32(g),np.int32(m),np.int32(o)))
        if accumulate:product(vir,z,True,result)
        else:result+=product(vir,z,True)
    return result[:v].reshape(v,m,o).transpose(1,0,2).copy()

class TensorAction(AOAction):
    def __init__(self,mf,retain=True):
        super().__init__(mf,retain)
        self.df_mode=os.getenv('QM_INNER_DF','')
        if self.df_mode not in ('','tf32','pair','packed'):raise ValueError(self.df_mode)
        self.combined=None
        self.replay=None
        self.graph_mode=os.getenv('QM_GRAPH','')
        if self.graph_mode not in ('','check','grid'):raise ValueError(self.graph_mode)
        self.inner=self.grid
        from speed.adaptive import HostGrid
        resident_grid=not isinstance(self.double[0],HostGrid)
        if not resident_grid and (os.getenv('QM_INNER_BATCH') or os.getenv('QM_HALF_GRID')):
            print('host grid keeps original batches and precision',flush=True)
        if os.getenv('QM_INNER_GRID'):
            from speed.inner_grid import compact
            self.inner=compact(self.grid,float(os.environ['QM_INNER_GRID']),allow_merge=resident_grid)

        if self.df_mode in ('pair','packed') and self.inner is not self.grid:
            from speed.pair_exchange import build
            self.combined=build(self)

        if resident_grid and os.getenv('QM_HALF_GRID') in ('bf','lanes','aligned') and self.inner is not self.grid:
            from speed.bfloat_grid import cache
            cache(self.inner)
        if resident_grid and os.getenv('QM_HALF_GRID')=='1' and self.inner is not self.grid:
            from speed.half_grid import cache
            cache(self.inner)

        if resident_grid and os.getenv('QM_DIGIT_CACHE')=='1':
            assert os.getenv('QM_DIGIT_GRID')=='5'
            from speed.digit_product import reserve
            reserve(self.double[0])

    def __call__(self,r):
        self.calls+=1
        u=r.astype(cp.float32).reshape(-1,self.V.shape[1],self.C.shape[1])
        U=self.V@u
        if hasattr(self.inner,'bfloat') and self.inner is not self.grid:
            from speed.bfloat_grid import apply
            result=apply(self.inner,u)
        elif hasattr(self.inner,'half') and self.inner is not self.grid:
            from speed.half_grid import apply
            result=apply(self.inner,u)
        elif self.graph_mode and self.inner is not self.grid and self.inner.blocks:
            from speed.graph_action import Replay
            if self.replay is None:self.replay=Replay(self.inner,u)
            if self.replay.grid is self.inner and self.replay.shape==u.shape:
                result=self.replay(u)
                if self.graph_mode=='check':
                    ref=grid(self.inner,u)
                    cp.testing.assert_array_equal(result,ref)
                    print('graph verified',self.calls,flush=True)
            else:result=grid(self.inner,u)
        else:result=grid(self.inner,u)
        if self.combined is not None and self.inner is not self.grid:
            from speed.pair_exchange import apply
            return (result+apply(self,U)).astype(cp.float64)
        if self.df_mode=='tf32' and self.inner is not self.grid:
            return (result+df(self.global_df,U,multiply=product)+df(self.lr_df,U,multiply=product)).astype(cp.float64)
        return (result+df(self.global_df,U)+df(self.lr_df,U)).astype(cp.float64)

class TensorSolver(AOSolver):
    action_class=TensorAction
