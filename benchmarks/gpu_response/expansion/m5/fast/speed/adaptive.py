"""Use a cheap provisional residual for refinement. Only the FP64 test can accept."""
from cpks_gpu import cp
from speed.direct import Direct
from speed.warp_grid import grid
from speed.occ_df import df
from speed.packed import grid as exact_grid

class HostGrid:
    """Keep only the FP32 orbital grid resident when GPU memory is scarce."""
    def __init__(self,g):
        if getattr(g,'offload',False):
            self.host=g.host
        else:
            self.host=[(o.get(),(type(v),v.ao.get(),v.coeff) if hasattr(v,'apply') else v.get(),w) for o,v,w in g.blocks]

    @property
    def blocks(self):
        for o,v,w in self.host:
            yield cp.asarray(o),(v[0](cp.asarray(v[1]),v[2]) if isinstance(v,tuple) else cp.asarray(v)),w

class Adaptive(Direct):
    def __init__(self,mf,force_host=False):
        super().__init__(mf,warp=True)
        self.saved=None
        self.adaptive=True
        self.host_grid=self.fast.double is not None and isinstance(self.fast.double[0],HostGrid)
        free=cp.cuda.runtime.memGetInfo()[0]+cp.get_default_memory_pool().free_bytes()
        if not self.host_grid and self.fast.double is not None and (force_host or (self.fast.streaming and free<(5<<30))):
            g,j,l=self.fast.double
            self.fast.double=(HostGrid(g),j,l)
            self.host_grid=True
            del g
            cp.get_default_memory_pool().free_all_blocks()
            print('host grid fallback')
    def check(self,dm):
        # A fallback to the full response already includes the XC contribution.
        if self.order==1:
            self.precomputed=None
            self.direct=False
            self.saved=None
        return super().check(dm)

    def preliminary(self,v):
        # Retain FP64 for both exchange ranges and J. The cheaper grid
        # action only predicts a correction, never the final residual.
        U=self.V@v
        _,j,l=self.fast.double
        return grid(self.fast.grid,v.astype(cp.float32))+df(j,U)+df(l,U)
    def projected(self,v):
        if self.order!=1 or not self.calls or self.fast.double is None:
            return super().projected(v)
        self.calls+=1
        self.F=self.exact.first(self.V@v,True,include_xc=False,normalization=v.swapaxes(1,2)@v if getattr(self.exact,'bounded',False) else None)
        self.direct=True
        self.saved=None
        if getattr(self,'joint',None):
            from speed.minimum import kernels
            first=cp.zeros_like(v)
            nonlinear=kernels(self.mf,self.C,self.V,v,self.exact.fx[2],self,first)
            self.precomputed=(v,nonlinear)
            return self.V.T@self.F@self.C+first
        free=cp.cuda.runtime.memGetInfo()[0]+cp.get_default_memory_pool().free_bytes()
        if not self.host_grid and free > (4<<30)+len(self.mf.grids.weights)*len(v)*4*(v.shape[2]+2)*8:
            self.saved=[]
        return self.V.T@self.F@self.C+getattr(self,'grid_fn',exact_grid)(self.fast.double[0],v,self.saved)
