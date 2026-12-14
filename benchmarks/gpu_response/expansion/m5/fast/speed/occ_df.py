"""Apply exchange directly to occupied orbitals in the projected response."""
import os
from speed.fp64_engine import occupied_product
from speed.fp64_engine import response_product as product
from cpks_gpu import cp

def df(obj,U,*,multiply=product):
    m,n,o=U.shape
    X=U.transpose(1,0,2).reshape(n,m*o)
    out=cp.zeros((m,n,o),dtype=U.dtype)
    mode=os.getenv("QM_OCC_BLAS")
    accel=U.dtype==cp.float64 and mode in ("fixed60","select")
    # The second contraction has a long reduction and relatively few
    # outputs. Change its dispatch for large output or reduction dimensions.
    wide=mode=="fixed60" or n*m*o>=120000
    for B,BC,aux in obj.blocks:
        # K C = sum_P [ (B_P U)(C^T B_P C) + (B_P C)(U^T B_P C) ]
        # The factors B_P are symmetric. Keep all m perturbations in one GEMM.
        left=multiply(B,X).reshape(n,-1,m,o).transpose(0,2,1,3).reshape(n*m,-1)
        k1=(left@(BC.T@obj.C)).reshape(n,m,o).transpose(1,0,2)
        del left
        right=(occupied_product(BC.T,X) if accel else BC.T@X).reshape(-1,o,m,o).transpose(0,3,2,1).reshape(-1,m*o)
        k2=(occupied_product(BC,right) if accel and (wide or len(right)>=16384) else BC@right).reshape(n,m,o).transpose(1,0,2)
        out-=obj.hyb*(k1+k2)
        if obj.j:
            out+=4*(U.reshape(m,-1)@aux.T@aux).reshape(m,n,o)
    return obj.V.T@out

class Stream:
    """Rebuild contiguous full precision blocks on demand from symmetric DF storage."""
    def __init__(self,obj,C,V,hyb,j):
        self.obj,self.C,self.V,self.hyb,self.j=obj,C,V,hyb,j
    @property
    def blocks(self):
        n=len(self.C)
        start=0
        for i,(eri,_) in enumerate(self.obj.loop(blksize=getattr(self,'block_size',128),unpack=True)):
            b=cp.ascontiguousarray(eri.transpose(1,0,2)).reshape(-1,n)
            cache=getattr(self,'occupied_cache',None)
            if cache is not None and i in cache:
                bc=cache[i]
                assert bc.shape==(n,len(eri),self.C.shape[1])
            elif hasattr(self,'scf_projection'):
                from speed.exchange_reuse import projected
                bc=projected(b,self.C,self.scf_projection,start,len(eri))
                if cache is not None:cache[i]=bc
            else:
                bc=(b@self.C).reshape(n,-1,self.C.shape[1])
                if cache is not None:cache[i]=bc
            aux=cp.ascontiguousarray(bc.transpose(1,0,2)).reshape(len(eri),-1) if self.j else None
            start+=len(eri)
            yield b,bc.reshape(n,-1),aux
        if getattr(self,"occupied_cache",None) and hasattr(self,"scf_projection"):
            del self.scf_projection
    def single(self):
        from types import SimpleNamespace
        blocks=[tuple(None if x is None else x.astype(cp.float32) for x in block)
                for block in self.blocks]
        return SimpleNamespace(blocks=blocks,C=self.C.astype(cp.float32),V=self.V.astype(cp.float32),
                               hyb=self.hyb,j=self.j)
