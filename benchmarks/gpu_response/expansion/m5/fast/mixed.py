"""FP32 cached matvecs with FP64 Krylov state and full FP64 residual checks."""
from cpks_gpu import Response,cp,cphf,orbitals,now

class Mixed(Response):
    def __init__(self,mf,retain=False):
        super().__init__(mf,'cached')
        self.double=None
        if retain:
            # Reuse the original FP64 blocks only with headroom for the
            # low-precision copy and the largest four-probe temporaries.
            from copy import copy
            blocks=(self.grid,self.global_df,self.lr_df)
            size=sum(x.nbytes for obj in blocks for blk in obj.blocks for x in blk if x is not None)
            free=cp.cuda.runtime.memGetInfo()[0]+cp.get_default_memory_pool().free_bytes()
            if free>size//2+(4<<30):
                self.double=tuple(copy(obj) for obj in blocks)
        low=lambda a:a.astype(cp.float32)
        self.grid.blocks=[(low(a),low(v),w) for a,v,w in self.grid.blocks]
        for obj in (self.global_df,self.lr_df):
            obj.blocks=[(low(b),low(c),None if x is None else low(x)) for b,c,x in obj.blocks]
            obj.C=low(obj.C)
            obj.V=low(obj.V)
        self.V=low(self.V)
        self.C=low(self.C)
    def __call__(self,r):
        return super().__call__(r.astype(cp.float32)).astype(cp.float64)


class Refined:
    """Solve with cached FP32 matvecs, then check and correct with stock FP64."""
    def __init__(self,mf):
        self.mf=mf
        self.fp64=Response(mf,'factor')
        self.fast=Mixed(mf)
        self.C,self.V=orbitals(mf)
        occ=mf.mo_occ>0
        self.gap=mf.mo_energy[~occ,None]-mf.mo_energy[occ]
    def solve(self,b):
        from cpks_gpu import tagged
        mf=self.mf
        u=cp.zeros_like(b)
        residual=b
        self.checks=[]
        for step in range(3):
            scale=1. if step==0 else .01/float(cp.max(cp.abs(residual)))
            u+=cphf.solve(self.fast,mf.mo_energy,mf.mo_occ,residual*scale,tol=1e-9,max_cycle=60)[0].reshape(b.shape)/scale
            self.F=self.fp64.apply(tagged(self.C,self.V@u,False))
            residual=b+self.gap*u+self.V.T@self.F@self.C
            self.checks.append(float(cp.max(cp.abs(residual))))
            if self.checks[-1]<1e-7:return u,self.checks[-1]
        raise RuntimeError(self.checks)

def mixed_solve(mf,op):
    t0=now()
    solve=Refined(mf)
    t1=now()
    u,_=solve.solve(solve.V.T@op@solve.C)
    t2=now()
    return u,dict(kind='mixed',setup=t1-t0,seconds=t2-t0,checks=solve.checks,calls=solve.fast.calls)
