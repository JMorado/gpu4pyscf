"""Bound DF scratch memory for very large molecules, keeping both exchange ranges."""
import os
from cpks_gpu import cp
from speed.occ_df import Stream
from speed.ao_grid import AOAction,AOSolver,Factors
from speed.adaptive import HostGrid

class MixedStream:
    def __init__(self,source):
        self.source=source
        self.cache=None
        self.try_cache=os.getenv('QM_BOUNDED_CACHE') in ('packed','gather')
        self.C=source.C.astype('f')
        self.V=source.V.astype('f')
        self.hyb,self.j=source.hyb,source.j

    @property
    def blocks(self):
        n=len(self.C)
        if self.try_cache or self.cache is not None:
            from speed.bounded_cache import blocks
            panels=blocks(self)
        else:
            panels=(cp.ascontiguousarray(eri.transpose(1,0,2),dtype='f').reshape(-1,n)
                    for eri,_ in self.source.obj.loop(blksize=64,unpack=True))
        for b in panels:
            length=len(b)//n
            bc=(b@self.C).reshape(n,length,-1)
            aux=cp.ascontiguousarray(bc.transpose(1,0,2)).reshape(length,-1) if self.j else None
            yield b,bc.reshape(n,-1),aux

class RecomputedGrid(HostGrid):
    """Keep inner Krylov products on device, rebuild exact grid tiles on demand."""
    offload=False
    def __init__(self,mf,C,V,fx):
        self.mf=mf
        self.fx=fx
        self.no=C.shape[1]
        self.coeff=mf._numint.gdftopt.sort_orbitals(cp.hstack((C,V)),axis=[0])
        self.single=[]
        for occ,fac,fw in self.blocks:
            vir=fac.ao.astype('f')@fac.coeff.astype('f')
            self.single.append((occ.astype('f'),vir,fw))

    @property
    def blocks(self):
        ni=self.mf._numint
        sm=ni.gdftopt._sorted_mol
        pos=0
        for ao,idx,w,_ in ni.block_loop(sm,self.mf.grids,sm.nao,1):
            a=ao.transpose(0,2,1).copy(order='C').reshape(4*len(w),-1)
            cv=self.coeff[idx]
            occ=(a@cv[:,:self.no]).reshape(4,len(w),-1)
            fac=Factors(a,cp.ascontiguousarray(cv[:,self.no:]))
            fac.bounded=True
            yield occ,fac,self.fx[:,:,pos:pos+len(w)]*w
            pos+=len(w)
        assert pos==self.fx.shape[-1]

class BoundedAction(AOAction):
    grid_class=RecomputedGrid

    def stream_pair(self,obj,C,V,scale,is_j):
        d=Stream(obj,C,V,scale,is_j)
        d.block_size=64
        return d,MixedStream(d)

class BoundedSolver(AOSolver):
    action_class=BoundedAction
    def __init__(self,mf):
        super().__init__(mf)
        self.contracted=True
        self.exact.bounded=True
