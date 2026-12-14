"""Specialized FP64 density-fitted contractions for closed-shell response."""
from cpks_gpu import cp,now,orbitals,tagged
from gpu4pyscf.lib.cupy_helper import tag_array

class Exact:
    def __init__(self,mf,fx):
        self.mf=mf
        self.C,self.V=orbitals(mf)
        ni=mf._numint
        self.omega,self.alpha,self.hyb=ni.rsh_and_hybrid_coeff(mf.xc,0)
        self.fx=fx
        self.bc={}
        self.bu={}
        self.calls=0

    def xc(self,d):
        mf=self.mf
        return mf._numint.nr_rks_fxc(mf.mol,mf.grids,mf.xc,None,d,0,1,*self.fx)

    def first(self,U,keep=False,include_xc=True,normalization=None):
        if hasattr(self,"resident"):
            from speed.resident_first import first
            return first(self,U,keep,include_xc)
        self.calls+=1
        m,n,o=U.shape
        F=self.xc(tagged(self.C,U,True)) if include_xc else cp.zeros((m,n,n))
        X=U.transpose(1,0,2).reshape(n,-1)
        self.bu.clear()
        bounded=getattr(self,'bounded',False)
        if bounded:
            self.reduced=None
            if keep and normalization is not None:
                from speed.project_second import action
                self.reduced=(cp.zeros_like(U),cp.zeros(m))
        def update(obj,scale,j):
            for i,(eri,_) in enumerate(obj.loop(blksize=64 if bounded else 128,unpack=True)):
                l=len(eri)
                key=(j,i)
                b=cp.ascontiguousarray(eri.transpose(1,0,2)).reshape(-1,n)
                if key not in self.bc:
                    self.bc[key]=(b@self.C).reshape(n,l*o)
                bc=self.bc[key]
                if j:
                    v=bc.reshape(n,l,o).transpose(1,0,2).reshape(l,n*o)
                    F[:]+=4*((U.reshape(m,n*o)@v.T)@eri.reshape(l,n*n)).reshape(m,n,n)
                bu=(b@X).reshape(n,l,m,o).transpose(2,0,1,3).copy().reshape(m,n,l*o)
                k=(bu.reshape(m*n,-1)@bc.T).reshape(m,n,n)
                F[:]-=scale*(k+k.transpose(0,2,1))
                if bounded:
                    if self.reduced is not None:
                        self.bu[key]=bu
                        part,energy=action(self,U,normalization)
                        self.reduced[0][:]+=part
                        self.reduced[1][:]+=energy
                    self.bc.clear()
                elif keep:self.bu[key]=bu
        update(self.mf.with_df,self.hyb,True)
        with self.mf.with_df.range_coulomb(self.omega,None,None) as lr:
            update(lr,self.alpha-self.hyb,False)
        return F

    def second(self,U,A,include_xc=True):
        C=self.C
        m,n,o=U.shape
        CA=C@A
        D2=2*(U@U.swapaxes(1,2)-CA@C.T)
        G=self.xc(D2) if include_xc else cp.zeros_like(D2)
        def update(obj,scale,j):
            if j:
                rows,cols=divmod(cp.asarray(obj._cderi_idx[0]),n)
                packed=cp.zeros((m,len(rows)))
                stream=(p for _,p in obj.loop(blksize=128,unpack=False))
            else:
                stream=(None for flag,_ in self.bc if not flag)
            for i,tri in enumerate(stream):
                l=self.bc[j,i].shape[1]//o
                key=(j,i)
                bc=self.bc[key]
                bu=self.bu.pop(key)
                ca=(bc.reshape(n*l,o)@A).reshape(m,n,l*o)
                if j:
                    vec=(bu.reshape(m,n,l,o)*U[:,:,None]).sum((1,3))-(ca.reshape(m,n,l,o)*C[:,None]).sum((1,3))
                    packed+=2*(vec@tri)
                G[:]-=scale*(bu@bu.swapaxes(1,2)-(ca.reshape(m*n,l*o)@bc.T).reshape(m,n,n))
            if j:
                full=cp.zeros_like(G)
                full[:,rows,cols]=full[:,cols,rows]=packed
                G[:]+=full
        update(self.mf.with_df,self.hyb,True)
        with self.mf.with_df.range_coulomb(self.omega,None,None) as lr:
            update(lr,self.alpha-self.hyb,False)
        self.bc.clear()
        return G

from targeted import BlockRefined
from mixed import Mixed

class Reuse(BlockRefined):
    """Same solver, pass MO tags to XC and retain final first-order DF products."""
    def __init__(self,mf,packed=False,projected=False):
        from types import SimpleNamespace
        self.mf=mf
        self.C,self.V=orbitals(mf)
        occ=mf.mo_occ>0
        self.gap=mf.mo_energy[~occ,None]-mf.mo_energy[occ]
        from speed.packed import Packed
        if packed=='warp':
            from speed.warp_grid import Warp
            self.fast=getattr(self,'action_class',Warp)(mf,retain=projected)
        else:
            self.fast=(Packed if packed else Mixed)(mf,retain=projected)
        self.exact=Exact(mf,self.fast.xc_kernel)
        self.fp64=SimpleNamespace(apply=self.check)
        self.order=0
        self.calls=0
        self.orig=None
        if projected:print("FP64 cache",self.fast.double is not None)

    def projected(self,v):
        # Only a converged first-order solution needs the full Fock matrix.
        if self.fast.double is None or (self.order==1 and self.calls):
            return super().projected(v)
        from speed.packed import grid,df
        if hasattr(self.fast,"streaming"):
            from speed.occ_df import df
        self.calls+=1
        self.F=None
        g,jk,lr=self.fast.double
        U=self.V@v
        return getattr(self,'grid_fn',grid)(g,v)+df(jk,U)+df(lr,U)

    def check(self,dm):
        self.calls+=1
        U=dm.factor_l*.5
        if self.order==1 and self.calls>1:
            return self.exact.first(U,True)
        if self.orig is None:self.orig=self.mf.gen_response(hermi=1)
        return self.orig(tagged(self.C,U,True))

    def solve(self,b):
        self.order+=1
        self.calls=0
        v,err=super().solve(b)
        if self.order==1 and self.F is None:
            self.F=self.exact.first(self.V@v,True)
        return v,err
