"""Low precision Coulomb and exchange contractions on the mixed DF cache."""
from cpks_gpu import cp,tagged

def induced_pair(response,u):
    C,V=response.C,response.V
    mf=response.mf
    U=V@u
    A=u.swapaxes(1,2)@u
    D1=tagged(C,U,False)
    D2=2*(U@U.swapaxes(1,2)-C@A@C.T)
    ni=mf._numint
    rho,vxc,fxc=ni.cache_xc_kernel(mf.mol,mf.grids,mf.xc,mf.mo_coeff,mf.mo_occ,0)
    X=ni.nr_rks_fxc(mf.mol,mf.grids,mf.xc,None,cp.concatenate([D1,D2]),0,1,rho,vxc,fxc)
    f,g=cp.split(X,2)
    m,n,o=U.shape
    U=U.astype(cp.float32)
    A=A.astype(cp.float32)
    packed=U.transpose(1,0,2).reshape(n,m*o)
    for obj in [response.fast.global_df,response.fast.lr_df]:
        for b,bc,by_aux in obj.blocks:
            l=len(b)//n
            bu=(b@packed).reshape(n,l,m,o).transpose(2,0,1,3).copy()
            ca=(bc.reshape(n*l,o)@A).reshape(m,n,l*o)
            if obj.j:
                left=4*(U.reshape(m,-1)@by_aux.T)
                right=2*((bu*U[:,:,None]).sum((1,3))-(ca.reshape(m,n,l,o)*obj.C[:,None]).sum((1,3)))
                jj=cp.concatenate([left,right])@b.reshape(n,l,n).transpose(1,0,2).reshape(l,n*n)
                f+=jj[:m].reshape(m,n,n)
                g+=jj[m:].reshape(m,n,n)
            bu=bu.reshape(m,n,l*o)
            k=bu@bc.T
            f-=obj.hyb*(k+k.swapaxes(1,2))
            g-=obj.hyb*(bu@bu.swapaxes(1,2)-ca@bc.T)
    return f,g

def solve_screen(response,b,steps):
    from targeted import solve_batch
    gap=cp.sqrt(response.gap).ravel()
    def mv(q):return q+response.fast((q/gap).reshape(b.shape)).reshape(len(b),-1)/gap
    for u,r in solve_batch(b.reshape(len(b),-1)/gap,mv,steps):pass
    return (u/gap).reshape(b.shape),float(cp.max(cp.abs(r*gap)))

from cpks_gpu import Response,orbitals
from mixed import Mixed

class CompactDF:
    """Transform each density-fitting block in double precision, then release it."""
    def __init__(self,obj,C,V,hyb,j):
        self.C=C.astype(cp.float32)
        self.V=V.astype(cp.float32)
        self.j,self.hyb=j,hyb
        self.blocks=[]
        for eri,_ in obj.loop(blksize=128,unpack=True):
            b=cp.ascontiguousarray(eri.transpose(1,0,2)).reshape(-1,len(C))
            bc=(b@C).reshape(len(C),-1,C.shape[1]).astype(cp.float32)
            aux=cp.ascontiguousarray(bc.transpose(1,0,2)).reshape(len(eri),-1) if j else None
            self.blocks.append((b.astype(cp.float32),bc.reshape(len(C),-1),aux))
            del b,bc,eri
    from cpks_gpu import DF
    __call__=DF.__call__

class CompactMixed(Mixed):
    def __init__(self,mf):
        Response.__init__(self,mf,'grid')
        self.grid.blocks=[(a.astype(cp.float32),v.astype(cp.float32),w) for a,v,w in self.grid.blocks]
        self.global_df=CompactDF(mf.with_df,self.C,self.V,self.hyb,True)
        with mf.with_df.range_coulomb(self.omega,None,None) as obj:
            self.lr_df=CompactDF(obj,self.C,self.V,self.lr,False)
        self.kind='cached'
        self.C=self.C.astype(cp.float32)
        self.V=self.V.astype(cp.float32)

class ScreenResponse:
    def __init__(self,mf):
        self.mf=mf
        self.fast=CompactMixed(mf)
        self.C,self.V=orbitals(mf)
        occ=mf.mo_occ>0
        self.gap=mf.mo_energy[~occ,None]-mf.mo_energy[occ]
