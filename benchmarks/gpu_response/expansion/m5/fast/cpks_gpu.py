"""Reusable real, closed-shell, single-GPU DF hybrid-GGA response operator.
No changes to the SCF or the convergence threshold. AO ordering from DF.loop.
"""
import time
import numpy as np
import cupy as cp
from gpu4pyscf.lib.cupy_helper import tag_array
from gpu4pyscf.scf import cphf
from derivatives import cubic_fock,first_rho

def now():
    cp.cuda.Device().synchronize()
    return time.perf_counter()

def orbitals(mf):
    occ=mf.mo_occ>0
    return mf.mo_coeff[:,occ],mf.mo_coeff[:,~occ]

def tagged(C,U,both=True):
    part=U@C.T
    tags=dict(factor_l=2*U,factor_r=C,symmetrize=1)
    if both:tags.update(mo1=U,occ_coeff=C)
    return tag_array(2*(part+part.swapaxes(-1,-2)),**tags)

def grid_blocks(mf,C,V):
    ni=mf._numint
    opt=ni.gdftopt
    coeff=opt.sort_orbitals(cp.hstack([C,V]),axis=[0])
    for ao,idx,w,_ in ni.block_loop(opt._sorted_mol,mf.grids,opt._sorted_mol.nao,1):
        mo=ao.transpose(0,2,1)@coeff[idx]
        yield mo,w

class Grid:
    def __init__(self,mf,C,V,fxc):
        self.occ=C.shape[1]
        self.vir=V.shape[1]
        self.blocks=[]
        p=0
        for mo,w in grid_blocks(mf,C,V):
            g=len(w)
            self.blocks.append((cp.ascontiguousarray(mo[:,:,:self.occ]),
                                cp.ascontiguousarray(mo[:,:,self.occ:]).reshape(-1,self.vir),
                                fxc[:,:,p:p+g]*w))
            p+=g
        assert p==fxc.shape[-1]
    def __call__(self,u):
        result=cp.zeros_like(u)
        for occ,vir,fw in self.blocks:
            # Occupied, virtual products and their three Cartesian derivatives.
            change=(vir@u).reshape(len(u),4,-1,self.occ)
            rho=cp.sum(change*occ[0],axis=-1)
            rho[:,1:]+=cp.sum(change[:,:1]*occ[1:],axis=-1)
            wv=(4*cp.sum(fw[None]*rho[:,None],axis=2)).astype(u.dtype,copy=False)
            z=wv[...,None]*occ[0]
            z[:,0]+=cp.sum(wv[:,1:,:,None]*occ[1:],axis=1)
            result+=vir.T@z.reshape(len(u),-1,self.occ)
        return result

class DF:
    """Keep three-centre integrals in multiplication order and cache B times occupied orbitals."""
    def __init__(self,obj,C,V,hyb,j):
        self.hyb=hyb
        self.C=C
        self.V=V
        self.j=j
        self.blocks=[]
        if obj._cderi is None:raise ValueError('Expected DF tensors after SCF')
        for eri,_ in obj.loop(blksize=512,unpack=True):
            b=cp.ascontiguousarray(eri.transpose(1,0,2)).reshape(-1,len(C))
            bc=(b@C).reshape(len(C),-1,C.shape[1])
            by_occ=bc.reshape(len(C),-1)
            by_aux=cp.ascontiguousarray(bc.transpose(1,0,2)).reshape(len(eri),-1) if j else None
            self.blocks.append((b,by_occ,by_aux))
    def __call__(self,U):
        m,n,o=U.shape
        result=cp.zeros((m,self.V.shape[1],o))
        for b,bc,by_aux in self.blocks:
            # K[D1] = 2 ((B U)(B C)^T + transpose), D1 = 2(U C^T + C U^T).
            vk=(b@U).reshape(m,n,-1)@bc.T
            result-=self.hyb*(self.V.T@(vk+vk.transpose(0,2,1))@self.C)
            if self.j:
                result+=4*(self.V.T@((U.reshape(m,-1)@by_aux.T@by_aux).reshape(m,n,o)))
        return result

class Response:
    def __init__(self,mf,kind):
        self.mf=mf
        self.kind=kind
        self.C,self.V=orbitals(mf)
        self.calls=0
        if kind in ('factor','dual'):
            self.apply=mf.gen_response(hermi=1)
            return
        ni=mf._numint
        assert ni._xc_type(mf.xc)=='GGA' and not mf.do_nlc() and mf.mol.spin==0
        omega,alpha,hyb=ni.rsh_and_hybrid_coeff(mf.xc,0)
        assert omega>0 and hyb>0 and alpha>hyb
        self.xc_kernel=ni.cache_xc_kernel(mf.mol,mf.grids,mf.xc,mf.mo_coeff,mf.mo_occ,0)
        fx=self.xc_kernel[2]
        self.grid=Grid(mf,self.C,self.V,fx)
        self.omega,self.hyb,self.lr=omega,hyb,alpha-hyb
        if kind=='cached':
            self.global_df=DF(mf.with_df,self.C,self.V,hyb,True)
            with mf.with_df.range_coulomb(omega,None,None) as obj:
                self.lr_df=DF(obj,self.C,self.V,alpha-hyb,False)
    def __call__(self,r):
        self.calls+=1
        C,V=self.C,self.V
        u=r.reshape(-1,V.shape[1],C.shape[1])
        U=V@u
        if self.kind in ('factor','dual'):
            return V.T@self.apply(tagged(C,U,self.kind=='dual'))@C
        y=self.grid(u)
        if self.kind=='cached':
            return y+self.global_df(U)+self.lr_df(U)
        dm=tagged(C,U)
        j,k=self.mf.get_jk(self.mf.mol,dm,hermi=1)
        lr=self.mf.get_k(self.mf.mol,dm,1,self.omega)
        return y+V.T@(j-.5*(self.hyb*k+self.lr*lr))@C

def solve(mf,op,kind):
    start=now()
    response=Response(mf,kind)
    C,V=response.C,response.V
    b=V.T@op@C
    mid=now()
    u=cphf.solve(response,mf.mo_energy,mf.mo_occ,b,tol=1e-9,max_cycle=60)[0].reshape(b.shape)
    occ=mf.mo_occ>0
    gap=mf.mo_energy[~occ,None]-mf.mo_energy[occ]
    residual=float(cp.abs(gap*u+response(u)+b).max())
    if residual>=1e-6 or not np.isfinite(residual):raise RuntimeError(residual)
    end=now()
    return u,dict(kind=kind,setup=mid-start,krylov=end-mid,seconds=end-start,calls=response.calls,residual=residual)

def cubic(mf,op,u,F1):
    C,V=orbitals(mf)
    U=V@u
    b=cubic_fock(cp,C,U,u,F1)
    n=len(op)
    ni=mf._numint
    for mo,w in grid_blocks(mf,C,V):
        o=mo[:,:,:C.shape[1]]
        v=mo[None,:,:,C.shape[1]:]@u[:,None]
        rho=2*cp.sum(o*o[0],axis=-1)
        rho[1:]*=2
        dr=4*cp.sum(v*o[0],axis=-1)
        dr[:,1:]+=4*cp.sum(v[:,:1]*o[1:],axis=-1)
        kxc=ni.eval_xc_eff(mf.xc,rho,deriv=3,xctype='GGA',spin=0)[3]
        # Contract derivatives locally at each point, then sum over quadrature.
        k=(kxc*(w/6)).transpose(3,0,1,2)
        p=cp.ascontiguousarray(dr.transpose(2,0,1))
        g=len(w)
        tmp=(p@k.reshape(g,4,16)).reshape(g,n,4,4)
        tmp=(tmp@p[:,None].transpose(0,1,3,2)).transpose(0,1,3,2)
        b+=cp.sum(tmp.reshape(g,n*n,4)@p.transpose(0,2,1),axis=0).reshape(n,n,n)
    return b
