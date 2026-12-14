"""Balanced spatial partitions based on dispersion within each group."""
import numpy as np
from cpks_gpu import cp

def partition(coords,atoms,block,method):
    n=len(coords)
    idx=cp.arange(n,dtype=cp.int32)
    blocks=(n+block-1)//block
    depth=(blocks-1).bit_length()
    x=coords-atoms.mean(0)
    # Only the keys change. The full original quadrature is retained.
    if method in ('axis','radial','principal'):
        if method=='principal':
            x=x@cp.linalg.eigh((atoms-atoms.mean(0)).T@(atoms-atoms.mean(0)))[1]
        x=cp.clip(x,-20.,20.)
        if method=='radial':x=cp.column_stack((x,1.4*cp.linalg.norm(x,axis=1)))
    elif method in ('distance','log','support','square','pc1','pc2','bisect','bisect2') or method.startswith(('cap','pow','shell','near')):
        r=cp.sqrt(cp.maximum(0.,(coords*coords).sum(1)[:,None]+(atoms*atoms).sum(1)-2*coords@atoms.T))
        if method=='distance':x=cp.minimum(r,14.)
        elif method.startswith('cap'):x=cp.minimum(r,float(method[3:]))
        elif method.startswith('pow'):x=cp.minimum(r,14.)**float(method[3:])
        elif method.startswith('shell'):x=cp.tanh((r-float(method[5:]))/2.)
        elif method.startswith('near'):x=cp.minimum(r,float(method[4:]))**2
        elif method in ('square','pc1','pc2','bisect','bisect2'):x=cp.minimum(r,14.)**2
        elif method=='log':x=cp.log1p(cp.minimum(r,14.))
        else:x=cp.exp(-r/4.)
    else:raise ValueError(method)
    x=cp.ascontiguousarray(x,dtype=cp.float32)
    for k in range(depth):
        edges=np.arange(2**k+1)*blocks//(2**k)*block
        edges[-1]=n
        starts=cp.asarray(edges[:-1])
        a=x[idx]
        total=cp.add.reduceat(a,starts,axis=0)
        sq=cp.add.reduceat(a*a,starts,axis=0)
        axis=cp.argmax(sq-total*total/cp.asarray(np.diff(edges))[:,None],axis=1)
        group=cp.searchsorted(starts[1:],cp.arange(n),side='right')
        z=a[cp.arange(n),axis[group]]
        if method.startswith(('pc','bisect')):
            # Refine a bounded-distance partition using all nuclei. Keep
            # ordering keys in disjoint ranges even when scores are large.
            mean=(total/cp.asarray(np.diff(edges))[:,None]).astype(cp.float32)
            centered=a-mean[group]
            for _ in range(2 if method in ('pc2','bisect2') else 1):
                if method.startswith('pc'):
                    z=z-cp.add.reduceat(z,starts)[group]/cp.asarray(np.diff(edges),dtype='f')[group]
                else:
                    local=cp.argsort(group.astype('d')+.5+cp.arctan(z.astype('d'))/np.pi)
                    z=cp.empty(n,dtype='f')
                    cuts=cp.asarray((edges[:-1]+edges[1:])//2)
                    z[local]=cp.where(cp.arange(n)<cuts[group],-1.,1.).astype('f')
                direction=cp.add.reduceat(centered*z[:,None],starts,axis=0)
                direction/=cp.maximum(cp.linalg.norm(direction,axis=1,keepdims=True),1e-15)
                z=(centered*direction[group]).sum(1)
            z=z.astype('d')
        key=group+.5+cp.arctan(z)/np.pi
        idx=idx[cp.argsort(key)]
    return idx

def audit_original(mf,C,V,gap,data):
    """Rebuild the potential and response on the original Cartesian partitions."""
    import copy
    from cpks_gpu import tagged
    from gpu4pyscf.dft.numint import MIN_BLK_SIZE
    from speed.local_grid import gpu_order,reorder
    ref=object.__new__(type(mf))
    vars(ref).update(vars(mf))
    import os
    if os.getenv("QM_NATIVE_DF_AUDIT")=="1" or os.getenv("QM_METRIC") in ("both48","both40","both56"):
        from gpu4pyscf.df.df import DF
        ref.with_df=DF(ref.mol,mf.with_df.auxbasis)
        assert ref.with_df is not mf.with_df and ref.with_df._cderi is None
        print("original ordering with fresh native DF",flush=True)
    ref.grids=copy.copy(mf.grids)
    ref.grids.reset(mf.mol)
    ref.grids.build(sort_grids=False)
    reorder(ref.grids,gpu_order(ref.grids.coords,MIN_BLK_SIZE))
    assert ref.grids.level==3 and len(ref.grids.weights)==len(mf.grids.weights)
    dm=ref.make_rdm1()
    h=ref.get_hcore()
    pot=ref.get_veff(ref.mol,dm)
    f=ref.get_fock(h,ref.get_ovlp(),pot,dm)
    de=abs(float(ref.energy_tot(dm,h,pot))-float(mf.e_tot))
    grad=float(cp.linalg.norm(ref.get_grad(ref.mo_coeff,ref.mo_occ,f)))
    response=ref.gen_response(hermi=1)
    residual=[]
    for rhs,val in data:
        op=response(tagged(C,V@val,False))
        residual.append(float(cp.max(cp.abs(rhs+gap*val+V.T@op@C))))
    print('original ordering check',de,grad,*residual,flush=True)
    assert de<1e-10 and grad<1e-5 and len(residual)==2 and max(residual)<1e-7
    return np.asarray([de,grad,*residual])
