"""Full-grid GGA action on the occupied orbitals for the final SCF test."""
from cpks_gpu import cp

def action(mf,dm,s,save,source):
    ni=mf._numint
    opt=ni.gdftopt
    sm=opt._sorted_mol
    grids=mf.grids
    c=dm.mo_coeff[:,dm.mo_occ>0]
    occ=opt.sort_orbitals(c,axis=[0])
    def blocks():
        return ni.block_loop(sm,grids,sm.nao,1,max_memory=None,grid_range=(0,len(grids.weights)))
    save.clear()
    source[:]=[dm.mo_coeff,dm.mo_occ]
    vals=[]
    for ao,idx,_,_ in blocks():
        y=ao.transpose(0,2,1)@occ[idx]
        save.append(y)
        vals.append(cp.sum(y*y[0],axis=2))
    rho=cp.hstack(vals)
    rho*=4
    rho[0]*=.5
    exc,v=ni.eval_xc_eff(mf.xc,rho,deriv=1,xctype='GGA',spin=0)[:2]
    den=rho[0]*grids.weights
    w=v*grids.weights
    # For density rho and gradient g, V C has one derivative on either
    # factor. Contract V with C before forming any AO-by-AO products.
    a=0
    vc=cp.zeros_like(occ)
    for y,(ao,idx,weights,_) in zip(save,blocks(),strict=True):
        b=a+len(weights)
        z=w[:,a:b,None]*y[0]
        z[0]+=cp.sum(w[1:,a:b,None]*y[1:],axis=0)
        partial=(ao@z).sum(axis=0)
        cp.add.at(vc,idx,partial)
        a=b
    assert a==len(grids.weights)
    vc=opt.unsort_orbitals(vc,axis=[0])
    # A symmetric extension with exact occupied columns and zero VV block.
    dual=s@c
    t=(vc-.5*dual@(c.T@vc))@dual.T
    return float(den.sum()),float(den@exc.reshape(-1)),t+t.T

from contextlib import contextmanager

@contextmanager
def exchange(mf,c,s,probe):
    """Project each density-fitted exchange Gram product in FP64."""
    from gpu4pyscf.df import df_jk
    from cpks_gpu import now
    original=df_jk.contract
    dual=s@c
    def contract(pattern,a,b,*args,**kw):
        out=kw.get('out')
        if not (pattern=='nikL,njkL->nij' and a is b and a.shape[0]==1 and
                a.dtype==cp.float64 and a.flags.c_contiguous and not args and
                set(kw)=={'out','beta'} and kw['beta']==1 and out.flags.c_contiguous
                and out.shape==(1,len(c),len(c)) and out.dtype==cp.float64):
            return original(pattern,a,b,*args,**kw)
        x=a.reshape(len(c),-1)
        # Large products already have a faster emulated FP64 path.
        if not probe and len(c)>=360 and x.size*len(c)>=180000000:
            return original(pattern,a,b,*args,**kw)
        if probe:start=now()
        y=x@(x.T@c)
        t=(y-.5*dual@(c.T@y))@dual.T
        z=t+t.T
        if probe:
            old=out[0].copy()
            t1=now()
            result=original(pattern,a,b,*args,**kw)
            t2=now()
            err=float(abs((out[0]-old-z)@c).max())
            print('terminal exchange',err,t1-start,t2-t1,flush=True)
            assert err<1e-9
            return result
        out[0]+=z
        return out
    df_jk.contract=contract
    try:yield
    finally:df_jk.contract=original
