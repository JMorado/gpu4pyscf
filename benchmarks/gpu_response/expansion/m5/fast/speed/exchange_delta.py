"""Exchange difference on an orthogonally aligned occupied subspace."""
import numpy as np
from cpks_gpu import cp

def occupied(dm):
    mask=dm.mo_occ>0
    return dm.mo_coeff[:,mask]*cp.sqrt(dm.mo_occ[mask])

def factors(c0,c):
    # Rotate columns with an orthogonal matrix. This leaves C C.T invariant.
    u,_,vt=np.linalg.svd((c.T@c0).get(),full_matrices=False)
    aligned=c@cp.asarray(u@vt)
    d=aligned-c0
    if float(cp.linalg.norm(d))>1e-3*float(cp.linalg.norm(c0)):
        return None
    return cp.concatenate((d,.5*(aligned+c0)),axis=1).astype('f')

def update(blocks,packed,anchor):
    n=len(anchor)
    diff=cp.zeros_like(anchor)
    for b in blocks:
        pair=(b@packed).reshape(n,-1,2,packed.shape[1]//2)
        x=pair[:,:,0].reshape(n,-1)
        y=pair[:,:,1].reshape(n,-1)
        diff+=x@y.T
    return anchor+diff+diff.T

def prebuild(mf):
    """Prepare both ranges before the first tagged-density exchange request."""
    w=mf._numint.rsh_and_hybrid_coeff(mf.xc,0)[0]
    assert w>0 and mf.with_df._cderi is None
    mf.with_df.build()
    import os
    with mf.with_df.range_coulomb(w,None,None) as lr:
        if os.getenv('QM_DF_SETUP')=='share' and getattr(mf.with_df,'panel_used',False):
            lr._shared_setup=mf.with_df
        lr.build(omega=w)
