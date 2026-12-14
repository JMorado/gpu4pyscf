"""Augmented block Krylov iterations for two right-hand sides of one Hessian."""
from cpks_gpu import cp

def augment(t,matvec,storage,steps,method):
    # Rows store orthonormal vectors and their preconditioned Hessian images.
    # Always recompute the final residual independently of the stored images.
    if method=="fresh":
        storage=[]
        method="augment"
    if storage and len(storage[0])+steps*len(t)>t.shape[1]:
        storage.clear()
    a,b=storage if storage else (None,None)
    h=t
    if method=="augment" and a is not None:
        h=t-cp.linalg.solve(b@b.T,b@t.T).T@b
    for i in range(steps):
        if a is not None:
            for _ in range(2):
                h=h-(h@a.T)@a
        q=cp.linalg.qr(h.T,mode='reduced')[0].T.copy()
        h=matvec(q)
        if a is None:
            a,b=q,h
        else:
            a=cp.concatenate((a,q))
            b=cp.concatenate((b,h))
        if method in ("minres","augment"):
            # Project onto actual images, even if the mixed operator differs
            # slightly from its adjoint. The preconditioned matrix is near I.
            weights=cp.linalg.solve(b@b.T,b@t.T).T
        else:
            reduced=a@b.T
            weights=cp.linalg.solve(.5*(reduced+reduced.T),a@t.T).T
        storage[:]=[a,b]
        residual=t-weights@b
        yield -weights@a,residual
        # An existing subspace is generally not invariant under the Hessian.
        # Include its out-of-space contribution when choosing the next block.
        if method=="augment":
            h=residual
