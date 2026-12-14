"""Mixed-precision potential for the SCF reference used in difference updates."""
from cpks_gpu import cp

def potential(a,w,mode):
    # Row i of a and w corresponds to the same AO. Use Cauchy-Schwarz
    # to rank the largest possible entries of the symmetrized product.
    if mode.startswith('fixed'):
        from speed import fp64_engine as fe
        bits=int(mode[5:])
        if bits not in (32,36,40,48):raise ValueError(mode)
        if len(a)<224 or a.shape[1]!=4096:return a@w.T
        with fe.fixed_precision(bits):
            return fe.product(a,w.T)
    x=a.astype(cp.float32)
    y=w.astype(cp.float32)
    out=(x@y.T).astype(cp.float64)
    if mode=='single':return out
    if mode not in ('quarter','half'):raise ValueError(mode)
    n=len(a)
    k=min(n,32*((n+(127 if mode=='quarter' else 63))//(128 if mode=='quarter' else 64)))
    u=cp.sum(x*x,axis=1)
    v=cp.sum(y*y,axis=1)
    order=cp.argsort(-(u*v.max()+v*u.max()))[:k]
    out[order[:,None],order[None,:]]=a[order]@w[order].T
    return out

def orbitals(ao,c,mode):
    """Evaluate all four channels of the provisional SCF anchor together."""
    from speed import fp64_engine as fe
    _,n,g=ao.shape
    def evaluate(bits):
        if not bits:return ao.transpose(0,2,1)@c
        a=cp.ascontiguousarray(ao.transpose(0,2,1)).reshape(4*g,n)
        out=cp.empty((4*g,c.shape[1]),dtype=cp.float64)
        with fe.fixed_precision(bits):fe._engine.run(a,c,out)
        return out.reshape(4,g,-1)
    if mode!='probe':return evaluate(int(mode))
    from cpks_gpu import now
    ref=evaluate(0)
    for bits in (0,36,44,52):
        y=evaluate(bits)
        t=now()
        for _ in range(5):y=evaluate(bits)
        ms=200*(now()-t)
        print('anchor_mo',n,c.shape[1],bits,ms,float(cp.max(abs(y-ref))),flush=True)
    return ref
