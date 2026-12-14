"""Screen provisional points by the first GGA potential contribution."""
import numpy as np
from cpks_gpu import cp

def score(a,aw):
    # Frobenius norm bound for a w.T + w a.T at each point.
    x=cp.sum(a*a,axis=0).astype('d')
    y=cp.sum(aw*aw,axis=0).astype('d')
    s=2*cp.sqrt(x*y)
    return cp.where(cp.isfinite(s),s,cp.inf)

def compact(cache,scores,budget):
    if not cache or len(cache)!=len(scores):return None
    s=cp.concatenate(scores)
    order=cp.argsort(s)
    keep=cp.empty(len(s),dtype=cp.bool_)
    keep[order]=cp.cumsum(s[order])>budget
    lengths=np.array([len(b[2]) for b in cache])
    assert lengths.sum()==len(s)
    offsets=lengths.cumsum()-lengths
    counts=cp.add.reduceat(keep.astype('i'),cp.asarray(offsets)).get()
    if counts.sum()==0:return None
    for j,(start,g,k) in enumerate(zip(offsets,lengths,counts)):
        size=min(int(g),max(32,32*((int(k)+31)//32)))
        if size==g:continue
        a,idx,w,c=cache[j]
        sel=cp.argsort(~keep[start:start+g])[:size]
        cache[j]=(cp.ascontiguousarray(a[:,:,sel]),idx,w[sel],c[sel])
    weights=cp.concatenate([b[2] for b in cache])
    print('startup points',budget,len(weights),len(s),flush=True)
    return weights
