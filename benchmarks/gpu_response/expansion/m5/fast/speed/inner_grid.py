"""Compact the provisional Krylov grid using the norms of GGA density rows."""
from types import SimpleNamespace
from cpks_gpu import cp
import numpy as np

from speed.score_grid import score

def reference_score(occ,vir,fw):
    # For a single quadrature point the response is 4 D.T fw D.
    # D[0] = v[0] (x) o[0], D[j] = v[j] (x) o[0] + v[0] (x) o[j].
    # Bound each row norm by the triangle inequality. Use the resulting
    # sum of absolute rank-one contributions as a screening score only.
    g=occ.shape[1]
    o=cp.linalg.norm(occ,axis=2).astype('d')
    v=cp.linalg.norm(vir.reshape(4,g,-1),axis=2).astype('d')
    d=v*o[:1]
    d[1:]+=v[:1]*o[1:]
    s=4*(d*(abs(fw)*d[None]).sum(1)).sum(0)
    return cp.where(cp.isfinite(s),s,cp.inf)

def compact(grid,budget,allow_merge=True):
    if not np.isfinite(budget) or budget<=0:raise ValueError(budget)
    scores=cp.concatenate([score(*block) for block in grid.blocks])
    rank=cp.argsort(scores)
    keep=cp.empty(len(scores),dtype=cp.bool_)
    keep[rank]=cp.cumsum(scores[rank])>budget
    lengths=[o.shape[1] for o,_,_ in grid.blocks]
    ends=np.cumsum(lengths)
    counts=cp.add.reduceat(keep.astype('i'),cp.asarray(ends-lengths)).get()
    # Round up to complete tensor-core tiles, retaining extra rows.
    blocks=[]
    full=[]
    start=0
    for i,(size,count) in enumerate(zip(lengths,counts)):
        o,v,w=grid.blocks[i]
        grid.blocks[i]=None
        n=min(size,(int(count)+31)//32*32)
        if n==size or n==0:
            full.append((o,v,w))
            if n:blocks.append(full[-1])
        else:
            order=cp.argsort(~keep[start:start+size])
            for idx in (order[:n],order[n:]):
                full.append((cp.ascontiguousarray(o[:,idx]),cp.ascontiguousarray(
                    v.reshape(4,size,-1)[:,idx]).reshape(len(idx)*4,-1),cp.ascontiguousarray(w[:,:,idx])))
            blocks.append(full[-2])
        start+=size
    import os
    if os.getenv("QM_INNER_BATCH") and allow_merge:
        limit=int(os.environ["QM_INNER_BATCH"])
        if limit not in (8192,16384,32768):raise ValueError(limit)
        merge(blocks,full,limit)
    tile=int(os.getenv('QM_TILE','0'))
    if tile and allow_merge and blocks and not os.getenv('QM_GRAPH') and os.getenv('QM_HALF_GRID')!='1':
        assert tile in (8,32)
        v=blocks[0][1].shape[1]
        pad=(-v)%tile
        if pad:
            selected={id(b):i for i,b in enumerate(blocks)}
            for i,b in enumerate(full):
                o,a,w=b
                padded=cp.empty((len(a),v+pad),dtype=a.dtype)
                padded[:,:v]=a
                padded[:,v:]=0
                full[i]=(o,padded,w)
                if id(b) in selected:blocks[selected[id(b)]]=full[i]
            print('virtual padding',v,pad,flush=True)
    grid.blocks[:]=full
    assert sum(o.shape[1] for o,_,_ in full)==len(scores)
    print('inner grid',budget,sum(o.shape[1] for o,_,_ in blocks),len(scores),flush=True)
    return SimpleNamespace(blocks=blocks)

def merge(blocks,full,limit):
    """Merge retained MO rows and remaining MO rows separately, without truncation."""
    chosen={id(t) for t in blocks}
    assert len(chosen)==len(blocks)
    blocks.clear()
    extras=[]
    pending=[[],[]]
    counts=[0,0]
    def emit(j):
        src=pending[j]
        if not src:return
        if len(src)==1:out=src[0]
        else:
            o=cp.concatenate([b[0] for b in src],axis=1)
            v=cp.concatenate([b[1].reshape(4,b[0].shape[1],-1) for b in src],axis=1)
            w=cp.concatenate([b[2] for b in src],axis=2)
            out=(o,v.reshape(4*counts[j],-1),w)
        (blocks if j else extras).append(out)
        src.clear()
        counts[j]=0
    before=sum(b[0].shape[1] for b in full)
    for i,b in enumerate(full):
        full[i]=None
        j=int(id(b) in chosen)
        length=b[0].shape[1]
        if counts[j]+length>limit:emit(j)
        pending[j].append(b)
        counts[j]+=length
    for j in (0,1):emit(j)
    full[:]=blocks+extras
    assert sum(b[0].shape[1] for b in full)==before
    print('merged grid',len(chosen),len(blocks),len(full),flush=True)
