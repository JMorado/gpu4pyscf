"""Trial residual with mixed exchange and FP64 Coulomb. No acceptance here."""
import os
from types import SimpleNamespace
from cpks_gpu import cp
from speed.warp_grid import grid
from speed.occ_df import df

def interim(solver,v):
    fast=solver.fast
    g,j,l=fast.double
    if fast.streaming:
        raise ValueError("resident DF required")
    U=solver.V@v
    m,n,h=U.shape
    flat=U.reshape(m,-1)
    coul=cp.zeros_like(flat)
    for _,_,aux in j.blocks:
        coul+=(flat@aux.T)@aux
    single=SimpleNamespace(**vars(fast.global_df))
    single.j=False
    X=U.astype('f')
    return (4*(solver.V.T@coul.reshape(m,n,h))+grid(fast.grid,v.astype('f'))
            +df(single,X)+df(fast.lr_df,X))

def split(solver,v,mask=False,ranked=False):
    """Refinement only. Rank auxiliary directions by occupied coupling."""
    fast=solver.fast
    strategy=os.getenv("QM_SECOND_PREDICT","ranked") if ranked and solver.order==2 else "ranked"
    if strategy=="coul":
        # The provisional exchange uses resident FP32 factors for both ranges.
        # The Coulomb projection still uses the full FP64 occupied factors.
        U=solver.V@v
        flat=U.reshape(len(U),-1)
        result=grid(fast.grid,v.astype('f')).astype('d')
        coul=cp.zeros_like(flat)
        X=U.astype('f')
        for obj,s in zip(fast.double[1:],(fast.global_df,fast.lr_df),strict=True):
            if obj.j:
                for _,_,aux in obj.blocks:
                    coul+=(flat@aux.T)@aux
            single=SimpleNamespace(**vars(s))
            single.j=False
            result+=df(single,X)
        print('second predictor',strategy,flush=True)
        return result+4*(solver.V.T@coul.reshape(U.shape))
    if strategy not in ('ranked','half','quarter'):raise ValueError(strategy)
    if strategy!='ranked':print('second predictor',strategy,flush=True)
    _,j,l=fast.double
    U=solver.V@v
    m,n,h=U.shape
    X=U.astype('f')
    flat=U.reshape(m,-1)
    coul=cp.zeros_like(flat)
    result=grid(fast.grid,v.astype('f')).astype('d')
    # Only the two trial solves share these exchange factors. Release
    # them before the final projection. Keep the exact DF objects intact.
    if solver.order==2 and strategy=='ranked' and hasattr(fast,'pred_cache'):
        for _,_,aux in j.blocks:
            coul+=(flat@aux.T)@aux
        for t in fast.pred_cache:
            result+=df(t,U if t.C.dtype==cp.float64 else X)
        del fast.pred_cache
        return result+4*(solver.V.T@coul.reshape(m,n,h))
    cache=None
    if (os.getenv('QM_PRED_CACHE')=='on' and ranked and not mask
        and solver.order==1 and not fast.streaming
        and os.getenv('QM_SECOND_PREDICT','ranked')=='ranked'):
        free=cp.cuda.runtime.memGetInfo()[0]+cp.get_default_memory_pool().free_bytes()
        need=sum(a.nbytes+d.nbytes for obj in (j,l) for a,d,_ in obj.blocks)
        if free>need+(5<<30):
            cache=[]
            print('reuse trial exchange',need,flush=True)
    for obj,s in ((j,fast.global_df),(l,fast.lr_df)):
        for (B,BC,aux),(b,bc,_) in zip(obj.blocks,s.blocks,strict=True):
            if aux is not None:
                coul+=(flat@aux.T)@aux
            P=BC.shape[1]//h
            strength=cp.sum(BC.reshape(n,P,h)**2,axis=(0,2))
            order=cp.argsort(-strength)
            width=(32 if fast.streaming else 64) if ranked else 128
            width*=dict(ranked=1,half=2,quarter=4)[strategy]
            k=min(P,16*((P+width-1)//width))
            # Both exchange contractions contain BC. Zeroing just its
            # promoted columns removes those directions from both terms.
            parts=[(order[:k],B,BC,U,obj)]
            if mask and k<P:
                weak=bc.copy()
                weak.reshape(n,P,h)[:,order[:k],:]=0
                result+=df(SimpleNamespace(C=s.C,V=s.V,hyb=s.hyb,j=False,blocks=[(b,weak,None)]),X)
            elif k<P:
                parts.append((order[k:],b,bc,X,s))
            for ids,A,D,w,t in parts:
                if not len(ids):continue
                a=cp.ascontiguousarray(A.reshape(n,P,n)[:,ids,:]).reshape(-1,n)
                d=cp.ascontiguousarray(D.reshape(n,P,h)[:,ids,:]).reshape(n,-1)
                factor=SimpleNamespace(C=t.C,V=t.V,hyb=t.hyb,j=False,blocks=[(a,d,None)])
                result+=df(factor,w)
                if cache is not None:cache.append(factor)
    if cache is not None:fast.pred_cache=cache
    return result+4*(solver.V.T@coul.reshape(m,n,h))
