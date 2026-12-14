"""Use reduced precision only to initialize SCF. Finish with stock FP64 potentials."""
import os
from cpks_gpu import cp
from speed.scf_reuse import kernel
from contextlib import nullcontext

def trial(mf,limit=6,active=None,finish=None):
    J,K=mf.get_jk,mf.get_k
    cache={}
    w=mf._numint.rsh_and_hybrid_coeff(mf.xc,0)[0]
    n=mf.mol.nao
    reuse=finish is not None and os.getenv("QM_EXCHANGE_REUSE") in ("both","audit","guard")
    if reuse:from speed.exchange_reuse import capture
    stats=[0,0]
    triangle=os.getenv("QM_START_GRAM")=="triangle"
    if triangle:from speed.symmetric_k import startup_triangle
    anchors={}
    updates=[0,0]
    def shifted(dm,lr,stock):
        from speed.exchange_delta import occupied,factors,update
        key=w if lr else 0
        if finish() or key not in cache:
            return stock()
        c=occupied(dm)
        if key not in anchors:
            exact=stock()
            # GPU4PySCF scales exchange in-place when combining the ranges.
            anchors[key]=(c,exact.copy())
            return exact
        c0,k0=anchors[key]
        packed=factors(c0,c)
        if packed is None:return stock()
        updates[int(lr)]+=1
        return update(cache[key],packed,k0)
    def warm(dm,lr):
        key=w if lr else 0
        if key not in cache:
            with (mf.with_df.range_coulomb(w,None,None) if lr else nullcontext(mf.with_df)) as df:
                if df._cderi is None or df.naux*n*n*4>(cp.cuda.runtime.memGetInfo()[0]+(cp.get_default_memory_pool().free_bytes() if os.environ.get('QM_GC') in ('slab','persist','layered') else 0))//3:
                    return None
                opts={}
                if os.getenv("QM_DIRECT_DF"):
                    from speed.metric import PanelDF
                    if isinstance(df,PanelDF):opts["startup"]=True
                cache[key]=[cp.ascontiguousarray(x.transpose(1,0,2),dtype=cp.float32).reshape(-1,n)
                            for x,_ in df.loop(blksize=256,unpack=True,**opts)]
        mask=dm.mo_occ>0
        C=(dm.mo_coeff[:,mask]*cp.sqrt(dm.mo_occ[mask])).astype(cp.float32)
        vk=cp.zeros((n,n))
        for b in cache[key]:
            v=(b@C).reshape(n,-1)
            if triangle:startup_triangle(v,vk)
            else:vk+=v@v.T
        stats[int(lr)]+=1
        return vk
    def jk(mol,dm,hermi=1,*args,**kw):
        if not args and not kw and hermi==1 and hasattr(dm,'mo_coeff') and stats[0]<limit and (active is None or active()):
            k=warm(dm,False)
            if k is not None:
                return J(mol,dm,hermi,True,False)[0],k
        if finish is not None and not active() and not finish() and not args and not kw and hermi==1 and hasattr(dm,'mo_coeff'):
            # Request full-precision J independently during delta updates.
            if 0 in cache and 0 not in anchors:
                j0,k0=J(mol,dm,hermi)
                from speed.exchange_delta import occupied
                anchors[0]=(occupied(dm),k0.copy())
                return j0,k0
            if 0 in anchors:
                return J(mol,dm,hermi,True,False)[0],shifted(dm,False,lambda:J(mol,dm,hermi)[1])
        if (finish is not None and finish()) or (finish is None and (stats[0]>=limit or (active is not None and not active()))):cache.clear()
        if reuse and finish() and not args and not kw:
            with capture(mf,dm,True):return J(mol,dm,hermi,*args,**kw)
        return J(mol,dm,hermi,*args,**kw)
    def k(mol,dm,hermi=1,omega=None,**kw):
        if omega==w and hermi==1 and not kw and hasattr(dm,'mo_coeff') and stats[1]<limit and (active is None or active()):
            val=warm(dm,True)
            if val is not None:return val
        if reuse and finish() and omega==w:
            with capture(mf,dm,False):return K(mol,dm,hermi,omega=omega,**kw)
        if finish is not None and not active() and omega==w and hermi==1 and not kw and hasattr(dm,'mo_coeff'):
            return shifted(dm,True,lambda:K(mol,dm,hermi,omega=omega))
        return K(mol,dm,hermi,omega=omega,**kw)
    mf.get_jk,mf.get_k=jk,k
    try:
        if os.getenv("QM_GRAM"):
            from speed.symmetric_k import enable
            with enable(os.environ["QM_GRAM"]):hit=kernel(mf)
        else:hit=kernel(mf)
    finally:
        del mf.get_jk,mf.get_k
        cache.clear()
    if active is None and (not mf.converged or mf.cycles<=limit+2):
        mf.kernel(dm0=mf.make_rdm1())
    if finish is not None:print("exchange updates",updates)
    return hit,stats
