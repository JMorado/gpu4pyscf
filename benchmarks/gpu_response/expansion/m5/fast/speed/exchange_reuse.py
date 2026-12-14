"""One-use transfer of occupied three-centre factors from the final closed-shell SCF."""
from contextlib import contextmanager
import math
import os
from cpks_gpu import cp,DF

@contextmanager
def capture(mf,dm,coulomb):
    from gpu4pyscf.df import df_jk
    cache=vars(mf).setdefault('_scf_projections',{})
    cache.pop(coulomb,None)
    if not hasattr(dm,'mo_coeff'):
        yield
        return
    source=mf.with_df
    if not coulomb:
        if len(source._rsh_df)!=1:
            yield
            return
        source=next(iter(source._rsh_df.values()))
    packed=source._cderi[0]
    n,o=mf.mol.nao,mf.mol.nelectron//2
    need=n*o*len(packed)*8
    free=cp.cuda.runtime.memGetInfo()[0]+cp.get_default_memory_pool().free_bytes()
    if not isinstance(packed,cp.ndarray) or need+(5<<30)>free:
        yield
        return
    original=df_jk.contract
    pos=0
    saved=cp.empty((n,len(packed),o),dtype=cp.float64)
    def record(pattern,a,b,*args,**kw):
        nonlocal pos
        result=original(pattern,a,b,*args,**kw)
        if pattern=='Lij,njk->nikL' and b.shape==(1,n,o):
            p=len(a)
            assert pos+p<=len(packed) and kw['out'].shape==(1,n,o,p)
            cp.multiply(kw['out'][0].transpose(0,2,1),1/math.sqrt(2),out=saved[:,pos:pos+p])
            pos+=p
        return result
    df_jk.contract=record
    try:yield
    finally:df_jk.contract=original
    if pos==len(packed):
        cache[coulomb]=(packed,dm.mo_coeff,dm.mo_occ,saved)

def take(mf,obj,C,j):
    rec=vars(mf).get('_scf_projections',{}).pop(j,None)
    if rec is None:return None
    packed,coeff,occ,saved=rec
    if (packed is not obj._cderi[0] or not cp.array_equal(occ,mf.mo_occ)
        or not cp.all(occ[occ>0]==2) or not cp.array_equal(coeff[:,occ>0],C)):
        return None
    print('occupied exchange reuse',j,saved.shape,flush=True)
    return saved

def projected(b,c,record,start,count):
    if record is None:return (b@c).reshape(len(c),count,-1)
    bc=cp.ascontiguousarray(record[:,start:start+count])
    if os.getenv('QM_EXCHANGE_REUSE') in ('guard','audit'):
        assert bool(cp.allclose(bc,(b@c).reshape(bc.shape),rtol=1e-11,atol=1e-12))
    return bc

class Resident(DF):
    def __init__(self,obj,C,V,hyb,j,record):
        self.hyb,self.C,self.V,self.j=hyb,C,V,j
        self.blocks=[]
        start=0
        for eri,_ in obj.loop(blksize=512,unpack=True):
            b=cp.ascontiguousarray(eri.transpose(1,0,2)).reshape(-1,len(C))
            bc=projected(b,C,record,start,len(eri))
            aux=cp.ascontiguousarray(bc.transpose(1,0,2)).reshape(len(eri),-1) if j else None
            self.blocks.append((b,bc.reshape(len(C),-1),aux))
            start+=len(eri)
        assert start==record.shape[1]
