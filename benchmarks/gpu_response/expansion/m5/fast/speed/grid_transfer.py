"""One-use FP64 grid transfer between final SCF and response setup."""
from cpks_gpu import cp

def store(mf,blocks,state):
    key=state.get('key')
    if not blocks or not key or key[0] or not mf.converged:return
    if key[1:6]!=(id(mf._numint.gdftopt._sorted_mol),id(mf.grids.coords),
                  id(mf.grids.weights),mf._numint.gdftopt._sorted_mol.nao,1):return
    if sum(len(w) for a,i,w,c in blocks)!=len(mf.grids.weights):return
    assert all(a.dtype==cp.float64 for a,i,w,c in blocks)
    vars(mf)['_response_aos']=(key,blocks.copy())

def consume(mf,sm):
    rec=vars(mf).pop('_response_aos',None)
    if rec is not None:
        key,blocks=rec
        if key[1:6]==(id(sm),id(mf.grids.coords),id(mf.grids.weights),sm.nao,1):
            return blocks
    return []

def kernel(mf):
    ni=mf._numint
    rec=vars(mf).pop('_response_density',None)
    if rec is not None:
        rho,coeff,occ,coords,weights=rec
        if (coeff is mf.mo_coeff and occ is mf.mo_occ and coords is mf.grids.coords
                and weights is mf.grids.weights and rho.shape==(4,len(weights))
                and rho.dtype==cp.float64):
            v,f=ni.eval_xc_eff(mf.xc,rho,deriv=2,xctype='GGA',spin=0)[1:3]
            print('reused SCF density',len(weights))
            return rho,v,f
    return ni.cache_xc_kernel(mf.mol,mf.grids,mf.xc,mf.mo_coeff,mf.mo_occ,0)

def iterate(blocks):
    blocks.reverse()
    while blocks:yield blocks.pop()

def occupied_pass(stock,save,source,mol,grids,xc,dm,*args,**kw):
    """Save the four occupied values before the single-worker SCF reuses its buffer."""
    from gpu4pyscf.dft import numint
    from pyscf.lib import temporary_env
    import math
    save.clear()
    nocc=mol.nelectron//2
    need=len(grids.weights)*nocc*32
    if (need>1<<30 or not hasattr(dm,'mo_coeff') or
        cp.cuda.runtime.memGetInfo()[0]+cp.get_default_memory_pool().free_bytes()<need+(3<<30)):
        return stock(mol,grids,xc,dm,*args,**kw)
    source[:]=[dm.mo_coeff,dm.mo_occ]
    contract=numint._contract_rho
    component=0
    def record(x,y,*a,**k):
        nonlocal component
        if len(x)!=nocc or y.shape!=x.shape or y.dtype!=cp.float64:
            raise ValueError('expected closed-shell GGA occupied orbitals')
        if component==0:
            assert x.data.ptr==y.data.ptr
            save.append(cp.empty((4,x.shape[1],nocc),dtype=cp.float64))
        cp.multiply(y.T,1/math.sqrt(2),out=save[-1][component])
        component=(component+1)%4
        return contract(x,y,*a,**k)
    with temporary_env(numint,_contract_rho=record):
        result=stock(mol,grids,xc,dm,*args,**kw)
    assert component==0
    return result

def take_occupied(mf,cached,C):
    rec=vars(mf).pop('_response_occupied',None)
    if rec is None or not cached:return []
    values,coeff,occ,coords,weights=rec
    if not (coeff is mf.mo_coeff and occ is mf.mo_occ and coords is mf.grids.coords
            and weights is mf.grids.weights and len(values)==len(cached)
            and bool(cp.all(occ[occ>0]==2))):return []
    for i,(_,_,w,_) in enumerate(cached):
        if values[i].shape!=(4,len(w),C.shape[1]):return []
    print('reused occupied SCF blocks',len(cached),flush=True)
    values.reverse()
    return values

def final_density(original,bits,check):
    """Group the four GGA orbital channels without changing density reduction."""
    from gpu4pyscf.dft import numint
    from speed.anchor import orbitals
    assert bits in (60,68)
    def evaluate(ao,cpos,xctype,with_lapl=False,buf=None,rho=None):
        if (xctype!='GGA' or ao.shape[0]!=4 or ao.shape[2]!=4096 or
            ao.dtype!=cp.float64 or cpos.dtype!=cp.float64):
            return original(ao,cpos,xctype,with_lapl,buf=buf,rho=rho)
        mo=orbitals(ao.view(cp.ndarray),cpos,bits)
        if check:
            ref=ao.view(cp.ndarray).transpose(0,2,1)@cpos
            err=float(cp.max(cp.abs(mo-ref)))
            print('final orbital error',err,flush=True)
            assert err<1e-11
        if rho is None:rho=cp.empty((4,ao.shape[2]),cp.float64)
        values=cp.ascontiguousarray(mo.transpose(0,2,1))
        for i in range(4):
            numint._contract_rho(values[0],values[i],rho=rho[i])
        rho[1:]*=2
        return rho
    return evaluate
