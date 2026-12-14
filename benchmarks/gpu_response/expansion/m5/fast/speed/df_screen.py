"""Skip intermediate ordering only for DF builders that sort by pair ID."""
from contextlib import contextmanager
from cpks_gpu import cp
from pyscf.lib import temporary_env

def retained(q,edges):
    # Identical bin assignment, including the left edge. Only bin zero
    # is absent from the native concatenation of all nonempty groups.
    return cp.where(cp.searchsorted(edges,q)!=0)[0]

@contextmanager
def screen(mode):
    if not mode:
        yield
        return
    if mode in ('grouped','batch'):
        import gpu4pyscf
        if gpu4pyscf.__version__!="1.9.3":
            raise RuntimeError("Grouped screening requires the tested GPU4PySCF 1.9.3 estimator ABI")
        from gpu4pyscf.df import int3c2e_bdiv
        with temporary_env(int3c2e_bdiv,_cache_q_cond_and_non0pairs=grouped):
            yield
        return
    if mode!='filter':raise ValueError(mode)
    from gpu4pyscf.pbc.scf import rsjk
    with temporary_env(rsjk,_group_by_split_points=retained):
        yield

def grouped(mol,env,precision=1e-14,tile=4,tril=True):
    """Single-device molecular DF only. Keep each contraction group separate."""
    import ctypes as ct
    import numpy as np
    import math
    from gpu4pyscf.scf import jk
    # Match the launch layout of GPU4PySCF scf.jk for the positive-range
    # Rys estimator. The compiled estimator itself is unchanged.
    w=mol.omega
    if w<0 or not tril or jk.THREADS!=256 or jk.LMAX!=4:
        return jk._cache_q_cond_and_non0pairs(mol,env,precision,tile,tril)
    l=np.arange(jk.LMAX+1)
    ij=(l[:,None]+1)*(l+1)
    roots=l[:,None]+l+1
    words=ij*(2+roots)+6+2*roots
    nf=(l+1)*(l+2)//2
    stride=jk._nearest_power2((nf[:,None]*nf+28)//29,return_leq=False)
    capacity=jk._nearest_power2((47*1024)//(4*words))
    pairs=np.minimum(jk.THREADS//stride,capacity)
    strides=cp.asarray(jk.THREADS//pairs,dtype=cp.int32)
    shared=int(max(5888,np.max(pairs*words)))*4
    ls=mol.uniq_l_ctr[:,0]
    ng=int(np.count_nonzero(ls<=jk.LMAX))
    bounds=np.r_[0,mol.l_ctr_counts.cumsum()]
    mask=cp.tril(mol.shell_overlap_mask(precision=precision**2)).get()
    tasks=[]
    chunks=[]
    spans={}
    p=0
    for i in range(ng):
        for j in range(i+1):
            u,v=np.nonzero(mask[bounds[i]:bounds[i+1],bounds[j]:bounds[j+1]])
            tasks.append(((u+bounds[i])*mol.nbas+v+bounds[j]).astype(np.uint32))
            spans[i,j]=(p,p+len(u))
            chunks.extend(range(p,p+len(u),int(pairs[ls[i],ls[j]])*8))
            p+=len(u)
    if not p:return jk._cache_q_cond_and_non0pairs(mol,env,precision,tile,tril)
    ids=cp.asarray(np.concatenate(tasks))
    offsets=cp.asarray(chunks+[p],dtype=cp.int32)
    q=cp.empty(p,dtype=cp.float32)
    kernel=jk.libvhf_rys.int2e_qcond_estimator
    kernel.restype=ct.c_int
    ptr=lambda x:ct.c_void_p(x.data.ptr)
    rc=kernel(ptr(q),ct.byref(env),ct.c_int(shared),ct.c_int(len(chunks)),
              ptr(ids),ptr(offsets),ptr(strides),ct.c_double(w),
              ct.c_double(1),ct.c_double(int(w==0)))
    if rc:raise RuntimeError('DF shell-pair estimator failed')
    edges=cp.arange(math.log(precision),2.,jk.Q_COND_MARGIN)
    take=retained(q,edges)
    # A single sorted vector, split into views by contraction group.
    ends=np.searchsorted(take.get(),[b for _,b in spans.values()])
    keep=ids[take]
    scores=q[take]
    start=0
    result={}
    for key,end in zip(spans,ends,strict=True):
        result[key]=keep[start:end],scores[start:end],scores[start:end]
        start=end
    return result
