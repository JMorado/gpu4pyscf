"""Evaluate geometry-only operators while the GPU iterates the density."""
from concurrent.futures import ThreadPoolExecutor

def operators(mol,probes):
    return (-mol.intor('int1e_grids',grids=probes),
            mol.intor('int1e_r',comp=3),mol.intor('int1e_rr',comp=9),
            mol.intor('int1e_ovlp'))

def prefetch(mol,probes):
    # Work on a private copy, since int1e_grids adjusts the libcint environment.
    with_copy=mol.copy(deep=True)
    executor=ThreadPoolExecutor(max_workers=1)
    pending=executor.submit(operators,with_copy,probes.copy())
    executor.shutdown(wait=False)
    return pending

def with_surface(mol,probes,points,mode):
    terms=operators(mol,probes)
    # Same electrostatic potential integrals for all four density responses.
    return (*terms,mol.intor('int1e_grids',grids=points,hermi=int(mode in ('symmetric','packed','overlap'))))

def prefetch_surface(mol,probes,points,mode):
    executor=ThreadPoolExecutor(max_workers=1)
    pending=executor.submit(with_surface,mol.copy(deep=True),probes.copy(),points.copy(),mode)
    executor.shutdown(wait=False)
    return pending

def core_pair(mol):
    return (mol.intor_symmetric('int1e_kin')+mol.intor_symmetric('int1e_nuc'),
            mol.intor_symmetric('int1e_ovlp'))

def gpu_core(mol):
    # GPU4PySCF uses the default stream in some low-level routines. Keep
    # those operations on the default stream, with a private molecule.
    from gpu4pyscf.scf.hf import get_hcore
    from gpu4pyscf.pbc.gto.int1e import int1e_ovlp
    from cpks_gpu import cp
    with cp.cuda.Stream.null:
        result=get_hcore(mol),int1e_ovlp(mol)
        cp.cuda.Stream.null.synchronize()
        return result

def prefetch_core(mol,method):
    if mol._ecp or mol._pseudo or mol.nucmod:return None
    pool=ThreadPoolExecutor(max_workers=1)
    pending=pool.submit(gpu_core if method.startswith("native") else core_pair,mol.copy(deep=True))
    pool.shutdown(wait=False)
    return pending

from contextlib import contextmanager
@contextmanager
def use_core(mf,pending,check):
    from cpks_gpu import cp
    from pyscf.lib import temporary_env
    def bind(fn,index):
        def get(mol=None):
            if mol is not None and mol is not mf.mol:return fn(mol)
            a=cp.asarray(pending.result()[index],order='C')
            if check:
                err=float(cp.max(cp.abs(a-fn(mol))))
                print('core error',index,err,flush=True)
                assert err<1e-9
            return a
        return get
    with temporary_env(mf,get_hcore=bind(mf.get_hcore,0),get_ovlp=bind(mf.get_ovlp,1)):
        yield

@contextmanager
def grouped_nuclear(mf,check=False):
    """Restrict grouped pair screening to the nuclear attraction integral."""
    import gpu4pyscf
    from gpu4pyscf.df import j_engine_3c2e
    from pyscf.lib import temporary_env
    from speed.df_screen import grouped
    from cpks_gpu import cp
    if gpu4pyscf.__version__!='1.9.3':raise RuntimeError('Unsupported estimator ABI')
    original=mf.get_hcore
    def build(mol=None):
        with temporary_env(j_engine_3c2e,_cache_q_cond_and_non0pairs=grouped):
            h=original(mol)
        if check:
            diff=float(cp.max(cp.abs(h-original(mol))))
            print('nuclear matrix error',diff,flush=True)
            if not diff<1e-10:raise RuntimeError('Nuclear matrix mismatch')
        return h
    with temporary_env(mf,get_hcore=build):
        yield
