"""Reuse one-centre MINAO projections within a worker on a fixed device."""
from contextlib import contextmanager
from cpks_gpu import cp
from gpu4pyscf.scf import hf
import os

cache={}
@contextmanager
def reuse(mf):
    mol=mf.mol
    if mol.cart or mol._ecp or mol._pseudo or mol.spin or mol.basis!='def2-tzvpp':
        yield
        return
    original=mf.init_guess_by_minao
    def guess(mol=None,high_spin=False):
        if mol is None:mol=mf.mol
        if mol is not mf.mol or high_spin:return original(mol,high_spin)
        # Every shell is centred on the same atom in this atomic projection.
        keys={s:(cp.cuda.runtime.getDevice(),s,repr(mol._basis[s])) for s in set(mol.atom_symbol(i) for i in range(mol.natm))}
        missing=set(keys.values()).difference(cache)
        if missing:
            cfg=hf._atomic_minao_configs(mol)
            for s,key in keys.items():
                if key in missing:cache[key]=cfg[s]
        dm=hf._build_sad_dm(mol,{s:cache[k] for s,k in keys.items()})
        print('atomic projections',len(keys)-len(missing),len(keys),flush=True)
        if os.getenv("QM_ATOMIC")=="check":
            ref=original(mol,high_spin)
            for a,b in ((dm,ref),(dm.mo_coeff,ref.mo_coeff),(dm.mo_occ,ref.mo_occ)):
                assert bool(cp.allclose(a,b,rtol=1e-12,atol=1e-12))
        return dm
    mf.init_guess_by_minao=guess
    try:yield
    finally:del mf.init_guess_by_minao
