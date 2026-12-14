"""Batch the two-centre shell list and packed AO-pair indices for molecular DF."""
from contextlib import contextmanager
import numpy as np
from cpks_gpu import cp
from pyscf.lib import temporary_env
from gpu4pyscf.pbc.df import int2c2e as two

class Molecular(two.Int2c2eOpt):
    def __init__(self,cell,bvk_kmesh=None):
        if not isinstance(cell,two.Mole) or (bvk_kmesh is not None and np.prod(bvk_kmesh)!=1):
            return super().__init__(cell,bvk_kmesh)
        cell=self.cell=self.bvkcell=two.SortedGTO.from_cell(cell)
        assert cell.uniq_l_ctr[:,0].max()<=two.L_AUX_MAX
        self.bvk_kmesh=np.ones(3,dtype=int)
        self.bvkmesh_Ls=np.zeros((1,3))
        self._rys_envs=two.PBCIntEnvVars.new(cell.natm,cell.nbas,1,1,
            cell._atm,cell._bas,two._scale_sp_ctr_coeff(cell),cell.ao_loc,cp.zeros((1,3)))
        bounds=np.r_[0,cell.l_ctr_counts.cumsum()]
        shells=[np.arange(a,b,dtype=np.uint32) for a,b in zip(bounds[:-1],bounds[1:])]
        groups={}
        for i,x in enumerate(shells):
            for j,y in enumerate(shells[:i+1]):
                ids=x[:,None]*cell.nbas+y
                groups[i,j]=ids[np.tril_indices(len(x))] if i==j else ids.ravel()
        data=cp.asarray(np.concatenate(list(groups.values())),dtype=cp.uint32)
        ends=np.cumsum([len(x) for x in groups.values()])
        self.bas_ij_cache={k:data[a:b] for k,a,b in zip(groups,np.r_[0,ends[:-1]],ends,strict=True)}

@contextmanager
def two_center():
    with temporary_env(two,Int2c2eOpt=Molecular):
        yield

def addresses(opt):
    mol=opt.mol
    cart=mol.mol.cart
    loc=mol.ao_loc_nr(cart=cart)
    n=int(loc[-1])
    order=np.empty(n,dtype=np.int64)
    order[mol.get_ao_idx(cart)]=np.arange(n)
    # Within each shell pair, the first AO is the fast index.
    pairs=cp.concatenate([x for _,x in mol.iter_pair_by_l(opt.bas_ij_cache)]).get()
    i,j=divmod(pairs,mol.nbas)
    width=np.diff(loc)
    size=width[i]*width[j]
    offsets=np.cumsum(size,dtype=np.int64)-size
    pos=np.repeat(np.arange(len(i)),size)
    col,row=divmod(np.arange(len(pos))-offsets[pos],width[i[pos]])
    addr=order[loc[i[pos]]+row]*n+order[loc[j[pos]]+col]
    diag=np.flatnonzero(i[pos]==j[pos])
    return cp.asarray(addr),cp.asarray(diag)
