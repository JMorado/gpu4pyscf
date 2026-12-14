"""Permute a fixed quadrature into compact, equal-capacity spatial blocks."""
import numpy as np
from cpks_gpu import cp

def order(coords,block):
    indices=np.arange(len(coords),dtype=np.int32)
    def split(part):
        if len(part)<=block:return
        # Bisect on the broadest axis with the cut at a block boundary.
        x=coords[part]
        axis=np.ptp(x,axis=0).argmax()
        cut=((len(part)+block-1)//block//2)*block
        part[:]=part[np.argpartition(x[:,axis],cut)]
        split(part[:cut])
        split(part[cut:])
    split(indices)
    return indices

def reorder(grid,idx):
    for name in ('coords','weights','atm_idx','quadrature_weights'):
        setattr(grid,name,getattr(grid,name)[idx])
    grid._non0ao_idx=None

def prepare(mf,audit=False):
    from gpu4pyscf.dft.numint import MIN_BLK_SIZE
    grid=mf.grids
    assert mf.small_rho_cutoff==0 and grid.coords is None
    if MIN_BLK_SIZE!=4096:
        with block_size(4096):grid.build(sort_grids=False)
    else:grid.build(sort_grids=False)
    import os
    policy=os.getenv('QM_SPATIAL','gpu')
    if policy=='gpu':
        idx=gpu_order(grid.coords,MIN_BLK_SIZE)
    else:
        from speed.spatial_order import partition
        idx=partition(grid.coords,cp.asarray(mf.mol.atom_coords()),MIN_BLK_SIZE,policy)
        print('spatial ordering',policy,flush=True)
    if audit:
        cp.testing.assert_array_equal(cp.sort(idx),cp.arange(len(idx)))
        originals=[getattr(grid,k) for k in ('coords','weights','atm_idx','quadrature_weights')]
    reorder(grid,idx)
    if audit:
        inverse=cp.argsort(idx)
        for k,ref in zip(('coords','weights','atm_idx','quadrature_weights'),originals):
            cp.testing.assert_array_equal(getattr(grid,k)[inverse],ref)

def gpu_order(coords,block):
    """Sort sibling ranges together while retaining exact block boundaries."""
    n=len(coords)
    idx=cp.arange(n,dtype=cp.int32)
    blocks=(n+block-1)//block
    depth=(blocks-1).bit_length()
    # Use segmented reductions on regularly spaced block groups.
    for k in range(depth):
        edges=(np.arange(2**k+1)*blocks//(2**k))*block
        edges[-1]=n
        x=cp.ascontiguousarray(coords[idx],dtype=cp.float64)
        starts=cp.asarray(edges[:-1])
        width=cp.empty((len(starts),3))
        _extent((width.size,),(256,),(x,cp.asarray(edges,dtype=cp.int32),width))
        axis=cp.argmax(width,axis=1)
        group=cp.searchsorted(starts[1:],cp.arange(n),side='right')
        key=group+0.5+cp.arctan(x[cp.arange(n),axis[group]])/np.pi
        idx=idx[cp.argsort(key)]
    return idx

_extent=cp.RawKernel(r"""
extern "C" __global__ void extent(const double *x, const int *edges, double *out){
    int g=blockIdx.x/3, d=blockIdx.x%3, j=threadIdx.x;
    __shared__ double lo[256],hi[256];
    double l=1.e300,h=-1.e300;
    for(int i=edges[g]+j;i<edges[g+1];i+=256){
        double v=x[3*i+d];
        l=fmin(l,v); h=fmax(h,v);
    }
    lo[j]=l; hi[j]=h;
    for(int k=128;k>0;k>>=1){
        __syncthreads();
        if(j<k){
            lo[j]=fmin(lo[j],lo[j+k]);
            hi[j]=fmax(hi[j],hi[j+k]);
        }
    }
    if(!j)out[blockIdx.x]=hi[0]-lo[0];
}
""","extent")

from contextlib import contextmanager

@contextmanager
def block_size(size):
    """Scope the GPU4PySCF setting to a single one-GPU worker."""
    from gpu4pyscf.dft import numint
    if size not in (2048,3072,4096,6144,8192) or numint.num_devices!=1:
        raise ValueError((size,numint.num_devices))
    saved=numint.MIN_BLK_SIZE
    try:
        numint.MIN_BLK_SIZE=size
        yield
    finally:
        numint.MIN_BLK_SIZE=saved
