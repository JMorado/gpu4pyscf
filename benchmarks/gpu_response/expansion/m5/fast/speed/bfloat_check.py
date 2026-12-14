"""Check logical rows, padded strides and the provisional action vs FP32."""
import os,numpy as np
from types import SimpleNamespace
from speed import bfloat_grid as bf
from speed.warp_grid import grid as ref,cp
rng=cp.random.RandomState(52958)
def sample(*shape):
    return rng.standard_normal(shape,dtype='f')*.1
for v,o in [(51,9),(357,43),(384,32),(411,48),(398,65)]:
    grid=SimpleNamespace(blocks=[(sample(4,g,o),sample(4*g,v),sample(4,4,g).astype('d')) for g in (61,128,999)])
    bf.cache(grid)
    for a,(_,x,_) in zip(grid.bfloat,grid.blocks,strict=True):
        assert bool(cp.array_equal(a[:,:v],bf.cast(x))) and not bool(cp.any(a[:,v:]))
    for m in (1,2,3,4):
        u=sample(m,v,o)
        base=ref(grid,u)
        trial=bf.apply(grid,u)
        rel=float(cp.linalg.norm(base-trial)/cp.linalg.norm(base))
        print('error',v,o,m,rel,flush=True)
        assert rel<0.02
        g=73
        occ=sample(4,g,o)
        fw=sample(4,4,g).astype('d')
        x=sample(4*g,m*o)
        z=cp.empty(x.shape,cp.uint16)
        pitch=m*o+(-m*o)%8
        xx=cp.zeros((4*g,pitch),dtype='f')
        xx[:,:m*o]=x
        zz=cp.zeros(xx.shape,cp.uint16)
        sz=(((m*g+3)//4,),(128,))
        shape=tuple(map(np.int32,(g,m,o)))
        bf.contract(*sz,(occ,x,fw,z,*shape))
        bf.aligned_contract(*sz,(occ,xx,fw,zz,*shape,np.int32(pitch)))
        assert bool(cp.array_equal(z,zz[:,:m*o])) and not bool(cp.any(zz[:,m*o:]))
print('passed',bf.policy)
