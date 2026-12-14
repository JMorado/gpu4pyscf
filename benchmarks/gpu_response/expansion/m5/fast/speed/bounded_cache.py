"""Keep the provisional DF tiles in their sparse representation between solves."""
import numpy as np
import os
from cpks_gpu import cp
from speed.direct_df import src

expand=cp.RawKernel(src.replace('const double *a','const float *a').replace('TYPE','float'),'expand')

def available():
    return cp.cuda.runtime.memGetInfo()[0]+cp.get_default_memory_pool().free_bytes()

class Packed:
    """Private cache for one operator and geometry. Never used for FP64 residuals."""
    def __init__(self,obj):
        n=obj.nao
        self.n=n
        self.tiles=[]
        idx=cp.asarray(obj._cderi_idx[0],dtype=cp.int32)
        mapping=cp.full(n*n,-1,dtype=cp.int32)
        mapping[idx]=cp.arange(len(idx),dtype=cp.int32)
        mapping=mapping.reshape(n,n)
        self.gather=os.getenv('QM_BOUNDED_CACHE')=='gather'
        if self.gather:
            # When both orientations exist, preserve the two values actually
            # produced by the native symmetric expansion, even if unequal.
            self.mapping=cp.where(mapping>=0,mapping,mapping.T)
            self.ij=divmod(idx,n)
        else:
            self.mapping=cp.maximum(mapping,mapping.T)

    def restore(self,tile):
        n=self.n
        l=tile.shape[1]
        out=cp.empty((n,l,n),dtype=cp.float32)
        expand(((l+31)//32,(n+31)//32,n),(32,8),
               (tile,self.mapping,out,*map(np.int32,(n,l,0,l))))
        return out.reshape(-1,n)

def blocks(stream):
    obj=stream.source.obj
    n=len(stream.C)
    cache=stream.cache
    if cache is not None:
        for tile in cache.tiles:
            yield cache.restore(tile)
        return
    # Make the decision after the full virtual grid and both DF ranges exist.
    # Keep headroom for the FP64 acceptance and nonlinear response workspaces.
    if stream.try_cache:
        stream.try_cache=False
        a=obj._cderi[0]
        if a.size*4+n*n*4+(9<<30)<available():
            cache=Packed(obj)
    for eri,raw in obj.loop(blksize=64,unpack=True):
        b=cp.ascontiguousarray(eri.transpose(1,0,2),dtype=cp.float32).reshape(-1,n)
        if cache is not None:
            if cache.gather:
                i,j=cache.ij
                tile=cp.ascontiguousarray(b.reshape(n,len(eri),n).transpose(0,2,1)[i,j])
            else:
                tile=cp.ascontiguousarray(raw.T,dtype=cp.float32)
            # Compare every FP32 value including diagonals and screened entries.
            if bool(cp.array_equal(b,cache.restore(tile))):
                cache.tiles.append(tile)
            else:
                print('DF cache mismatch, using original stream',float(abs(b-cache.restore(tile)).max()),flush=True)
                cache=None
        yield b
    stream.cache=cache
    if cache is not None:
        print('packed bounded DF',stream.j,len(cache.tiles),sum(t.nbytes for t in cache.tiles),flush=True)
