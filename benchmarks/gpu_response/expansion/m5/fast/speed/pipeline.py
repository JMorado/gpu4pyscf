"""Overlap Libxc CPU work with GPU response and reuse FP64 molecular orbitals."""
from concurrent.futures import ThreadPoolExecutor
from cpks_gpu import cp
from speed.exact_jk import Reuse
from lxc import deriv

class Pipeline(Reuse):
    def __init__(self,mf,warp=False):
        super().__init__(mf,packed="warp" if warp else True,projected=True)
        self.engine=self
        rho=self.fast.xc_kernel[0].get()
        assert rho.shape==(4,len(mf.grids.weights))
        pool=ThreadPoolExecutor(max_workers=1)
        self.future=pool.submit(deriv,rho)
        pool.shutdown(wait=False)

    def derivatives(self):
        return cp.asarray(self.future.result())

    def blocks(self,original):
        if self.fast.double is None:
            yield from original
            return
        offset=0
        for occ,vir,fw in self.fast.double[0].blocks:
            stop=offset+occ.shape[1]
            yield occ,vir.reshape(4,occ.shape[1],-1),self.mf.grids.weights[offset:stop]
            offset=stop
        assert offset==len(self.mf.grids.weights)
