"""Opt-in allocator selection for a single-device QM process, before engine import."""
def configure(policy):
    if policy not in ('native','arena','persist','layered'):return
    import cupy as cp
    assert cp.cuda.runtime.getDeviceCount()==1
    assert cp.get_default_memory_pool().used_bytes()==0
    runtime=cp.cuda.runtime
    pool=cp.cuda.MemoryAsyncPool() if policy in ('native','persist') else cp.cuda.MemoryPool(cp.cuda.malloc_async)
    handle=runtime.deviceGetMemPool(0)
    capacity=(15 if policy in ('persist','layered') else 4)<<30
    runtime.memPoolSetAttribute(handle,runtime.cudaMemPoolAttrReleaseThreshold,capacity)
    if policy=='persist':
        # Keep unused pages for the next molecule on this exclusive GPU.
        class Retained:
            def __init__(self,inner):self.inner=inner
            def __getattr__(self,key):return getattr(self.inner,key)
            def free_all_blocks(self,stream=None):
                (stream or cp.cuda.get_current_stream()).synchronize()
                runtime.memPoolTrimTo(handle,capacity)
        pool=Retained(pool)
    if policy=='layered':
        # CuPy owns a subpool of the CUDA pool. Count idle driver pages once.
        class Layered:
            def __init__(self,inner):self.inner=inner
            def __getattr__(self,key):return getattr(self.inner,key)
            def driver_free(self):
                reserved=runtime.memPoolGetAttribute(handle,runtime.cudaMemPoolAttrReservedMemCurrent)
                used=runtime.memPoolGetAttribute(handle,runtime.cudaMemPoolAttrUsedMemCurrent)
                return max(0,reserved-used)
            def total_bytes(self):return self.inner.total_bytes()+self.driver_free()
            def free_bytes(self):return self.inner.free_bytes()+self.driver_free()
        pool=Layered(pool)
    # GPU4PySCF looks up CuPy's pool separately for memory accounting.
    cp._default_memory_pool=pool
    cp.cuda.set_allocator(pool.malloc)
    assert cp.get_default_memory_pool() is pool
    print('allocator',policy,runtime.memPoolGetAttribute(handle,runtime.cudaMemPoolAttrReleaseThreshold),flush=True)

def reserve(cp):
    """Allow the ordinary CuPy pool to split one contiguous allocation."""
    free=cp.cuda.runtime.memGetInfo()[0]
    capacity=min(12<<30,free*2//3)
    if capacity>=1<<30:
        try:
            buf=cp.empty(capacity,dtype=cp.uint8)
            del buf
        except cp.cuda.memory.OutOfMemoryError:
            print('slab unavailable')
