"""Expand auxiliary columns directly into (AO, auxiliary, AO) tiles."""
import numpy as np
from cpks_gpu import cp

src=r'''
extern "C" __global__ void expand(const double *a,const int *map,
        TYPE *out,int n,int stride,int start,int count){
    __shared__ TYPE tile[32][33];
    int x=threadIdx.x,y=threadIdx.y,i=blockIdx.z;
    int l=blockIdx.x*32,j=blockIdx.y*32;
    #pragma unroll
    for(int k=y;k<32;k+=8){
        int pair=j+k<n ? map[i*n+j+k] : -1;
        tile[k][x]=(pair<0 || l+x>=count) ? 0 : a[(long long)pair*stride+start+l+x];
    }
    __syncthreads();
    #pragma unroll
    for(int k=y;k<32;k+=8)
        if(j+x<n && l+k<count)
            out[((long long)i*count+l+k)*n+j+x]=tile[x][k];
}
'''
kernels={d:cp.RawKernel(src.replace("TYPE",typ),"expand") for d,typ in
         [(cp.float64,'double'),(cp.float32,'float')]}

def loop(obj,blksize,dtype,check=False):
    a=obj._cderi[0].T
    n=obj.nao
    assert a.dtype==cp.float64 and a.strides[1]==8
    idx=cp.asarray(obj._cderi_idx[0],dtype=cp.int32)
    assert len(idx)==len(a)
    # Some diagonal shell pairs contain both orientations. Use the same
    # representative for both partners, including duplicate addresses.
    mapping=cp.full(n*n,-1,dtype=cp.int32)
    mapping[idx]=cp.arange(len(idx),dtype=cp.int32)
    mapping=mapping.reshape(n,n)
    mapping=cp.maximum(mapping,mapping.T)
    if blksize is None:blksize=obj.get_blksize()
    for start in range(0,a.shape[1],blksize):
        count=min(blksize,a.shape[1]-start)
        out=cp.empty((n,count,n),dtype=dtype)
        kernels[dtype](((count+31)//32,(n+31)//32,n),(32,8),
                       (a,mapping,out,*map(np.int32,(n,a.strides[0]//8,start,count))))
        if check:
            from gpu4pyscf.lib.cupy_helper import fill_symmetric
            ref=fill_symmetric(a,idx,n,start,start+count).transpose(0,2,1).astype(dtype,copy=False)
            err=float(cp.max(cp.abs(out-ref)))
            print('direct DF error',dtype,count,err,flush=True)
            assert bool(cp.allclose(out,ref,rtol=2*np.finfo(dtype).eps,atol=1e-10))
            del ref
        yield out.transpose(1,0,2),a[:,start:start+count].T
