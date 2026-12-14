"""Sum both exchange ranges over auxiliary functions once per SCF state."""
import numpy as np
from cpks_gpu import cp

_expand=cp.RawKernel(r'''
extern "C" __global__ void expand(const float *a,float *out,int n,int o,int d) {
    int row=blockIdx.y, i=row/o, j=row%o;
    int col=blockIdx.x*blockDim.x+threadIdx.x;
    if(col>=n*o)return;
    int k=col/o,l=col%o;
    int x=max(i,k), y=max(j,l);
    int ij=x*(x+1)/2+min(i,k);
    int kl=y*(y+1)/2+min(j,l);
    out[(long long)row*n*o+col]=a[(long long)ij*d+kl];
}
''','expand')

def build(action):
    n,o=action.C.shape
    size=n*o
    free=cp.cuda.runtime.memGetInfo()[0]+cp.get_default_memory_pool().free_bytes()
    if size>28000 or free < 6*size*size+(4<<30):
        print('pair exchange skipped',size,free)
        return None
    i,j=cp.tril_indices(n)
    packed=action.df_mode=='packed'
    if packed:
        from speed.pair_pack import accumulate
        i,j=i.astype('i'),j.astype('i')
    k,l=cp.tril_indices(o)
    combined=None
    for obj in (action.global_df,action.lr_df):
        for B,BC,_ in obj.blocks:
            p=BC.shape[1]//o
            assert B.dtype==BC.dtype==cp.float32 and B.shape==(n*p,n)
            T=(BC.T@obj.C).reshape(p,o,o)
            coeff=cp.ascontiguousarray(T[:,k,l])*cp.float32(obj.hyb)
            if packed:
                combined=accumulate(B,coeff,i,j,combined)
                continue
            pairs=B.reshape(n,p,n)[i,:,j]
            if combined is None:combined=pairs@coeff
            else:combined+=pairs@coeff
            del pairs
    out=cp.empty((size,size),'f')
    _expand(((size+255)//256,size),(256,),(combined,out,np.int32(n),np.int32(o),np.int32(len(k))))
    print('pair exchange built',n,o,out.nbytes,flush=True)
    return out

def apply(action,U):
    m,n,o=U.shape
    X=U.transpose(1,0,2).reshape(n,m*o)
    flat=U.reshape(m,-1)
    out=-(flat@action.combined.T).reshape(m,n,o)
    for obj in (action.global_df,action.lr_df):
        for _,BC,aux in obj.blocks:
            right=(BC.T@X).reshape(-1,o,m,o).transpose(0,3,2,1).reshape(-1,m*o)
            k2=(BC@right).reshape(n,m,o).transpose(1,0,2)
            out-=obj.hyb*k2
            if obj.j:out+=4*(flat@aux.T@aux).reshape(m,n,o)
    return action.V.T@out
