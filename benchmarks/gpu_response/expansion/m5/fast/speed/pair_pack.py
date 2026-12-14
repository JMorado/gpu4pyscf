"""Gather lower-triangle AO pairs with the AO column varying fastest."""
from cpks_gpu import cp
from cupy_backends.cuda.libs import cublas as cb
import numpy as np

gather=cp.ElementwiseKernel(
    'raw float32 b, raw int32 rows, raw int32 cols, int32 n, int32 p, int32 width',
    'float32 result',
    'int k=i%width; result=b[(rows[k]*p+i/width)*n+cols[k]];',
    'packed_exchange')
one=np.array(1,dtype='f')
zero=np.array(0,dtype='f')

def accumulate(B,coeff,rows,cols,combined):
    p,d=coeff.shape
    width=len(rows)
    x=gather(B,rows,cols,B.shape[1],p,width,size=p*width).reshape(p,width)
    assert coeff.flags.c_contiguous and coeff.dtype==cp.float32
    beta=one
    if combined is None:
        combined=cp.empty((width,d),dtype='f')
        beta=zero
    cb.sgemm(cp.cuda.device.get_cublas_handle(),0,1,d,width,p,one.ctypes.data,
             coeff.data.ptr,d,x.data.ptr,width,beta.ctypes.data,combined.data.ptr,d)
    return combined
