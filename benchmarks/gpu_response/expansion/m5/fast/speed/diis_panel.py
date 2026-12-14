"""Closed-shell Pulay extrapolation with a single small host transfer per cycle."""
import numpy as np
from cpks_gpu import cp

def extrapolate(obj,f,r):
    # Same triangular inner product for each real antisymmetric residual.
    if not hasattr(obj,'panel'):
        obj.panel=(cp.empty((obj.space,r.size),dtype=r.dtype),
                   cp.empty((obj.space,f.size),dtype=f.dtype),
                   np.zeros((obj.space+1,obj.space+1)))
        obj.pos=0
    errors,values,h=obj.panel
    i=obj.pos%obj.space
    obj.pos+=1
    n=min(obj.pos,obj.space)
    errors[i]=r.ravel()
    values[i]=f.ravel()
    row=(errors[:n]@errors[i]).get()
    h[1:n+1,i+1]=h[i+1,1:n+1]=row
    h[0,1:]=h[1:,0]=1
    rhs=np.zeros(n+1)
    rhs[0]=1
    mat=h[:n+1,:n+1]
    w,v=np.linalg.eigh(mat)
    if np.min(abs(w))<1e-14:
        ok=abs(w)>1e-14
        c=(v[:,ok]/w[ok])@v[0,ok]
    else:c=np.linalg.solve(mat,rhs)
    return (cp.asarray(c[1:])@values[:n]).reshape(f.shape)
