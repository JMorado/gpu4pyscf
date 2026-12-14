"""Apply the XC part of the first-order Fock matrix in orbital space."""
from cpks_gpu import cp
from derivatives import sym
from speed.pipeline import Pipeline
from speed.packed import grid

class Direct(Pipeline):
    def __init__(self,mf,warp=False):
        super().__init__(mf,warp=warp)
        self.direct=False

    def projected(self,v):
        if self.fast.double is not None and self.order==1 and self.calls:
            self.calls+=1
            self.F=self.exact.first(self.V@v,True,include_xc=False)
            self.direct=True
            return self.V.T@self.F@self.C + grid(self.fast.double[0],v)
        return super().projected(v)

def weighted(w,x):
    # Product rule for the value and three gradient channels.
    z=w[:,:,:,None]*x[:,:1]
    z[:,0]+=cp.sum(w[:,1:,:,None]*x[:,1:],axis=1)
    return z

def add_block(o,p,w):
    # w[a] is the local GGA potential induced by perturbation a.
    # Need the occupied block and all mixed traces Tr(P_i^T F_a P_j).
    m,_,g,h=p.shape
    occ=o.reshape(-1,h).T@weighted(w,o[None]).reshape(m,-1,h)
    a=p.transpose(2,0,1,3).reshape(g,m,4*h)
    b=p[:,0].transpose(1,2,0)
    dots=(a.reshape(g,m*4,h)@b).reshape(g,m,4,m)
    v=dots.transpose(2,0,1,3)
    pair=v.copy()
    pair[0]*=.5
    k=w.reshape(m,-1)@pair.reshape(4*g,m*m)
    k=k.reshape(m,m,m).transpose(1,0,2)
    return occ,k+k.transpose(2,1,0)

def finish(u,occ,k):
    m=len(u)
    j=u.reshape(m,-1)@(u[None]@occ[:,None]).reshape(m*m,-1).T
    return -u@occ,sym(2*(k-j.reshape(m,m,m)))
