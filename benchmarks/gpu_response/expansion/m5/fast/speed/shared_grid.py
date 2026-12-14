"""Shared density products for the cubic and diagonal quartic GGA terms."""
from cpks_gpu import cp

def shared(o,p,A):
    # The derivative of o A o^T is 2 (grad o) A o^T for symmetric A.
    m,_,g,h=p.shape
    t=o[0]@A
    norm=cp.sum(t[:,None]*o[None],axis=-1)
    norm[:,1:]*=2
    # D[k,g,i,j] = (partial_k p_i) dot p_j. Both product-rule terms
    # contribute when k>0. Store the complete symmetric pair only once.
    x=p.transpose(2,0,1,3).reshape(g,m*4,h)
    d=(x@p[:,0].transpose(1,2,0)).reshape(g,m,4,m).transpose(2,0,1,3)
    pair=d+d.swapaxes(2,3)
    pair[0]*=.5
    diagonal=pair.diagonal(axis1=2,axis2=3).transpose(2,0,1)
    return 2*(diagonal-norm),pair

def traces(o,w,pair):
    m,_,g=w.shape
    # Combine gradient channels into one rectangular product and symmetrize.
    w0=w[:,0,:,None]
    wo=.5*w0*o[0]+cp.sum(w[:,1:,:,None]*o[None,1:],axis=1)
    oo=o[0].T@wo
    k=w.reshape(m,-1)@pair.reshape(4*g,m*m)
    return oo+oo.swapaxes(1,2),k.reshape(m,m,m).transpose(1,0,2)

def packed_traces(o,w,pair,z):
    """Reuse the density channel of the linear adjoint for the OO integral."""
    m,_,g=w.shape
    h=o.shape[-1]
    # z[0] = w0 o0 + sum_d wd od. Subtract half the scalar term
    # because the final symmetrization supplies the other half.
    wo=z[:g].reshape(g,m,h)-.5*w[:,0].T[:,:,None]*o[0,:,None,:]
    oo=(o[0].T@wo.reshape(g,m*h)).reshape(h,m,h).transpose(1,0,2)
    k=w.reshape(m,-1)@pair.reshape(4*g,m*m)
    return oo+oo.swapaxes(1,2),k.reshape(m,m,m).transpose(1,0,2)
