"""Evaluate only G2 C and Tr[(UU^T-CAC^T)G2] from first-order DF factors."""
import os
from cpks_gpu import cp
from speed.fp64_engine import occupied_product

def action(exact,U,A):
    C=exact.C
    m,n,o=U.shape
    pack=os.getenv("QM_SECOND_PACK")
    if pack:
        if pack not in ("forward","both","audit"):raise ValueError(pack)
        # All probes use the same BC. Make one wide matrix of RHS columns.
        X=cp.concatenate((C,U.transpose(1,0,2).reshape(n,m*o)),axis=1)
    CA=C@A
    H=cp.zeros_like(U)
    e=cp.zeros(m)
    for key,BC in exact.bc.items():
        j,index=key
        scale=exact.hyb if j else exact.alpha-exact.hyb
        BU=exact.bu.pop(key)
        l=BC.shape[1]//o
        if pack:
            tr=occupied_product(BC.T,X).reshape(l,o,m+1,o)
            T=tr[:,:,0,:]
            R=tr[:,:,1:,:].transpose(2,0,1,3)
            if pack=="audit":
                cp.testing.assert_allclose(T,(BC.T@C).reshape(l,o,o),rtol=1e-11,atol=1e-13)
                cp.testing.assert_allclose(R,(BC.T@U).reshape(m,l,o,o),rtol=1e-11,atol=1e-13)
        else:
            T=(BC.T@C).reshape(l,o,o)
            R=(BC.T@U).reshape(m,l,o,o)
        S=(BU.swapaxes(1,2)@U).reshape(m,l,o,o)
        # B_P is symmetric, hence (B_P U)^T C = R_P^T.
        AT=A[:,None]@T
        if pack in ("both","audit"):
            rhs=AT.transpose(1,2,0,3).reshape(l*o,m*o)
            cat=occupied_product(BC,rhs).reshape(n,m,o).transpose(1,0,2)
            if pack=="audit":
                cp.testing.assert_allclose(cat,BC@AT.reshape(m,l*o,o),rtol=1e-11,atol=1e-13)
        else:cat=BC@AT.reshape(m,l*o,o)
        K_C=BU@R.swapaxes(2,3).reshape(m,l*o,o)-cat
        K_U_trace=(S*S-R*(A[:,None]@R)).sum((1,2,3))
        e-=scale*(K_U_trace-(CA*K_C).sum((1,2)))
        H-=scale*K_C
        if j:
            q=cp.trace(S-AT,axis1=2,axis2=3)
            e+=2*(q*q).sum(1)
            H+=2*(q@BC.reshape(n,l,o)).transpose(1,0,2)
    exact.bc.clear()
    return H,e
