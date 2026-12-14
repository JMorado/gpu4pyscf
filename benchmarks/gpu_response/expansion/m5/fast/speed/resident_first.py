"""Full first-order Fock matrix from the response solver's resident FP64 factors."""
from speed.fp64_engine import response_product as product
from cpks_gpu import cp,tagged

def first(exact,U,keep,include_xc):
    exact.calls+=1
    m,n,h=U.shape
    f=exact.xc(tagged(exact.C,U,True)) if include_xc else cp.zeros((m,n,n))
    x=U.transpose(1,0,2).reshape(n,m*h)
    exact.bc.clear()
    exact.bu.clear()
    for obj in exact.resident:
        for i,(b,bc,aux) in enumerate(obj.blocks):
            p=bc.shape[1]//h
            assert b.shape==(n*p,n) and b.dtype==bc.dtype==cp.float64
            if obj.j:
                q=U.reshape(m,n*h)@aux.T
                f+=4*(q@b.reshape(n,p,n)).transpose(1,0,2)
            bu=product(b,x).reshape(n,p,m,h).transpose(2,0,1,3).copy().reshape(m,n,-1)
            k=product(bu.reshape(m*n,-1),bc.T).reshape(m,n,n)
            f-=obj.hyb*(k+k.transpose(0,2,1))
            if keep:
                exact.bc[obj.j,i]=bc
                exact.bu[obj.j,i]=bu
    return f
