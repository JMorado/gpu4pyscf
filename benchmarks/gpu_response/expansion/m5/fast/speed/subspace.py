"""Occupied invariant subspace iterations in a recent canonical MO frame."""
from contextlib import contextmanager
from cpks_gpu import cp,now

def solve(h,e,c,n,tol):
    # Columns of Co + Cv T span the desired space iff Rv = T Ro, where
    # R = C.T F (Co + Cv T). Use the previous diagonal for preconditioning.
    gap=e[n:,None]-e[None,:n]
    co,cv=c[:,:n],c[:,n:]
    if not float(gap[0,-1])>.02:return None
    t=None
    b=co
    for step in range(6):
        r=c.T@(h@b)
        residual=r[n:] if t is None else r[n:]-t@r[:n]
        if step and float(cp.linalg.norm(residual))<tol:
            # Direct rotation. Bound ||T|| to keep the series for (I+T.T T)^(-1/2)
            # accurate through double precision. Use one extra term for the complement.
            if not float(cp.linalg.norm(t))<.03:return None
            g=t.T@t
            eye=cp.eye(n)
            q=-.5*eye+g@(.375*eye+g@(-.3125*eye+g@(.2734375*eye-.24609375*g)))
            a=eye+g@q
            occ=b@a
            vir=cv+((cv@t)@q-co@a)@t.T
            # The old spectrum only determines occupations in these provisional
            # iterations. The final eigensolve always produces canonical orbitals.
            return cp.concatenate((occ,vir),axis=1),step
        t=-residual/gap if t is None else t-residual/gap
        b=co+cv@t
    return None

@contextmanager
def enable(mf,active,mode):
    assert mode in ('probe','tight','loose')
    orig=mf.eig
    own='eig' in vars(mf)
    n=mf.mol.nelectron//2
    ref=None
    state={"canonical":True}
    count=used=tried=0
    def eig(h,s,overwrite=False,x=None):
        nonlocal ref,count,used,tried
        count+=1
        state["canonical"]=True
        if x is not None and active() and count>=4 and ref is not None:
            tried+=1
            if mode=='probe':start=now()
            answer=solve(h,*ref,n,1e-8 if mode=='loose' else 1e-11)
            if mode=='probe':
                elapsed=now()-start
                start=now()
                exact=orig(h,s,overwrite,x)
                native=now()-start
                if answer is None:
                    print('subspace miss',count,elapsed,native)
                    ref=exact
                else:
                    trial,it=answer
                    d=trial[:,:n]
                    z=exact[1][:,:n]
                    err=float(abs(d@d.T-z@z.T).max())
                    ortho=float(abs(trial.T@s@trial-cp.eye(trial.shape[1])).max())
                    print('subspace hit',count,elapsed,native,it,err,ortho,flush=True)
                    assert err<1e-7 and ortho<1e-8
                    used+=1
                return exact
            if answer is not None:
                used+=1
                state["canonical"]=False
                return ref[0],answer[0]
        ref=orig(h,s,overwrite,x)
        return ref
    mf.eig=eig
    try:yield state
    finally:
        if own:mf.eig=orig
        else:del mf.eig
        print('subspace summary',count,tried,used,flush=True)
