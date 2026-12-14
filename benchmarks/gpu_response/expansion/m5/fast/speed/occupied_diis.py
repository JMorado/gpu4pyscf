"""Evaluate the closed-shell DIIS commutator via its occupied factors."""
from contextlib import contextmanager
from cpks_gpu import cp,now

@contextmanager
def enable(mf,mode):
    assert mode in ('probe','factor','gap','sqrt','panel','verify')
    assert mf.mol.spin==0 and mf.diis is True and mf.diis_start_cycle>=1
    callback=mf.callback
    original=mf.DIIS
    own='DIIS' in vars(mf)
    n=mf.mol.nelectron//2
    snapshot=None
    basis=None
    calls=0
    def remember(env):
        nonlocal snapshot,basis
        callback(env)
        c=env['mo_coeff']
        snapshot=(env['dm'],c[:,env['mo_occ']>0])
        if basis is None and mode in ('gap','sqrt'):
            # Use one fixed metric for the entire DIIS history.
            e=env['mo_energy']
            denom=cp.maximum(abs(e[:,None]-e[None,:]),.1)
            basis=(c,1/(cp.sqrt(denom) if mode=='sqrt' else denom))
    class Occupied(original):
        def update(self,s,d,f,*args,**kwargs):
            if mode not in ('panel','verify'):
                return super().update(s,d,f,*args,**kwargs)
            from speed.diis_panel import extrapolate
            from gpu4pyscf.lib.cupy_helper import pack_tril,unpack_tril
            assert not self.rollback and not getattr(self,'damp',0) and not args and not kwargs
            err=self._sdf_err_vec(s,d,f).reshape(1,self.Corth.shape[1],-1)
            answer=unpack_tril(extrapolate(self,pack_tril(f[None]),pack_tril(err))).reshape(f.shape)
            if mode=='panel':return answer
            ref=super().update(s,d,f)
            print('panel error',self.pos,float(abs(answer-ref).max()),flush=True)
            return ref
        def _sdf_err_vec(self,s,d,f):
            nonlocal calls
            if snapshot is None or snapshot[0] is not d or self.Corth is None:
                return super()._sdf_err_vec(s,d,f)
            o=snapshot[1]
            assert o.shape==(len(d),n) and d.dtype==cp.float64
            x=self.Corth if basis is None else basis[0]
            if mode=='probe':t=now()
            a=x.T@(s@o)
            b=x.T@(f.T@o)
            p=a@b.T
            r=2*(p-p.T)
            calls+=1
            if mode=='probe':
                t1=now()
                ref=super()._sdf_err_vec(s,d,f)
                t2=now()
                err=float(abs(r.ravel()-ref).max())
                print('DIIS probe',err,t1-t,t2-t1,flush=True)
                assert err<1e-9
                return ref
            return (r if basis is None else r*basis[1]).ravel()
    mf.DIIS=Occupied
    mf.callback=remember
    try:yield
    finally:
        mf.callback=callback
        if own:mf.DIIS=original
        else:del mf.DIIS
        print('occupied DIIS calls',calls,flush=True)
