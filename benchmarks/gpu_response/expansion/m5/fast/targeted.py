"""Batch Krylov for a known set of independent perturbations."""
import os
import cupy as cp
from cpks_gpu import now

def solve_batch(T,matvec,steps=5):
    q=cp.linalg.qr(T.T,mode='reduced')[0].T.copy()
    Q=[];H=[]
    for step in range(steps):
        h=matvec(q)
        Q.append(q);H.append(h)
        A=cp.concatenate(Q);B=cp.concatenate(H)
        r=A@B.T
        c=cp.linalg.solve(.5*(r+r.T),A@T.T).T
        u=-c@A
        yield u, T-c@B
        if step+1<steps:
            h=h.copy()
            for _ in range(2):h-=(h@A.T)@A
            q=cp.linalg.qr(h.T,mode='reduced')[0].T.copy()

from mixed import Refined
from cpks_gpu import tagged

class BlockRefined(Refined):
    """Always check the true residual. Fall back to Refined if needed."""
    def projected(self,v):
        self.F=self.fp64.apply(tagged(self.C,self.V@v,False))
        return self.V.T@self.F@self.C

    def solve(self,b):
        g=cp.sqrt(self.gap).ravel()
        def mv(q):
            return q+self.fast((q/g).reshape(b.shape)).reshape(len(b),-1)/g
        T=b.reshape(len(b),-1)/g
        if len(b)*16>len(g) or int(cp.linalg.matrix_rank(T))<len(b):
            return super().solve(b)
        v=cp.zeros_like(b)
        residual=b
        self.checks=[]
        for outer in range(3):
            scale=.01/max(float(cp.max(cp.abs(residual))),1e-16)
            rhs=residual.reshape(len(b),-1)*scale/g
            if getattr(self,'recycle',False):
                from speed.recycle import augment
                if not hasattr(self,'basis'):self.basis=[]
                it=augment(rhs,mv,self.basis,9,self.recycle)
                tol=float(os.getenv('QM_TRIAL_TOL','2e-6')) if outer==0 else 5e-8
                minimum=1
            else:
                it=solve_batch(rhs,mv,9)
                tol=5e-8
                minimum=2
            for i,(u,r) in enumerate(it):
                if i>=minimum and float(cp.max(cp.abs(r*g)))/scale<tol:break
            v+=(u/g).reshape(b.shape)/scale
            if outer==0 and getattr(self,'adaptive',False) and self.fast.double is not None:
                residual=b+self.gap*v+self.preliminary(v)
                if float(cp.max(cp.abs(residual)))>5e-8:
                    self.calls+=1
                    continue
            residual=b+self.gap*v+self.projected(v)
            err=float(cp.max(cp.abs(residual)))
            print('block',i+1,err)
            self.checks.append(err)
            if err<1e-7:return v,err
        if hasattr(self.fast,'inner') and self.fast.inner is not self.fast.grid:
            # Retry with every grid point. Recycled images from the compact
            # operator no longer describe the matvec of this solver.
            self.fast.inner=self.fast.grid
            self.basis=[]
        print('fallback to refined solver')
        return super().solve(b)
