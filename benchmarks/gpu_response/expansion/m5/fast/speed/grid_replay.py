"""Replay sampled grid products, including the next orbital transform."""
import sys,os
import numpy as np
from speed.worker_memory import configure
configure(os.environ['QM_GC'])
from cpks_gpu import cp,now
from speed import fp64_engine as fe, minimum
from speed.ao_grid import Factors
from speed.label import surface
from pyscf import gto
original=minimum.wide_adjoint
forward=Factors.apply
adjoint=Factors.adjoint
mode=sys.argv.pop(1)
count={'layout': 6, 'reduce': 5, 'digits': 7, 'packed8': 4}[mode]
counter={}
def probe(v,z,rev):
    m=v.ao.shape[1]
    n=z.shape[1]
    key=(rev,n)
    counter[key]=counter.get(key,0)+1
    if counter[key]%7!=2 or len(v.ao)!=16384:return
    x=v.ao.T if rev else v.ao
    b=z if rev else v.coeff@z
    ref=x@b
    if rev:ref=v.coeff.T@ref
    if mode=='layout':
        xt=cp.asfortranarray(x)
        bt=cp.asfortranarray(b)
        def evaluate(k):
            y=cp.empty((x.shape[0],n),cp.float64)
            if k==0:cp.matmul(x,b,out=y)
            else:
                left=xt if k in (2,4) else x
                right=bt if k in (3,4) else cp.asfortranarray(b) if k==5 else b
                fe._engine.run(left,right,y)
            return v.coeff.T@y if rev else y
    if mode=='reduce':
        def evaluate(k):
            y=cp.empty((x.shape[0],n),cp.float64)
            if k==0:cp.matmul(x,b,out=y)
            else:
                parts=2**(k-1)
                width=len(b)//parts
                if parts>1:tmp=cp.empty_like(y)
                for i in range(parts):
                    sl=slice(i*width,(i+1)*width)
                    fe._engine.run(x[:,sl],b[sl],tmp if i else y)
                    if i:y+=tmp
            return v.coeff.T@y
    if mode=='digits':
        caps=(0,36,35,34,32,30,28)
        def evaluate(k):
            y=cp.empty((x.shape[0],n),cp.float64)
            if k==0:cp.matmul(x,b,out=y)
            else:
                e=fe._engine
                e.call('SetFixedPointEmulationMaxMantissaBitCount',e.h,caps[k])
                e.run(x,b,y)
            return v.coeff.T@y
    if mode=='packed8':
        from speed.digit_product import adjoint as multiply
        def evaluate(k):
            if k<2:
                y=cp.empty((x.shape[0],n),cp.float64)
                if k==0:cp.matmul(x,b,out=y)
                else:fe._engine.run(x,b,y)
            else:y=multiply(v.ao,b,k+3)
            return v.coeff.T@y
    data=[]
    with fe.fixed_precision(36):
        for k in range(count):
            result=evaluate(k)
            rel=float(cp.linalg.norm(result-ref)/cp.linalg.norm(ref))
            assert np.isfinite(rel)
            data.append([rel])
        for rep in range(4):
            for k in (range(count) if rep%2==0 else reversed(range(count))):
                t=now()
                for _ in range(4):evaluate(k)
                data[k].append((now()-t)*250)
    print(mode,int(rev),m,n,*[np.median(x[1:]) for x in data],*[x[0] for x in data],flush=True)
def swap(v,z,bits):
    if not os.getenv("ONLY_SMALL"):probe(v,z,True)
    return original(v,z,bits)
def apply(v,z):
    if not os.getenv("ONLY_SMALL"):probe(v,z,False)
    return forward(v,z)
def small_reverse(v,z):
    if v.ao.shape[1]*z.shape[1]<fe.reverse_size:probe(v,z,True)
    return adjoint(v,z)
Factors.adjoint=small_reverse
minimum.wide_adjoint=swap
if mode=='layout':Factors.apply=apply
db=dict(np.load('../../all.npz'))
for key in map(int,sys.argv[1:]):
    i,=np.flatnonzero(db['embedb_id'].astype(int)==key)
    sl=slice(*db['offset'][i:i+2])
    x=db['coordinates_bohr'][sl]
    mol=gto.M(atom=list(zip(db['Z'][sl].tolist(),x)),basis='def2-tzvpp',unit='Bohr',charge=int(db['charge'][i]),verbose=1,max_memory=6500)
    result=minimum.generate(mol,db['probe_xyz_bohr'][i],surface(x,key),'carry')
    print('finished',key,result['residual'],result['second_residual'],flush=True)
