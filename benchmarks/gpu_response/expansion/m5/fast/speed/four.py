"""Stratified full-label throughput test with one persistent worker per GPU."""
import sys,time,os
from pathlib import Path
import numpy as np
from pyscf import gto
out=Path(sys.argv[1])
db=dict(np.load('../../all.npz'))
if len(sys.argv)==2:
    ao={z:gto.M(atom=[(int(z),(0,0,0))],basis='def2-tzvpp',spin=int(z)%2,verbose=0).nao for z in np.unique(db['Z'])}
    n=np.add.reduceat(np.array([ao[z] for z in db['Z']]),db['offset'][:-1])
    count=int(os.environ.get('QM_SAMPLE','16'))
    if count in (50,128,240,512):
        # Frozen stratified panels make replays independent of prior job directories.
        panel=np.loadtxt(f'speed/panels/{count}.txt',dtype=int)
        assert panel.shape==(count,3) and len(np.unique(panel[:,1]))==count
        rows=panel[:,0]
        np.testing.assert_array_equal(db['embedb_id'][rows].astype(int),panel[:,1])
        np.testing.assert_array_equal(n[rows],panel[:,2])
        if count==50:assert set(rows)==set(np.flatnonzero(n>722))
    else:
        if count not in (16,32,64):raise ValueError('Benchmark size must be 16, 32, 50 (large), 64, 128, 240 or 512')
        rows=np.argsort(n,kind='stable')[((np.arange(count)+.5)*len(n)/count).astype(int)][::-1]
    np.savetxt(out/'rows.txt',np.c_[rows,db['embedb_id'][rows].astype(int),n[rows]],fmt='%d')
    print('sample sizes',n[rows],'sample/population mean',n[rows].mean(),n.mean())
    sys.exit()
from speed.worker_memory import configure
configure(os.environ.get('QM_GC','standard'))
from speed.minimum import generate
from speed.label import surface
from cpks_gpu import cp
import gc
policy=os.environ.get('QM_GC','standard')
assert policy in ('standard','freeze','reuse','native','arena','slab','persist','layered')
if policy!='standard':
    gc.collect()
    gc.freeze()
    gc.disable()
print('cleanup policy',policy,flush=True)
for i,key,nao in np.loadtxt(out/'rows.txt',dtype=int):
    try:(out/f'{key}.claim').touch(exist_ok=False)
    except FileExistsError:continue
    start=time.time()
    sl=slice(*db['offset'][i:i+2])
    x=db['coordinates_bohr'][sl]
    mol=gto.M(atom=list(zip(db['Z'][sl].tolist(),x)),basis='def2-tzvpp',unit='Bohr',charge=int(db['charge'][i]),verbose=1,max_memory=6500)
    assert mol.nao==nao
    print('begin',key,nao,flush=True)
    ready=time.time()
    r=generate(mol,db['probe_xyz_bohr'][i],surface(x,int(key)),os.environ.get('QM_MODE','warp'))
    assert max(r['residual'],r['second_residual'])<1e-7
    assert all(np.isfinite(r[k]).all() for k in ('energy','cubic','quartic_diag','cross','dipole','esp','second_moment'))
    solved=time.time()
    np.savez(out/f'{key}.npz',embedb_id=key,conf=db['conf'][i],worker=sys.argv[2],start=start,**r)
    written=time.time()
    gc.collect()
    collected=time.time()
    pool=cp.get_default_memory_pool()
    if policy!='reuse' or pool.total_bytes()>8<<30:
        pool.free_all_blocks()
    released=time.time()
    if nao>722:
        import resource
        print('peak KiB',key,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    print('resources',key,ready-start,solved-ready,written-solved,collected-written,released-collected,pool.used_bytes(),pool.total_bytes(),flush=True)
    print('done',key,nao,time.time()-start,r['times'],flush=True)
    with open(out/f'worker{sys.argv[2]}.csv','a') as f:print(key,nao,start,time.time(),sep=',',file=f)
