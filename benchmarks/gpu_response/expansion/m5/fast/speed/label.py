"""Label selected EMBEDB minima from the packed 50k input. Run from fast."""
from pathlib import Path
import argparse,gc,os
import numpy as np
from pyscf import gto
if __name__=='__main__':
    from speed.worker_memory import configure
    configure(os.environ.get('QM_GC','standard'))
from speed.minimum import generate
from cpks_gpu import cp

def surface(x,key):
    rng=np.random.default_rng([132,int(key)])
    points=[]
    for r in (1.6,2.2,3.,4.):
        v=rng.normal(size=(2048,3))
        q=x[rng.integers(len(x),size=len(v))]+v/np.linalg.norm(v,axis=1)[:,None]*r/.529177210903
        keep=np.linalg.norm(q[:,None]-x[None],axis=-1).min(1)>.999*r/.529177210903
        points.extend(q[keep][:32])
    if len(points)!=128:raise RuntimeError('Insufficient surface points')
    return np.array(points)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('ids',nargs='+',type=int,help='EMBEDB molecule IDs')
    ap.add_argument('--mode',choices=['auto','verified','reuse','packed','projected','pipeline','direct','accelerated','warp','adaptive','gradient','ao','contracted','increment','local','overlap','bounded','panel','augment','shared','checked','mask','ranked','tensor','delta','seed','carry','screen','light'],default='verified')
    args=ap.parse_args()
    policy=os.environ.get('QM_GC','standard')
    if policy not in ('standard','arena','layered','persist'):
        ap.error('Unknown label allocator')
    out=Path('speed/labels')/args.mode
    if policy!='standard':
        out=out/policy
        gc.collect()
        gc.freeze()
        gc.disable()
    from speed.fp64_engine import enabled,mode
    if enabled:out=out/mode
    if os.environ.get('QM_INNER_GRID'):
        out=out/f"inner-{float(os.environ['QM_INNER_GRID']):g}"
    if os.getenv("QM_AO_CACHE")=="single":out=out/"single"
    if os.getenv("QM_JOINT"):out=out/os.environ["QM_JOINT"]
    if os.getenv("QM_POINT_GGA")=="1":out=out/"point"
    if os.getenv("QM_METRIC"):out=out/os.environ["QM_METRIC"]
    for variable,tag,allowed in (
        ('QM_DIIS_SPACE','diis',('5','8','12')),
        ('QM_GRID_REUSE','reuse',('rho','all')),
        ('QM_SCF_REFINE','scf',('gradient','orbital')),
        ('QM_SCF_VERIFY','verify',('adaptive','inline')),
        ('QM_SECOND_PREDICT','predict',('coul','half','quarter')),
        ('QM_RESPONSE_BLAS','response',('fixed68','fixed60','fixed56')),
        ('QM_SPATIAL','spatial',('distance','square')),
        ('QM_DIRECT_DF','direct',('warm','response','all','check','flat')),
        ('QM_EXCHANGE_REUSE','projection',('both','audit','guard')),
        ('QM_POOL','pool',('all','trim','driver','boundary','release')),
        ('QM_SURFACE','surface',('cpu','symmetric','gpu','packed','overlap')),
        ('QM_THREADS','threads',('1','2','3')),
        ('QM_NUCLEAR','nuclear',('grouped','check')),
        ('QM_WEIGHT','weight',('anchor','all')),
        ('QM_LANES','lanes',('parallel','check','register')),
        ('QM_WARM_GRID','warmgrid',('1','2')),
        ('QM_BOUNDED_CACHE','bcache',('packed','gather')),
        ('QM_FINAL_LANES','flanes',('parallel','check')),
        ('QM_ATOMIC','atomic',('on','check')),
        ('QM_CORE','core',('cpu','check','native','nativecheck')),
        ('QM_START_GRAM','earlygram',('triangle',)),
        ('QM_FINAL_GRID','final',('40','48','60')),
        ('QM_AO_DUAL','dualcache',('initial','delta')),
        ('QM_PAIR_FIELDS','fields',('both','kernel','reuse','audit')),
        ('QM_TRACE_REUSE','traces',('1','audit')),
        ('QM_DF_SCREEN','screening',('filter','grouped','batch')),
        ('QM_TERMINAL','terminal',('grid','probe','exchange','check')),
        ('QM_OCC_DIIS','odiis',('probe','factor','sqrt','gap','panel','verify')),
        ('QM_GRID_ACC','acc',('1',)),
        ('QM_TILE','tile',('8','32')),
        ('QM_PRED_CACHE','pc',('on',)),
        ('QM_TRIAL_TOL','trial',('5e-7','8e-6','2e-5')),
        ('QM_SUBSPACE','eig',('tight','loose')),
        ('QM_NATIVE_DF_AUDIT','native',('1',)),
        ('QM_RESPONSE_CAP','cap',('32','36','40','48')),
        ('QM_NARROW','narrow',('36','48')),
        ('QM_ANCHOR_MO','anchor_mo',('probe','36','44','52')),
        ('QM_FINAL_MO','final_mo',('60','68','60check','68check')),
        ('QM_ANCHOR','anchor',('single','quarter','half','fixed32','fixed36','fixed40','fixed48')),
        ('QM_OCC_REUSE','mos',('1','audit')),
        ('QM_SCF_GRID','scfgrid',('select60',)),
        ('QM_SECOND_PACK','pack',('forward','both','audit')),
        ('QM_OCC_BLAS','occ',('fixed60','select')),
        ('QM_START_SCREEN','screen',('1e-6','1e-5','1e-4')),
        ('QM_START_POINTS','points',('1e-6','1e-4','1e-3','1e-2','1e-1')),
        ('QM_DF_SETUP','setup',('share',)),
        ('QM_GRID_BLOCK','block',('2048','3072','6144','8192')),
        ('QM_INNER_BATCH','batch',('8192','16384','32768')),
        ('QM_HALF_GRID','half',('1','bf','lanes','aligned')),
        ('QM_DIGIT_GRID','digits',('5',)),
        ('QM_DIGIT_CACHE','digitcache',('1',)),
        ('QM_START_ALIGN','start-align',('1','4','8','16')),
        ('QM_EXTRA_STEP','extra-step',('3','4')),
        ('QM_START_TENSOR','start-tensor',('0','1','2','3','4','5','6')),
        ('QM_GRAM','gram',('syrk','fixed68','fixed48','fixed40')),
        ('QM_SCF_FUSE','fusion',('1',)),
        ('QM_REVERSE','reverse',('cutlass','fixed60')),
        ('QM_GRAPH','graph',('grid','check')),
        ('QM_INNER_DF','df',('tf32','pair','packed')),
    ):
        trial=os.getenv(variable)
        if trial:
            if trial not in allowed:raise ValueError(variable)
            out=out/(tag+'-'+trial)
    out.mkdir(exist_ok=True,parents=True)
    with np.load('../../all.npz') as db:
        keys={int(k):i for i,k in enumerate(db['embedb_id'])}
        offset=db['offset']
        Z=db['Z']
        xyz=db['coordinates_bohr']
        charges=db['charge']
        probes=db['probe_xyz_bohr']
        for key in args.ids:
            dest=out/f'{key}.npz'
            if dest.exists():continue
            i=keys[key]
            sl=slice(*offset[i:i+2])
            x=xyz[sl]
            mol=gto.M(atom=list(zip(Z[sl].tolist(),x)),basis='def2-tzvpp',unit='Bohr',charge=int(charges[i]),verbose=1,max_memory=6500)
            results=generate(mol,probes[i],surface(x,key),args.mode)
            if not all(np.isfinite(results[k]).all() for k in ('esp','energy','cubic','quartic_diag','dipole','second_moment','cross')):
                raise FloatingPointError(key)
            if args.mode in ('auto','verified','reuse','packed','projected','pipeline','direct','accelerated','warp','adaptive','gradient','ao','contracted','increment','local','overlap','bounded','panel','augment','shared','checked','mask','ranked','tensor','delta','seed','carry') and not (results['residual'] < 1.e-7 and results['second_residual'] < 1.e-7):
                raise RuntimeError('Response did not converge')
            tmp=dest.with_suffix('.tmp.npz')
            np.savez(tmp,embedb_id=key,conf=db['conf'][i],**results)
            tmp.replace(dest)
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
            if os.getenv("QM_POOL")=="release":
                from speed.pool_trace import trace
                trace()
if __name__=='__main__':main()
