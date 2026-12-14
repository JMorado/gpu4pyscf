"""Validate and compare complete matched four-GPU batches without pooling timings."""
from pathlib import Path
import sys, csv
import numpy as np
from check_delta import values

def batch(path):
    path=Path(path)
    wall=float((path/'end').read_text())-float((path/'start').read_text())
    table=np.loadtxt(path/'rows.txt',dtype=int)
    times={}
    for worker in range(4):
        for key,n,t0,t1 in np.loadtxt(path/f'worker{worker}.csv',delimiter=',',ndmin=2):
            assert key not in times and t1>t0
            times[key]=(n,worker,t1-t0)
    assert len(table)==len(times)==len(list(path.glob('*.npz')))
    rows=[]
    mode=None
    for _,key,n in table:
        with np.load(path/f'{key}.npz') as a:
            size,worker,elapsed=times[key]
            assert key==a['embedb_id'] and int(a['worker'])==worker and n==size==len(a['occupied'])
            assert a['grid_level']==3 and a['basis']=='def2-tzvpp' and a['xc']=='HYB_GGA_XC_WB97X_D3'
            assert a['probes_bohr'].shape==(4,3)
            assert np.max([a['residual'],a['second_residual']])<1e-7
            assert all(np.isfinite(a[k]).all() for k in ('energy','cross','dipole','second_moment','esp','cubic','quartic_diag','times'))
            if mode is None:mode=str(a['solver'])
            assert mode==a['solver']
            rows.append((a['times'][0],a['times'][1:].sum(),elapsed))
    return mode,table,np.array(rows),wall

def main(paths):
    dest=Path(paths[-1])/'batch_comparison.csv'
    records=[]
    for index,p in enumerate(paths):
        mode,sample,t,wall=batch(p)
        if index==0:reference=sample
        np.testing.assert_array_equal(sample,reference)
        delta=[]
        for _,key,_ in sample:
            with np.load(Path(paths[0])/f'{key}.npz') as a,np.load(Path(p)/f'{key}.npz') as b:
                for k in ('coords_bohr','z','grid_bohr','probes_bohr','charge_mol','conf'):
                    np.testing.assert_array_equal(a[k],b[k])
                delta.append(abs(values(a)-values(b)).max())
        scf,post,worker=t.mean(0)
        r=dict(batch=Path(p).name,mode=mode,count=len(sample),scf_s=scf,response_s=post,worker_s=worker,
               wall_s=wall,balanced_hours=worker*50000/14400,batch_scaled_hours=wall*50000/(3600*len(t)),
               max_probe_delta_kcal=max(delta))
        print(r)
        records.append(r)
    with dest.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
if __name__=='__main__':main(sys.argv[1:])
