"""Check each response order and potential separately to detect cancellation."""
import sys,csv
from pathlib import Path
from batch_compare import batch
from check_delta import values
import numpy as np

def compare(old,new):
    _,table,base,_=batch(old)
    _,sample,trial,_=batch(new)
    np.testing.assert_array_equal(table,sample)
    for (_,key,n),x,y in zip(table,base,trial,strict=True):
        with np.load(old/f'{key}.npz') as a,np.load(new/f'{key}.npz') as b:
            for k in ('coords_bohr','z','grid_bohr','probes_bohr','charge_mol','conf','xc','basis','grid_level'):
                np.testing.assert_array_equal(a[k],b[k])
            r=dict(id=key,nao=n,worker_s=y[2],saved_s=x[2]-y[2],response_saved_s=x[1]-y[1],
                   probe_kcal=abs(values(a)-values(b)).max())
            for k in ('scf_energy','energy','cross','cubic','quartic_diag','charge','dipole','second_moment','esp'):
                r[k]=np.max(abs(a[k]-b[k]))
            for power,name in enumerate(('energy','cubic','quartic_diag'),2):
                r[f'q{power}_kcal']=627.509474*.834**power*r[name]
            assert np.isfinite(list(r.values())).all()
            yield r

paths=[Path('speed/four-'+j) for j in sys.argv[1:]]
assert paths and len(paths)%2==0
rows=[r for a,b in zip(paths[::2],paths[1::2]) for r in compare(a,b)]
assert len(rows)==len({r['id'] for r in rows})
with (paths[-1]/'response_accuracy.csv').open('w') as out:
    w=csv.DictWriter(out,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for k in list(rows[0])[5:]:print(k,max(r[k] for r in rows))
for k in ('worker_s','saved_s','response_saved_s'):
    vals=np.array([r[k] for r in rows])
    print(k,vals.mean(),np.median(vals))
mean=np.mean([r['worker_s'] for r in rows])
for tail in (60,240):
    print('tail_s',tail,'projected_h',(49950*mean+50*tail)/14400,'speedup_needed',mean*49950/(12*14400-50*tail))
