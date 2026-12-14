"""Validate matched four-GPU results and separate teardown from repeated work."""
from pathlib import Path
import csv,sys
import numpy as np
from ranked_report import report

def check_restarts(lines):
    # A provisional convergence before the stock build triggers a fresh
    # stock SCF. Do not let a different molecule satisfy the restart check.
    pending=None
    active=None
    for line in lines:
        if line.startswith('begin '):
            assert pending is None
            active=int(line.split()[1])
        elif line.startswith('XC updates, stock final ') and line.endswith(' False'):
            assert active is not None
            pending=active
        elif line.startswith('stock restart ') and not line.startswith('stock restart check'):
            assert line.split()[2]=='True' and int(line.split()[3])>0
            assert pending in (None,active)
            pending=None
        elif line.startswith('done '):
            assert pending is None
            active=None
    assert pending is None

def summarize(base,path):
    data=report(base,path,('carry','carry'))
    records={}
    policies=set()
    for i in range(4):
        lines=(path/f'{i}.log').read_text().splitlines()
        check_restarts(lines)
        for line in lines:
            if line.startswith('cleanup policy '):policies.add(line.split()[-1])
            if not line.startswith('resources '):continue
            _,key,*vals=line.split()
            assert int(key) not in records and len(vals)==7
            records[int(key)]=list(map(float,vals))
    assert len(policies)==1
    ids=np.loadtxt(path/'rows.txt',dtype=int)[:,1]
    assert set(records)==set(ids)
    x=np.array([records[k] for k in ids])
    assert np.all(np.isfinite(x)) and x.min()>=0
    with (path/'load.csv').open() as f:
        samples=list(csv.reader(f))[1:]
    peak=max(int(row[3].split()[0]) for row in samples if len(row)==4)
    times=np.vstack([np.loadtxt(p,delimiter=',',ndmin=2) for p in path.glob('worker*.csv')])
    shutdown=float((path/'end').read_text())-times[:,3].max()
    return dict(policy=policies.pop(),**data,setup_s=x[:,0].mean(),compute_s=x[:,1].mean(),
                write_s=x[:,2].mean(),gc_s=x[:,3].mean(),release_s=x[:,4].mean(),
                max_live_mib=x[:,5].max()/2**20,max_reserved_mib=x[:,6].max()/2**20,
                sampled_max_mib=peak,shutdown_s=shutdown)

if __name__=='__main__':
    base,*trials=[Path('speed')/('four-'+s) for s in sys.argv[1:]]
    results=[summarize(base,path) for path in [base,*trials]]
    for r in results:
        print(r['policy'],*(round(r[k],4) for k in ('compute_s','gc_s','release_s','mean_trial_s','wall_trial_s','max_live_mib','max_reserved_mib','sampled_max_mib','shutdown_s')))
    with (trials[-1]/'memory.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
