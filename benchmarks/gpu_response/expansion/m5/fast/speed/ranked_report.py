"""Check a second stratified panel and report throughput independently."""
from pathlib import Path
import csv
import numpy as np
from batch_compare import batch
from check_delta import values

def report(old,new,expected=('checked','ranked')):
    modes,rows,stages,walls=zip(*(batch(p) for p in (old,new)))
    assert modes==expected
    np.testing.assert_array_equal(*rows)
    base,trial=stages
    max_probe=max_res=0.
    for _,key,_ in rows[0]:
        with np.load(old/f'{key}.npz') as a,np.load(new/f'{key}.npz') as b:
            for name in ('coords_bohr','z','grid_bohr','probes_bohr','charge_mol','conf'):
                np.testing.assert_array_equal(a[name],b[name])
            diff=np.max(np.abs(values(a)-values(b)))
            assert np.isfinite(diff)
            max_probe=max(max_probe,diff)
            max_res=max(max_res,float(b['residual']),float(b['second_residual']))
    logs=[p.read_text() for p in new.glob('[0-3].log')]
    checks=[float(line.split()[2]) for log in logs for line in log.splitlines() if line.startswith('block ')]
    assert len(logs)==4 and len(checks)>=2*len(trial) and np.all(np.isfinite(checks))
    pids={r[1].strip() for r in list(csv.reader((new/'load.csv').open()))[1:] if len(r)>=2}
    mean=trial[:,2].mean()
    def hours(cost):return (49950*mean+50*cost)/14400
    return dict(reference=old.name,trial=new.name,count=len(trial),largest=rows[0][:,2].max(),
                mean_ref_s=base[:,2].mean(),mean_trial_s=mean,
                wall_ref_s=walls[0],wall_trial_s=walls[1],
                response_reduction_pct=100*(1-trial[:,1].sum()/base[:,1].sum()),
                faster_response=int((trial[:,1]<base[:,1]).sum()),faster_total=int((trial[:,2]<base[:,2]).sum()),
                rejected=sum(v>=1e-7 for v in checks),fallback=sum(log.count('fallback to refined solver') for log in logs),
                pids=len(pids),max_probe_kcal=max_probe,max_residual=max_res,
                balanced_h_60=hours(60),balanced_h_240=hours(240),batch_h=walls[1]*50000/(3600*len(trial)))

def run(tensor=False,seed=False,carry=False):
    root=Path('speed')
    comparisons=[(52109,52133),(52113,52135)] if tensor else [(52085,52109),(52114,52113)]
    expected=('ranked','tensor') if tensor else ('checked','ranked')
    if seed:
        comparisons=[(52133,52140),(52135,52141)]
        expected=('tensor','seed')
    if carry:
        comparisons=[(52140,52154),(52141,52153)]
        expected=('seed','carry')
    ids=set()
    records=[]
    for ref,candidate in comparisons:
        old,new=[root/f'four-{job}' for job in (ref,candidate)]
        panel=set(np.loadtxt(new/'rows.txt',dtype=int)[:,1])
        assert ids.isdisjoint(panel)
        ids.update(panel)
        result=report(old,new,expected)
        print(result)
        records.append(result)
    assert len(ids)==48
    name='tensor_validation.csv' if tensor else 'ranked_validation.csv'
    if seed:name='seed_validation.csv'
    if carry:name='carry_validation.csv'
    with (root/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group()
    group.add_argument('--tensor',action='store_true')
    group.add_argument('--seed',action='store_true')
    group.add_argument('--carry',action='store_true')
    run(**vars(ap.parse_args()))
