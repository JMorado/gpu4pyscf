"""Separate cached, host and low-memory cases without dropping any timings."""
from pathlib import Path
import sys,csv
import numpy as np
from batch_compare import batch
from check_delta import values
base,trial=[Path('speed/four-'+k) for k in sys.argv[1:]]
old,table,x,tx=batch(base)
new,ids,y,ty=batch(trial)
np.testing.assert_array_equal(table,ids)
assert old==new=='carry'
digits=(trial/'digit_grid').exists() and (trial/'digit_grid').read_text().strip()=='5'
if digits:
    assert not (base/'digit_grid').exists() or (base/'digit_grid').read_text().strip()=='off'
    assert (base/'half_grid').read_bytes()==(trial/'half_grid').read_bytes()
    for name,default in [('start_align','1'),('start_tensor','0'),('extra_step','off')]:
        assert (trial/name).read_text().strip()==default
else:assert (base/'half_grid').read_text().strip()=='0'
assert (trial/'half_grid').read_text().strip() in ('aligned','lanes')
for flag in base.iterdir():
    if flag.is_file() and '.' not in flag.name and flag.name not in ('start','end','half_grid','digit_grid'):
        assert flag.read_bytes()==(trial/flag.name).read_bytes(),flag.name
events={}
for log in trial.glob('?.log'):
    key=None
    for line in log.read_text().splitlines():
        if line.startswith('begin '):
            assert key is None
            key=int(line.split()[1])
            path=None
        if line.startswith('host grid keeps'):path='host'
        if line.startswith('bf16 grid skipped'):path='memory'
        if line.startswith('bf16 grid cached'):path='cached'
        if line.startswith('done '):
            assert path and key==int(line.split()[1]) and key not in events
            events[key]=path
            key=None
assert len(events)==len(ids)
records=[]
for (_,key,n),before,after in zip(ids,x,y,strict=True):
    with np.load(base/f'{key}.npz') as a,np.load(trial/f'{key}.npz') as b:
        assert a['verified'] and b['verified']
        np.testing.assert_array_equal(a['probes_bohr'],b['probes_bohr'])
        records.append(dict(id=key,nao=n,nocc=b['occupied'].shape[1],path=events[key],
                         saved_s=before[2]-after[2],response_saved_s=before[1]-after[1],
                         probe_kcal=abs(values(a)-values(b)).max(),
                         first=float(b['residual']),second=float(b['second_residual'])))
with (trial/'aligned.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
for tag in ('all','cached','host','memory'):
    part=[r for r in records if tag=='all' or r['path']==tag]
    if not part:continue
    saved=np.array([r['response_saved_s'] for r in part])
    print(tag,len(part),'response mean s saved',saved.mean(),'wins',(saved>0).sum(),
          'max probe kcal/mol',max(r['probe_kcal'] for r in part),
          'max residual',max(max(r['first'],r['second']) for r in part))
print('elapsed',tx,ty)

delta=x-y
sample=np.random.default_rng(53000).integers(0,len(x),(5000,len(x)))
for column in (1,2):
    print('paired',column,delta[:,column].mean(),(delta[:,column]>0).sum(),
        np.quantile(delta[sample,column].mean(axis=1),[.025,.975]))
