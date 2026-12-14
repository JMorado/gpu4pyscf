"""Validate 18 native rebuilds against the independently audited combined control."""
from pathlib import Path
from memory_audit import compare
import csv,sys
import numpy as np
out,first=map(int,sys.argv[1:3])
tag=sys.argv[3] if len(sys.argv)>3 else 'surface-overlap/atomic-on/core-native'
base='range/inner-0.01/single/wide68/point/both56/diis-12/reuse-all/scf-orbital/response-fixed60/spatial-square/direct-all/projection-both/pool-all/fields-both/traces-1/screening-batch/eig-tight/cap-36/anchor-quarter/mos-1/scfgrid-select60/pack-both/occ-select/gram-fixed48/reverse-fixed60/df-packed'
keys=[[5772,49891],[9149,6378,20669,25759,39302],[40809,21161,21548],[21636,21490,20815],[34787,41467,1728,4471,30793]]
mode=base.replace('/fields-both/',f'/{tag}/fields-both/')
if len(sys.argv)>4:
    assert sys.argv[4] in ('36','48')
    mode=mode.replace('/cap-36/',f'/cap-36/narrow-{sys.argv[4]}/')
if len(sys.argv)>5:
    assert sys.argv[5] in ('lanes','aligned')
    mode=mode.replace('/gram-fixed48/',f'/half-{sys.argv[5]}/gram-fixed48/')
if len(sys.argv)>6:
    assert sys.argv[6]=="5"
    mode=mode.replace("/gram-fixed48/","/digits-5/gram-fixed48/")
root=Path('speed/labels/carry/layered')
rows=[]
for job,ids in enumerate(keys,first):
    log=Path(f'speed/bench-{job}.log').read_text()
    assert 'Traceback' not in log
    for marker in ('surface check','metric blocks cd','original ordering with fresh native DF','original ordering check'):
        assert log.count(marker)==len(ids),(job,marker)
    for key in ids:
        row=compare(key,mode,reference=root/base/f'{key}.npz')
        with np.load(root/mode/f'{key}.npz') as b:
            row.update(job=job,esp_error=float(b['esp_error']),internal_first=float(b['residual']),internal_second=float(b['second_residual']))
        rows.append(row)
assert len({r['id'] for r in rows})==18
for k in ('original_energy_error','original_gradient','original_first','original_second','first','second','internal_first','internal_second','probe_kcal','esp_error'):
    print(k,max(r[k] for r in rows))
with open(f'speed/four-{out}/onebody_audit.csv','w') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
