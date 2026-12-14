"""Compare audited labels for the largest probe and residual differences."""
from pathlib import Path
import numpy as np
import sys
from check_delta import values

root = Path('speed')
digits=sys.argv[1:]==['digits']
job=53007 if digits else 52968
table = np.genfromtxt(root/f'four-{job}/aligned.csv', names=True, delimiter=',', encoding='utf8', dtype=None)
indices = set(np.argsort(table['probe_kcal'])[-3:])
indices.update(np.argmax(table[k]) for k in ('first','second'))
variants=('', 'half-aligned/')
if digits:
    variants=('half-aligned/', 'half-aligned/digits-5/')
    indices=np.argsort(table['probe_kcal'])[-2:]
for i in sorted(indices):
    key = table['id'][i]
    data = []
    for extra in variants:
        pattern = ('**/lanes-parallel/bcache-gather/**/cap-36/narrow-36/anchor-quarter/'
                   f'mos-1/scfgrid-select60/pack-both/occ-select/{extra}gram-fixed48/**/{key}.npz')
        file, = (root/'labels/carry').glob(pattern)
        with np.load(file) as a:
            assert a['verified'] and a['solver']=='carry'
            de,g,r1,r2 = a['original_order']
            err = max(r1,r2,*a['independent'],a['residual'],a['second_residual'])
            assert abs(de)<1e-10 and g<1e-5 and err<1e-7, (key,de,g,err)
            fields = ('embedb_id','conf','coords_bohr','z','probes_bohr','xc','basis','grid_level')
            if extra==variants[0]:
                control = {k:a[k] for k in fields}
            else:
                for k in fields:
                    np.testing.assert_array_equal(control[k], a[k])
            data.append((float(a['scf_energy']),values(a),abs(de),g,err))
    x,y = data
    print(key,'original delta',table['probe_kcal'][i],'audit delta',np.max(abs(x[1]-y[1])),
          'SCF delta',abs(x[0]-y[0]),'max native checks',np.maximum(x[2:],y[2:]))
