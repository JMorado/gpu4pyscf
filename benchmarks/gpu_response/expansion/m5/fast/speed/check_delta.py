from pathlib import Path
import numpy as np
def values(r):
    return np.stack([627.509474*(r['energy']*q*q+np.einsum('iii->i',r['cubic'])*q**3+r['quartic_diag']*q**4) for q in [-.834,.834,-.417,.417]])
if __name__=='__main__':
    for path in sorted(Path('speed').glob('test_*_*.npz')):
        i=path.stem.split('_')[-1]
        a=dict(np.load(path))
        b=dict(np.load(f'speed/paired_reference_{i}.npz'))
        print(path.stem,np.round(a['times'],2),*(f'{v:.2g}' for v in [abs(values(a)-values(b)).max()]+[np.max(abs(a[k]-b[k])) for k in ('dipole','second_moment','cubic','quartic_diag')]))
