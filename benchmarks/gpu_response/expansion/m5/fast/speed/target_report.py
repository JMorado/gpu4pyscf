"""Compare runs on identical minima with the 12-hour capacity requirement."""
import csv
import sys
from pathlib import Path
import numpy as np
from batch_compare import batch
from memory_report import summarize

def compare(base, trial):
    result = summarize(base,trial)
    _, rows, stages, _ = batch(trial)
    scf, response, mean = stages.mean(axis=0)
    energy = []
    for key in rows[:,1]:
        with np.load(base/f'{key}.npz') as a, np.load(trial/f'{key}.npz') as b:
            energy.append(abs(float(a['scf_energy'])-float(b['scf_energy'])))
    assert np.isfinite(energy).all()
    logs = [p.read_text() for p in trial.glob('[0-3].log')]
    result.update(scf_s=scf, response_s=response, other_s=mean-scf-response,
                  max_scf_delta_Eh=max(energy),
                  starting_densities=sum(t.count('initial density rank') for t in logs))
    for seconds in (60,240):
        remaining = (4*12*3600-50*seconds)/49950
        result[f'required_speedup_{seconds}'] = mean/remaining
    return result

if __name__=='__main__':
    paths=[Path(f'speed/four-{key}') for key in sys.argv[1:]]
    records=[compare(paths[0],p) for p in paths]
    for r in records:
        print(r['trial'], *(f'{r[k]:.5g}' for k in ('scf_s','response_s','mean_trial_s',
           'balanced_h_60','balanced_h_240','max_scf_delta_Eh','max_probe_kcal',
           'max_residual','rejected','fallback','starting_densities')))
    with (paths[-1]/'target.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
