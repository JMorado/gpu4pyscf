"""Summarize replay timings in ms and maximum relative errors by dispatch."""
import sys
from pathlib import Path
import numpy as np

mode=sys.argv[1]
methods=['native','fixed']+{
    'layout':['left','right','both','copy'],
    'reduce':['split2','split4','split8'],
    'digits':['b35','b34','b32','b30','b28'],
    'packed8':['d5','d6']
}[mode]
rows=[]
for job in sys.argv[2:]:
    lines=Path(f'speed/bench-{job}.log').read_text().splitlines()
    done=[line for line in lines if line.startswith('finished ')]
    assert done and all(max(map(float,line.split()[2:]))<1e-7 for line in done)
    rows.extend([list(map(float,line.split()[1:])) for line in lines if line.startswith(mode+' ')])
data=np.asarray(rows)
assert data.shape[1]==3+2*len(methods) and np.isfinite(data).all()
print('methods',*methods)
for k in (0,1):
    a=data[data[:,0]==k]
    mask=(a[:,1]>=64)&(a[:,2]>=64) if k==0 else (a[:,1]*a[:,2]>=36000)
    for tag,b in [('native',a[~mask]),('fixed36',a[mask])]:
        if not len(b):continue
        t,err=np.split(b[:,3:],2,axis=1)
        print('direction',k,tag,len(b),'times',t.sum(0),'wins',
              np.bincount(t.argmin(1),minlength=len(methods)),'max relative',err.max(0))
header='reverse,m,n,'+','.join(name+'_'+unit for unit in ('ms','err') for name in methods)
np.savetxt('speed/grid-'+mode+'-'+sys.argv[-1]+'.csv',data,delimiter=',',header=header)
