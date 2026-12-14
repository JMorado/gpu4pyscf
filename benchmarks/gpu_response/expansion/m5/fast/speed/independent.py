"""Independent 512-case timing, including every worker and calculation."""
import sys
from pathlib import Path
import numpy as np
from batch_compare import batch
p=Path('speed/four-'+sys.argv[1])
mode,table,t,wall=batch(p)
assert len(table)==512 and mode=='carry' and np.all(np.diff(table[:,2])<=0)
assert table[:,2].max()<=722 and len(set(table[:,1]))==512
for path,col in [('240.txt',1),('audit.txt',0)]:
    ids=np.loadtxt(Path('speed/panels')/path,usecols=col,dtype=int)
    assert not set(ids).intersection(table[:,1])
settings=dict(nuclear='grouped',lanes='parallel',surface='overlap',threads='4',mode='carry',
              gram='fixed48',metric='both56',scf_grid='select60',response_cap='36',weight='stock')
for flag,value in settings.items():assert (p/flag).read_text().strip()==value
assert (p/'final_lanes').read_text().strip()=='stock'
def validate(p,table):
    res=[]
    db=dict(np.load('../../all.npz'))
    for i,key,n in table:
        with np.load(p/f'{key}.npz') as a:
            assert a['verified'] and a['esp'].shape==(4,128)
            assert np.isfinite(a['scf_energy'])
            assert int(db['embedb_id'][i])==key and a['conf']==db['conf'][i]
            sl=slice(*db['offset'][i:i+2])
            np.testing.assert_array_equal(a['z'],db['Z'][sl])
            np.testing.assert_allclose(a['coords_bohr'],db['coordinates_bohr'][sl],rtol=0,atol=1e-12)
            np.testing.assert_array_equal(a['probes_bohr'],db['probe_xyz_bohr'][i])
            assert a['first'].shape==(4,n,a['occupied'].shape[1])
            for field in ('first','occupied','charge','frozen','relax','grid_bohr'):
                assert np.isfinite(a[field]).all()
            res.append((a['residual'],a['second_residual']))
    print('max residuals',np.max(res,axis=0))

validate(p,table)
if len(sys.argv)==2:
    sys.exit('Supply a second job ID for the 50 largest molecules.')
else:
    q=Path('speed/four-'+sys.argv[2])
    kind,tail,u,seconds=batch(q)
    assert kind=='bounded' and len(tail)==50 and tail[:,2].min()>722
    from pyscf import gto
    db=dict(np.load('../../all.npz'))
    ao={z:gto.M(atom=[(int(z),(0,0,0))],basis='def2-tzvpp',spin=int(z)%2,verbose=0).nao for z in np.unique(db['Z'])}
    n=np.add.reduceat(np.array([ao[z] for z in db['Z']]),db['offset'][:-1])
    assert len(n)==50000 and set(np.flatnonzero(n>722))==set(tail[:,0])
    np.testing.assert_array_equal(n[tail[:,0]],tail[:,2])
    validate(q,tail)
    for flag in p.iterdir():
        if flag.is_file() and '.' not in flag.name and flag.name not in ('start','end'):
            if not (q/flag.name).exists() and flag.name in ('start_align','start_tensor','extra_step','digit_cache'):
                assert flag.read_text().strip()==dict(start_align='1',start_tensor='0',extra_step='off',digit_cache='off')[flag.name]
                continue
            if flag.name=='digit_grid' and not (q/flag.name).exists():
                assert flag.read_text().strip() in ('off','5')
                assert 'fac.bounded=True' in (p/'src/speed/bounded.py').read_text()
                assert "not getattr(v,'bounded',False)" in (p/'src/speed/digit_product.py').read_text()
                continue
            if flag.name=='half_grid' and flag.read_text().strip()=='aligned' and (q/'half_grid').read_text().strip()=='0':
                assert "class BoundedAction(AOAction)" in (p/'src/speed/bounded.py').read_text()
                assert 'QM_HALF_GRID' not in (p/'src/speed/bounded.py').read_text()
                assert (q/'half_grid').read_text().strip()=='0'
                continue
            if flag.name=='narrow' and not (q/'narrow').exists():
                # Narrow forward dispatch is explicitly disabled on RecomputedGrid.
                assert 'fac.bounded=True' in (p/'src/speed/bounded.py').read_text()
                assert 'not getattr(self,"bounded",False)' in (p/'src/speed/ao_grid.py').read_text()
                continue
            if not (q/flag.name).exists() and flag.name in ('anchor_mo','warm_grid','final_mo'):
                assert flag.read_text().strip()=='stock'
                continue
            assert flag.read_bytes()==(q/flag.name).read_bytes(),flag.name
    cost=u[:,2].sum()
    print('large worker s',u.mean(0),'min, max',u[:,2].min(),u[:,2].max())
    print('large elapsed',seconds,'large cost in balanced minutes',cost/240)
    print('ordinary balanced plus separate large job h',49950*t[:,2].mean()/14400+seconds/3600)
    print('both at measured wall rate h',(49950*wall/512+seconds)/3600)
    print('ordinary repeated 512 + partial batch h',(98*wall+seconds)/3600)
    np.savetxt(q/'timings.csv',np.column_stack([tail,u]),delimiter=',',
            fmt=['%d','%d','%d','%.8f','%.8f','%.8f'],
            header='row,id,nao,scf_s,response_s,worker_s',comments='')
def hours(s):return (49950*s+cost)/14400
print('elapsed',wall,'worker s',t.mean(0),'max s',t[:,2].max())
print('balanced h',hours(t[:,2].mean()),'repeated 512-case batches h',hours(wall/128))
rng=np.random.default_rng(52902)
draws=sum(rng.choice(g,(10000,8)).sum(1) for g in t[:,2].reshape(64,8))/512
print('ordinary sampling sensitivity h',np.percentile(hours(draws),[2.5,97.5]))
print('break-even large case mean s',(12*14400-49950*t[:,2].mean())/50)

if len(sys.argv)>3:
    ref=Path('speed/four-'+sys.argv[3])
    tag,control,before,elapsed=batch(ref)
    assert tag==mode
    np.testing.assert_array_equal(table,control)
    delta=before-t
    print('wall change s',elapsed-wall,'paired savings s',delta.mean(0),'wins',(delta>0).sum(0))
    for column in [1,2]:
        draws=rng.choice(delta[:,column],(10000,len(delta))).mean(1)
        print('paired savings interval s',column,np.percentile(draws,[2.5,97.5]))
