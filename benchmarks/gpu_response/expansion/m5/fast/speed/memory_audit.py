"""Validate independent response checks across the worker allocator boundary."""
from pathlib import Path
import csv,sys
import numpy as np
from check_delta import values

def compare(key,mode='',reference=None):
    root=Path('speed/labels')
    large=key==49700
    old=root/('auto' if large else 'carry')/f'{key}.npz'
    new=root/'carry/layered'/mode/f'{key}.npz'
    if mode=='range/inner-0.01':
        old=root/'carry/layered/range'/f'{key}.npz'
    if mode=='range/inner-0.01/single':
        old=root/'carry/layered'/('dynamic' if large else 'range/inner-0.01')/f'{key}.npz'
    if mode.startswith('range/inner-0.01/single/'):
        old=root/'carry/layered/range/inner-0.01/single'/f'{key}.npz'
    if mode.startswith('range/inner-0.01/single/wide/point/') or mode.endswith('/select/point'):
        old=root/'carry/layered/range/inner-0.01/single/wide/point'/f'{key}.npz'
    if '/wide68/' in mode:
        old=root/'carry/layered'/mode.replace('/wide68/','/wide/')/f'{key}.npz'
    if '/fusion-1/' in mode:
        old=root/'carry/layered'/mode.replace('/fusion-1/','/')/f'{key}.npz'
    if '/dual68/' in mode or '/gram-syrk/' in mode:
        old=root/'carry/layered'/mode.replace('/dual68/','/').replace('/gram-syrk/','/')/f'{key}.npz'
    if '/gram-fixed68/' in mode:
        old=root/'carry/layered'/mode.replace('/dual68/','/').replace('/gram-fixed68/','/')/f'{key}.npz'
    if '/response-fixed68/' in mode:
        old=root/'carry/layered'/mode.replace('/response-fixed68/','/')/f'{key}.npz'
    if '/spatial-distance/' in mode or '/spatial-square/' in mode:
        old=root/'carry/layered'/mode.replace('/spatial-distance/','/').replace('/spatial-square/','/')/f'{key}.npz'
    if '/block-' in mode:
        import re
        old=root/'carry/layered'/re.sub(r'/block-[0-9]+/','/',mode)/f'{key}.npz'
    if '/batch-16384/' in mode:
        old=root/'carry/layered'/mode.replace('/batch-16384/','/').replace('/half-1/','/')/f'{key}.npz'
    if '/response-fixed60/' in mode or '/response-fixed56/' in mode:
        old=root/'carry/layered'/mode.replace('/response-fixed60/','/response-fixed68/').replace('/response-fixed56/','/response-fixed68/')/f'{key}.npz'
    if '/wide60/' in mode:
        old=root/'carry/layered'/mode.replace('/wide60/','/wide68/').replace('/response-fixed60/','/response-fixed68/')/f'{key}.npz'
    if '/reverse-fixed60/' in mode or '/occ-fixed60/' in mode:
        old=root/'carry/layered'/mode.replace('/reverse-fixed60/','/').replace('/occ-fixed60/','/')/f'{key}.npz'
    if '/occ-select/' in mode:
        old=root/'carry/layered'/mode.replace('/reverse-fixed60/','/').replace('/occ-select/','/')/f'{key}.npz'
    if '/scfgrid-select60/' in mode or '/pack-' in mode:
        import re
        clean=re.sub(r'/pack-(forward|both)/','/',mode) if '/pack-' in mode else mode.replace('/scfgrid-select60/','/')
        old=root/'carry/layered'/clean/f'{key}.npz'
    if '/mos-1/' in mode:
        old=root/'carry/layered'/mode.replace('/mos-1/','/')/f'{key}.npz'
    if '/anchor-' in mode:
        import re
        old=root/'carry/layered'/re.sub(r'/anchor-[^/]+/','/',mode)/f'{key}.npz'
    if '/cap-' in mode:
        import re
        old=root/'carry/layered'/re.sub(r'/(?:cap|anchor)-[^/]+(?=/)','',mode)/f'{key}.npz'
    if '/gram-fixed48/' in mode or '/gram-fixed40/' in mode:
        import re
        old=root/'carry/layered'/re.sub(r'/(?:cap|anchor|gram)-[^/]+(?=/)','',mode)/f'{key}.npz'
    if '/both48/' in mode or '/both56/' in mode:
        old=root/'carry/layered'/mode.replace('/both48/','/').replace('/both56/','/')/f'{key}.npz'
    if '/native-1/' in mode:
        old=root/'carry/layered'/mode.replace('/native-1/','/')/f'{key}.npz'
    if '/eig-tight/' in mode or '/eig-loose/' in mode:
        old=root/'carry/layered'/mode.replace('/eig-tight/','/').replace('/eig-loose/','/')/f'{key}.npz'
    if '/odiis-' in mode:
        import re
        old=root/'carry/layered'/re.sub(r'/odiis-[^/]+/','/',mode)/f'{key}.npz'
    if '/terminal-' in mode:
        import re
        old=root/'carry/layered'/re.sub(r'/terminal-[^/]+/','/',mode)/f'{key}.npz'
    if '/screening-' in mode:
        import re
        old=root/'carry/layered'/re.sub(r'/(?:traces-1/)?screening-[^/]+/','/',mode)/f'{key}.npz'
    if reference is not None:old=reference
    with np.load(old) as a,np.load(new) as b:
        assert a['solver']==b['solver']==('bounded' if large else 'carry')
        assert b['embedb_id']==a['embedb_id']==key
        for k in ('coords_bohr','z','probes_bohr','grid_bohr','charge_mol','xc','basis','grid_level'):
            np.testing.assert_array_equal(a[k],b[k])
        for r in (a,b):
            if reference is not None and r is a:
                assert np.max([r['residual'],r['second_residual']])<1e-7
                continue
            assert r['independent'].shape==(2,)
            assert np.max([*r['independent'],r['residual'],r['second_residual']])<1e-7
        row=dict(id=key,nao=len(b['occupied']),first=b['independent'][0],second=b['independent'][1],
                 probe_kcal=abs(values(a)-values(b)).max())
        for k in ('scf_energy','cross','energy','cubic','quartic_diag','charge','dipole','second_moment','esp'):
            row[k]=np.max(abs(a[k]-b[k]))
        if '/spatial-' in mode:
            de,g,r1,r2=b['original_order']
            assert de<1e-10 and g<1e-5 and max(r1,r2)<1e-7
            row.update(original_energy_error=de,original_gradient=g,original_first=r1,original_second=r2)
        assert np.isfinite(list(row.values())).all()
        return row

if __name__=='__main__':
    mode=sys.argv[1] if len(sys.argv)>1 else ""
    keys=[9149,34787,21636,49891]
    if mode not in ("range","range/inner-0.01") and not mode.startswith("range/inner-0.01/single/"):keys.append(49700)  # range changes only the resident DF build
    rows=[compare(k,mode) for k in keys]
    with open(f"speed/{mode.replace('/','_') or 'memory'}_audit.csv",'w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
