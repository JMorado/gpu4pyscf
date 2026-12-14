"""Accelerate only the initial SCF iterations. Keep final SCF and response in their original precision."""
import os
from cpks_gpu import cp
from speed.scf_reuse import kernel
from gpu4pyscf.lib.cupy_helper import add_sparse,transpose_sum

scale=cp.ElementwiseKernel(
    'raw float32 ao, raw float32 w, int32 g, int32 size','float32 z',
    '''int j=i%g;
       z=ao[i]*w[j]+ao[size+i]*w[g+j]+ao[2*size+i]*w[2*g+j]+ao[3*size+i]*w[3*g+j];''',
    'gga_weight_four')

def start(mf,limit=6,exchange=False,gradient=None,incremental=False,delta_k=False,extend=False,start_grid=None):
    assert mf.xc=='HYB_GGA_XC_WB97X_D3' and mf.mol.spin==0
    anchor_mode=os.getenv("QM_ANCHOR")
    if anchor_mode:
        assert incremental and os.getenv("QM_SCF_REFINE")=="orbital"
        from speed.anchor import potential as anchor_potential
        print('anchor precision',anchor_mode,flush=True)
    start_tensor=int(os.getenv("QM_START_TENSOR","0"))
    assert 0<=start_tensor<=6
    if start_tensor:
        from speed.start_tensor import potential as tensor_potential
    fuse=os.getenv("QM_SCF_FUSE")=="1"
    direct=os.getenv("QM_WEIGHT")
    if direct:
        assert direct in ("anchor","all") and not fuse
        from speed.scf_fusion import weighted,weighted_delta
    if fuse:from speed.scf_fusion import density,weighted
    ni=mf._numint
    stock=ni.nr_rks
    saved_occ=[]
    occ_source=[]
    if os.getenv("QM_OCC_REUSE"):
        from speed.grid_transfer import occupied_pass
        from functools import partial
        stock=partial(occupied_pass,stock,saved_occ,occ_source)
    count=final=0
    early=True
    anchor=None
    reference=[]
    ref_coeff=None
    orbital_updates=0
    finish=False
    stock_last=False
    changes=0
    if extend:assert delta_k
    if delta_k:assert incremental and exchange
    if incremental:
        assert gradient is not None
    refine=os.getenv('QM_SCF_REFINE','')
    if refine not in ('','gradient','orbital'):raise ValueError(refine)
    verify=os.getenv('QM_SCF_VERIFY')
    inline=verify=='inline' and incremental
    adaptive=inline or (verify=='adaptive' and incremental)
    extra_step=os.getenv("QM_EXTRA_STEP")
    if extra_step:
        assert extra_step in ('3','4') and not adaptive and delta_k and refine=='orbital' and not os.getenv('QM_TERMINAL')
    prior=None
    checked=[]
    if adaptive:assert refine=='orbital' and delta_k
    coarse=None
    screen=os.getenv('QM_START_SCREEN')
    initial=None
    point_budget=os.getenv("QM_START_POINTS")
    small_weights=None
    if point_budget:
        assert point_budget in ("1e-6","1e-4","1e-3","1e-2","1e-1")
        assert incremental and not screen and start_grid is None and os.getenv("QM_AO_CACHE")=="single"
        from speed.start_points import score,compact
    if screen:
        assert start_grid is None and incremental and os.getenv("QM_AO_CACHE")=="single"
        if screen not in ('1e-6','1e-5','1e-4'):raise ValueError(screen)
    warm=os.getenv("QM_WARM_GRID") if delta_k else None
    if warm:
        assert warm in ('1','2') and start_grid is None and not screen and not point_budget
        start_grid=int(warm)
    if start_grid is not None:
        from gpu4pyscf.dft.gen_grid import Grids
        assert start_grid in (0,1,2) and mf.grids.level==3 and gradient is not None
        coarse=Grids(mf.mol)
        coarse.level=start_grid
        coarse.prune=mf.grids.prune
        if warm:
            # Only the initial density iterations use this quadrature.
            # The anchor, all refinements and both responses use mf.grids.
            coarse.build(sort_grids=False)
            from speed.spatial_order import partition
            from speed.local_grid import reorder
            from gpu4pyscf.dft.numint import MIN_BLK_SIZE
            reorder(coarse,partition(coarse.coords,cp.asarray(mf.mol.atom_coords()),MIN_BLK_SIZE,'square'))
            print('provisional grid',start_grid,len(coarse.weights),len(mf.grids.weights),flush=True)
        else:coarse.build()
    terminal=os.getenv('QM_TERMINAL')
    if terminal:
        assert terminal in ('probe','grid','exchange','check') and not adaptive and refine=='orbital'
    projected=[]
    overlap=None
    callback=mf.callback
    def monitor(env):
        nonlocal early,finish,coarse,final,stock_last,prior
        if terminal:
            nonlocal overlap
            overlap=env['s1e']
            if projected:
                p=projected.pop()
                converged=(abs(float(env['e_tot']-env['last_hf_e']))<env['conv_tol']
                           and float(env['norm_gorb'])<env['conv_tol_grad'])
                if not converged:
                    # Complete the virtual block before the next DIIS step.
                    dm=mf.make_rdm1(env['mo_coeff'],env['mo_occ'])
                    full=stock(mf.mol,mf.grids,mf.xc,dm)[2]
                    env['vhf'][:]+=full-p
                print('terminal GGA accepted',converged,flush=True)
        if os.getenv("QM_LATE_TRACE") and not early:
            print("late step",final,int(stock_last),float(env["e_tot"]-env["last_hf_e"]),float(env["norm_gorb"]),flush=True)
        if terminal in ('exchange','check'):
            prior=(env["h1e"],float(env["e_tot"]),env["conv_tol"],env["conv_tol_grad"])
        if inline:prior=(env["h1e"],float(env["e_tot"]),env["conv_tol"],env["conv_tol_grad"])
        if coarse is not None and not warm and (env['cycle']>=5 or float(env['norm_gorb'])<0.015):
            print('startup grid switch',start_grid,env['cycle']+1,float(env['norm_gorb']))
            coarse=None
        if incremental:
            if adaptive and not early and not finish and final>=2:
                tol=env['conv_tol']
                gt=env['conv_tol_grad']
                de=abs(float(env['e_tot']-env['last_hf_e']))
                grad=float(env['norm_gorb'])
                if inline:
                    finish=final>=5 or (grad<2*gt and de<6*tol)
                elif de<tol and grad<gt:
                    # SCF is about to exit. Rebuild on the identical density
                    # while the cached grid is live. No DIIS extrapolation.
                    finish=True
                    dm=mf.make_rdm1(env['mo_coeff'],env['mo_occ'])
                    pot=mf.get_veff(mf.mol,dm)
                    final-=1  # additional check, not a separate SCF cycle
                    f=mf.get_fock(env['h1e'],env['s1e'],pot,dm)
                    energy=float(mf.energy_tot(dm,env['h1e'],pot))
                    g=float(cp.linalg.norm(mf.get_grad(env['mo_coeff'],env['mo_occ'],f)))
                    err=abs(energy-float(env['e_tot']))
                    step=abs(energy-float(env['last_hf_e']))
                    assert stock_last
                    stock_last=err<tol and step<tol and g<gt
                    if stock_last:checked.append(energy)
                    print('same density verification',err,step,g,stock_last,flush=True)
                else:
                    finish=final>=5 or (grad<2*gt and de<5*tol)
            elif refine and not adaptive:
                # Only the working precision is selected here. The accepted
                # density still requires the normal full SCF potential.
                defer = (extra_step and final in (2,3) and not finish and
                         float(env['norm_gorb'])>=(1.5 if final==2 else int(extra_step))*env['conv_tol_grad'])
                if defer and (final==3 or float(env['norm_gorb'])<=2*env['conv_tol_grad']):
                    print('extra orbital refinement',float(env['norm_gorb']),flush=True)
                finish=finish or (not early and final>=2 and not defer and (
                    float(env['norm_gorb'])<=2*env['conv_tol_grad'] or final>=3))
            elif adaptive:pass
            elif extend:
                # Switch permanently to the stock operator as convergence nears.
                finish=finish or (not early and final>=2 and
                        (float(env['norm_gorb'])<3.5e-5 or final>=4))
            else:finish=not early and final>=2
        if callable(callback):callback(env)
        if env['cycle']+1>=limit or float(env['norm_gorb'])<=gradient:
            early=False
    def nr(mol,grids,xc,dm,*args,**kw):
        nonlocal small_weights,initial,count,final,anchor,stock_last,changes,ref_coeff,orbital_updates
        opt=ni.gdftopt
        if gradient is not None and opt is None and hasattr(dm,'mo_coeff'):
            ni.build(mol,grids.coords)
            opt=ni.gdftopt
        if opt is None or not hasattr(dm,'mo_coeff') or (not early and not incremental) or finish or (gradient is None and count>=limit):
            reference.clear()
            stock_last=True
            final+=1
            if terminal in ("probe","grid") and finish and overlap is not None and hasattr(dm,'mo_coeff'):
                need=32*len(grids.weights)*(mol.nelectron//2)
                free=cp.cuda.runtime.memGetInfo()[0]+cp.get_default_memory_pool().free_bytes()
                if need<1<<30 and free>need+(3<<30):
                    from speed.terminal import action
                    from cpks_gpu import now
                    if terminal=='probe':t=now()
                    result=action(mf,dm,overlap,saved_occ,occ_source)
                    if terminal=='probe':
                        t1=now()
                        ref=stock(mol,grids,xc,dm,*args,**kw)
                        t2=now()
                        c=dm.mo_coeff[:,dm.mo_occ>0]
                        err=float(abs((result[2]-ref[2])@c).max())
                        diff=abs(float(result[1]-ref[1]))
                        print('terminal probe',diff,err,t1-t,t2-t1,flush=True)
                        assert diff<1e-10 and err<1e-9
                        return ref
                    projected.append(result[2].copy())
                    return result
            if os.getenv('QM_SCF_GRID') in ('probe','probe68','probe60','anchor_probe','select60') and finish:
                from speed.scf_product import GridAO
                loop=ni.block_loop
                def wrapped(*a,**k):
                    for ao,idx,w,c in loop(*a,**k):
                        yield ao.view(GridAO),idx,w,c
                ni.block_loop=wrapped
                try:
                    final_mo=os.getenv('QM_FINAL_MO') if delta_k else None
                    if final_mo:
                        from gpu4pyscf.dft import numint
                        from speed.grid_transfer import final_density
                        from pyscf.lib import temporary_env
                        evaluate=final_density(numint._eval_rho2,int(final_mo[:2]),final_mo.endswith('check'))
                        with temporary_env(numint,_eval_rho2=evaluate):
                            return stock(mol,grids,xc,dm,*args,**kw)
                    return stock(mol,grids,xc,dm,*args,**kw)
                finally:ni.block_loop=loop
            return stock(mol,grids,xc,dm,*args,**kw)
        stock_last=False
        if early:
            final=0
            count+=1
        else:
            final+=1
        if early and coarse is not None:
            grids=coarse
        if early and screen:
            if initial is None:
                # Only cache a relaxed mask on a separate grid object. The
                # worker owns a single GPU and runs one SCF at a time.
                from gpu4pyscf.dft import numint
                from pyscf.lib import temporary_env
                import copy
                initial=copy.copy(grids)
                initial._non0ao_idx=None
                with temporary_env(numint,AO_THRESHOLD=float(screen)):
                    initial._non0ao_idx=initial._build_non0ao_idx_cache(opt)
                print("startup screening",screen,len(initial._non0ao_idx[0][0]),flush=True)
            grids=initial
        elif initial is not None:
            assert grids is not initial and grids._non0ao_idx is not initial._non0ao_idx
            initial=None
        precision=cp.float32 if early else cp.float64
        sm=opt._sorted_mol
        n=sm.nao
        mask=dm.mo_occ>0
        coeff=opt.sort_orbitals(dm.mo_coeff[:,mask]*cp.sqrt(dm.mo_occ[mask]),axis=[0]).astype(precision,copy=False)
        opts={"_startup32":True} if early and os.getenv("QM_AO_CACHE")=="single" else {}
        def blocks():
            return ni.block_loop(sm,grids,n,1,max_memory=None,grid_range=(0,len(grids.weights)),**opts)
        rho=[]
        shift=None
        store=False
        if refine=='orbital' and not early:
            if anchor is None:
                required=32*len(grids.weights)*coeff.shape[1]
                free=cp.cuda.runtime.memGetInfo()[0]+cp.get_default_memory_pool().free_bytes()
                store=required<(1<<30) and free>required+(3<<30)
                if store:ref_coeff=coeff
            elif reference:
                from speed.exchange_delta import factors
                update=factors(ref_coeff,coeff)
                if update is not None:
                    shift=update[:,:coeff.shape[1]]
                    orbital_updates+=1
        if shift is not None and os.getenv('QM_AO_DUAL')=='delta':
            opts['_delta32']=True
        mo_mode=os.getenv('QM_ANCHOR_MO') if delta_k and not early and anchor is None else None
        width = int(os.getenv('QM_START_ALIGN','1')) if early else 1
        assert width in (1,4,8,16)
        padding = -coeff.shape[1] % width
        if padding:
            padded = cp.zeros((len(coeff),coeff.shape[1]+padding),dtype=coeff.dtype)
            padded[:,:coeff.shape[1]] = coeff
            coeff = padded
        for block,(ao,idx,w,_) in enumerate(blocks()):
            if shift is not None:
                dm0=ao.astype(cp.float32).transpose(0,2,1)@shift[idx]
                mo=reference[block]+dm0
            else:
                if mo_mode and ao.shape[2]==4096 and (mo_mode!='probe' or block%9==1):
                    from speed.anchor import orbitals as anchor_orbitals
                    mo=anchor_orbitals(ao,coeff[idx],mo_mode)
                else:
                    mo=ao.astype(precision,copy=False).transpose(0,2,1)@coeff[idx]
                if store:reference.append(mo)
            rho.append(density(mo) if fuse else cp.sum(mo*mo[0],axis=-1))
        rho=cp.hstack(rho).astype(cp.float64)
        rho[1:]*=2
        exc,v=ni.eval_xc_eff(xc,rho,deriv=1,xctype='GGA',spin=0)[:2]
        weights=small_weights if early and small_weights is not None else grids.weights
        den=rho[0]*weights
        wv=(v*weights).astype(precision,copy=False)
        wv[0]*=.5
        # After startup keep the density and XC derivative in FP64.
        # Subtract the anchor before casting the small change in weights.
        delta=not early and anchor is not None
        if delta:
            wv=(wv-anchor[0]).astype(cp.float32)
            changes+=1
        if fuse or direct:wv=cp.ascontiguousarray(wv)
        a=0
        scores=[] if point_budget and early and count==1 else None
        mat=cp.zeros((n,n))
        for ao,idx,w,_ in blocks():
            b=a+len(w)
            if direct=="all" and delta and ao.dtype==cp.float64:
                ao=cp.ascontiguousarray(ao)
                x=(ao[0].astype(cp.float32),)
                aw=weighted_delta(ao,wv,a)
            elif fuse or direct=="all" or (direct and not early and not delta):
                x=cp.ascontiguousarray(ao,dtype=wv.dtype)
                aw=weighted(x,wv,a)
            elif early or delta:
                x=cp.ascontiguousarray(ao,dtype=cp.float32)
                aw=scale(x,cp.ascontiguousarray(wv[:,a:b]),len(w),x[0].size,size=x[0].size).reshape(x[0].shape)
            else:
                x=ao
                aw=(ao*wv[:,None,a:b]).sum(axis=0)
            if anchor_mode and not early and not delta:
                part=anchor_potential(x[0],aw,anchor_mode)
            elif not early and not delta and os.getenv('QM_SCF_GRID')=='select60' and x.shape[1]>=320 and x.shape[2]==4096:
                from speed.scf_product import matrix
                part=matrix(x[0],aw.T,cp.empty((len(idx),len(idx)),dtype=cp.float64))
            elif early and start_tensor and count<=start_tensor:
                part=tensor_potential(x[0],aw)
            else:part=(x[0]@aw.T).astype(cp.float64)
            if scores is not None:scores.append(score(x[0],aw))
            add_sparse(mat,part,idx)
            a=b
        if scores is not None:
            small_weights=compact(getattr(ni.block_loop,"start_cache",None),scores,float(point_budget))
        mat=opt.unsort_orbitals(mat,axis=[0,1])
        transpose_sum(mat)
        if delta:
            mat+=anchor[1]
        elif not early:
            anchor=(wv,mat.copy())
        return float(den.sum()),float(den@exc.reshape(-1)),mat
    if gradient is not None:mf.callback=monitor
    reuse=os.getenv('QM_GRID_REUSE')
    if reuse:
        if reuse not in ('rho','all'):raise ValueError(reuse)
        last=[]
        original=ni.eval_xc_eff
        overridden='eval_xc_eff' in vars(ni)
        def capture(code,rho,*a,**kw):
            if finish and kw.get('deriv')==1 and kw.get('xctype')=='GGA':
                last[:]=[rho]
            return original(code,rho,*a,**kw)
        ni.eval_xc_eff=capture
    if inline:
        override='get_veff' in vars(mf)
        original_veff=mf.get_veff
        def potential(mol,dm,*args,**kw):
            nonlocal finish,final
            pot=original_veff(mol,dm,*args,**kw)
            if not early and not finish and final>=2 and prior is not None:
                h,e,tol,gt=prior
                delta=abs(float(mf.energy_tot(dm,h,pot))-e)
                if delta<tol and float(cp.linalg.norm(mf.get_grad(dm.mo_coeff,dm.mo_occ,h+pot)))<gt:
                    # Let the unmodified SCF loop test the full potential.
                    finish=True
                    pot=original_veff(mol,dm)
                    final-=1
                    assert stock_last
                    print('inline full potential',delta,flush=True)
            return pot
        mf.get_veff=potential
    if terminal in ('exchange','check'):
        override='get_veff' in vars(mf)
        original_veff=mf.get_veff
        def projected_exchange(mol,dm,*args,**kw):
            if not finish or prior is None or not hasattr(dm,'mo_coeff'):
                return original_veff(mol,dm,*args,**kw)
            from speed.terminal import exchange
            c=dm.mo_coeff[:,dm.mo_occ>0]
            from pyscf.lib import temporary_env
            exact_xc=[]
            def remember(*a,**k):
                n,e,v=nr(*a,**k)
                exact_xc.append((n,e,v.copy()))
                return n,e,v
            with exchange(mf,c,overlap,terminal=='check'),temporary_env(ni,nr_rks=remember):
                pot=original_veff(mol,dm,*args,**kw)
            if terminal=='check':return pot
            h,e,tol,gt=prior
            delta=abs(float(mf.energy_tot(dm,h,pot))-e)
            grad=float(cp.linalg.norm(mf.get_grad(dm.mo_coeff,dm.mo_occ,h+pot)))
            if delta<tol and grad<gt:
                print('terminal K accepted',delta,grad,flush=True)
                return pot
            # Restore the complete Fock matrix before the next extrapolation.
            print('terminal K retry',delta,grad,flush=True)
            assert len(exact_xc)==1
            with temporary_env(ni,nr_rks=lambda *a,**kw:exact_xc.pop()):
                return original_veff(mol,dm,*args,**kw)
        mf.get_veff=projected_exchange
    spectrum=None
    ni.nr_rks=nr
    try:
        if exchange:
            from speed.scf_warm import trial
            from contextlib import nullcontext
            context=nullcontext()
            method=os.getenv('QM_SUBSPACE')
            if method and delta_k:
                from speed.subspace import enable
                assert delta_k and not adaptive and refine=='orbital'
                context=enable(mf,lambda:not finish,method)
            diis=nullcontext()
            if os.getenv("QM_OCC_DIIS"):
                from speed.occupied_diis import enable as enable_diis
                diis=enable_diis(mf,os.environ["QM_OCC_DIIS"])
            atomic=nullcontext()
            if delta_k and os.getenv("QM_ATOMIC"):
                from speed.atomic_guess import reuse as reuse_guess
                atomic=reuse_guess(mf)
            with context as spectrum,diis,atomic:
                print("exchange",trial(mf,limit,finish=(lambda:finish) if delta_k else None,active=(lambda:early) if gradient is not None else None))
        else:
            kernel(mf)
    finally:
        if reuse:
            if overridden:ni.eval_xc_eff=original
            else:del ni.eval_xc_eff
        if inline or terminal in ('exchange','check'):
            if override:mf.get_veff=original_veff
            else:del mf.get_veff
        del ni.nr_rks
        if gradient is not None:mf.callback=callback
    if checked and mf.converged and stock_last:
        mf.e_tot=checked[-1]
    if refine=='orbital':print("orbital updates",orbital_updates)
    if incremental:
        print("XC updates, stock final",changes,stock_last)
    if not mf.converged or final<3 or (incremental and not stock_last) or (spectrum and not spectrum["canonical"]):
        mf.kernel(dm0=mf.make_rdm1() if mf.converged else None)
        if refine:
            print('stock restart',mf.converged,mf.cycles,flush=True)
            if mf.converged and os.getenv('QM_SCF_AUDIT')=='1':
                dm=mf.make_rdm1()
                h=mf.get_hcore()
                pot=mf.get_veff(mf.mol,dm)
                fock=mf.get_fock(h,mf.get_ovlp(),pot,dm)
                grad=float(cp.linalg.norm(mf.get_grad(mf.mo_coeff,mf.mo_occ,fock)))
                diff=abs(float(mf.energy_tot(dm,h,pot))-float(mf.e_tot))
                print('stock restart check',diff,grad,flush=True)
                assert diff<mf.conv_tol and grad<mf.conv_tol**.5
    elif reuse and last and stock_last:
        if saved_occ and occ_source and cp.array_equal(occ_source[0],mf.mo_coeff) and cp.array_equal(occ_source[1],mf.mo_occ):
            vars(mf)['_response_occupied']=(saved_occ,mf.mo_coeff,mf.mo_occ,mf.grids.coords,mf.grids.weights)
        vars(mf)['_response_density']=(last[0],mf.mo_coeff,mf.mo_occ,mf.grids.coords,mf.grids.weights)
    return count,final
