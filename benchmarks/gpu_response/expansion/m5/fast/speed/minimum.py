from speed.cached import induced_pair,solve_screen,ScreenResponse
import numpy as np
from cpks_gpu import now,cp,tagged,orbitals,grid_blocks
from targeted import BlockRefined,solve_batch
from derivatives import cubic_fock
from lxc import deriv
from gpu4pyscf.lib.cupy_helper import tag_array
from gpu4pyscf.gto.int3c1e import int1e_grids
from refine import refined
from pyscf import dft
import os
def project(mf,op,u,points,induced=None,operators=None):
    t0=now()
    mol=mf.mol
    C,V=orbitals(mf)
    U=V@u
    dm=tagged(C,U,False)
    flat=dm.get().reshape(len(op),-1)
    def contract(h):return flat@np.asarray(h).reshape(-1,mol.nao**2).T
    if operators is None:
        operators=(op.get(),mol.intor('int1e_r',comp=3),mol.intor('int1e_rr',comp=9),mol.intor('int1e_ovlp'))
    probe,dip,quad,overlap=operators[:4]
    cross=contract(probe)
    assert abs(cross-cross.T).max()<2e-6
    labels=dict(cross=cross,energy=.5*cross.diagonal(),occupied=C.get(),first=U.get(),
                dipole=-contract(dip),second_moment=-contract(quad).reshape(-1,3,3),
                charge=-contract(overlap),coords_bohr=mol.atom_coords(),z=mol.atom_charges(),
                grid_bohr=points)
    if len(operators)==5:
        # libcint returns (point,i,j) in Fortran order. Transpose the
        # four densities instead of copying the entire potential tensor.
        rows=flat.reshape(len(op),mol.nao,mol.nao).transpose(0,2,1).reshape(len(op),-1)
        surface=operators[4].T.reshape(mol.nao**2,len(points))
        if os.getenv("QM_SURFACE")=="overlap":
            from concurrent.futures import ThreadPoolExecutor
            pool=ThreadPoolExecutor(max_workers=1)
            labels['_surface']=pool.submit(np.matmul,rows,surface)
            pool.shutdown(wait=False)
        else:labels['esp']=-(rows@surface)
    elif os.getenv("QM_SURFACE")=="gpu" and mol.nao<=722:
        ints=cp.asarray(int1e_grids(mol,cp.asarray(points)))
        assert ints.shape==(len(points),mol.nao,mol.nao)
        labels['esp']=-(dm.reshape(len(op),-1)@ints.reshape(len(points),-1).T).get()
    else:
        labels['esp']=-cp.asarray(int1e_grids(mol,cp.asarray(points),dm=dm)).get()
    return labels

def xyz3(a,b,c):
    m=len(a)
    return ((a[:,None]*b[None]).reshape(m*m,-1)@c.T).reshape(m,m,m)
def cyc(x):
    return x+x.transpose(1,2,0)+x.transpose(2,0,1)
from speed.fp64_engine import response_cap,reverse_size

def wide_adjoint(v,zboth,bits=68):
    """FP64 adjoint used by joint grid products, also timed by the exclusive profiler."""
    from speed import fp64_engine as fe
    if bits==36 and os.getenv("QM_DIGIT_GRID")=="5":
        from speed.digit_product import eligible,project
        if eligible(v,zboth):return project(v,zboth)
    with fe.fixed_precision(bits):
        tmp=cp.empty((v.ao.shape[1],zboth.shape[1]),cp.float64)
        fe._engine.run(v.ao.T,zboth,tmp)
    return v.coeff.T@tmp

def kernels(mf,C,V,u,fxc=None,engine=None,first=None):
    if first is not None:
        from speed.checked_grid import fields
        m,n,h=u.shape
        packed=u.transpose(1,0,2).reshape(n,-1)
        assert engine.direct and engine.share_grid and fxc is not None
    offset=0
    # Half of K[d1,d1] in VO, half K[d1,d1,d2] and L[d1^4]/24.
    potential=cp.zeros_like(u)
    energy=cp.zeros(len(u))
    cub=cp.zeros((len(u),)*3)
    blocks=((mo[:,:,:C.shape[1]],mo[:,:,C.shape[1]:],w) for mo,w in grid_blocks(mf,C,V))
    if engine is not None:
        blocks=engine.blocks(blocks)
        xc_values=engine.derivatives()
    direct=getattr(engine,'direct',False)
    if direct:
        from speed.direct import weighted,add_block,finish
        occ_fock=cp.zeros((len(u),u.shape[2],u.shape[2]))
        traces=cp.zeros_like(cub)
    saved=getattr(engine,'saved',None)
    share=direct and getattr(engine,'share_grid',False)
    if share:
        from speed.shared_grid import shared,traces as shared_traces
        normalization=u.swapaxes(1,2)@u
    pair_mode=os.getenv('QM_PAIR_FIELDS') if share and first is not None and len(u)==4 and os.getenv('QM_POINT_GGA')=='1' else ''
    if pair_mode:
        from speed.pair_fields import evaluate
        norm_pack=cp.ascontiguousarray(normalization.transpose(1,0,2).reshape(h,4*h))
        assert pair_mode in ('audit','reuse','kernel','both')
    for o,v,w in blocks:
        if first is not None:
            g=len(w)
            change,rho1,weight,z1=fields(o,v,fxc[:,:,offset:offset+g]*w,packed,m,h)
            p=change.reshape(4,g,m,h).transpose(2,0,1,3)
            d1,w1=rho1.transpose(2,0,1),weight.transpose(2,0,1)
        elif saved is not None:
            p,d1,w1=saved.pop(0)
        elif hasattr(v,'apply'):
            m,n,h=u.shape
            p=v.apply(u.transpose(1,0,2).reshape(n,-1)).reshape(4,len(w),m,h).transpose(2,0,1,3)
        else:
            p=v[None]@u[:,None]

        def product(x,y):
            a=cp.sum(x*y[:,:1],axis=-1)
            a[:,1:]+=cp.sum(x[:,:1]*y[:,1:],axis=-1)
            return a
        if pair_mode in ('audit','reuse','both'):
            rho=engine.exact.fx[0][:,offset:offset+len(w)]
            if pair_mode=='audit':
                orig=2*product(o[None],o[None])[0]
                cp.testing.assert_allclose(rho,orig,atol=1e-11,rtol=1e-10)
                rho=orig
        else:rho=2*product(o[None],o[None])[0]
        if saved is None and first is None:d1=4*product(p,o[None])
        if share:
            if pair_mode in ('kernel','both','audit'):
                d2,pair=evaluate(o,p,norm_pack)
                if pair_mode=='audit':
                    ref,q=shared(o,p,normalization)
                    for a,b in ((d2,ref),(pair,q)):
                        cp.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-12)
                    print('pair fields',float(abs(d2-ref).max()),float(abs(pair-q).max()),flush=True)
                    d2,pair=ref,q
            else:d2,pair=shared(o,p,normalization)
        else:
            t=o[None]@(u.swapaxes(1,2)@u)[:,None]
            d2=2*(product(p,p)-product(t,o[None]))
        if first is not None and len(u)==4 and os.getenv('QM_POINT_GGA')=='1':
            from speed.point_gga import pointwise
            fw=fxc[:,:,offset:offset+len(w)]*w
            f,de,dc=pointwise(rho,d1,d2,w,fw,xc_values[:,offset:offset+len(w)])
            energy+=de
            cub+=dc
            offset+=len(w)
        else:
            _,rs,ss,rrr,rrs,rss,sss,rrrr,rrrs,rrss,rsss,ssss=(cp.asarray(deriv(rho.get())) if engine is None else xc_values[:,offset:offset+len(w)])
            a=d1[:,0]
            g=rho[1:]
            dg=d1[:,1:]
            b=2*(dg*g).sum(1)
            c=(dg*dg).sum(1)
            cub+=xyz3(a,a,a*(rrr*w))+xyz3(b,b,b*(sss*w))
            cub+=cyc(xyz3(a,a,b*(rrs*w))+xyz3(b,b,a*(rss*w)))
            dots=cp.sum(dg[:,None]*dg[None],axis=2)
            cub+=2*cyc((dots.reshape(len(u)**2,-1)@((rs*a+ss*b)*w).T).reshape((len(u),)*3))
            vr=.5*(rrr*a*a+2*rrs*a*b+rss*b*b)+rs*c
            vs=.5*(rrs*a*a+2*rss*a*b+sss*b*b)+ss*c
            vg=2*(g*vs[:,None]+dg*(rs*a+ss*b)[:,None])
            f=cp.concatenate((vr[:,None],vg),axis=1)*w
            fourth=(rrrr*a**4+4*rrrs*a**3*b+6*rrss*a*a*b*b+4*rsss*a*b**3+ssss*b**4)/24
            fourth+=.5*c*(rrs*a*a+2*rss*a*b+sss*b*b+ss*c)
            energy+=(f*d2).sum((1,2))+(fourth*w).sum(1)
            if fxc is not None:
                fw=fxc[:,:,offset:offset+len(w)]*w
                offset+=len(w)
                add=cp.sum(fw[None]*d2[:,None],axis=2)
                energy+=.5*(add*d2).sum((1,2))
                f+=add
        if direct:
            if saved is None and first is None:w1=cp.sum(fw[None]*d1[:,None],axis=2)
            pack_trace=os.getenv('QM_TRACE_REUSE')
            if first is not None and share and pack_trace:
                from speed.shared_grid import packed_traces
                oo,kk=packed_traces(o,w1,pair,z1)
                if pack_trace=='audit':
                    ref,refk=shared_traces(o,w1,pair)
                    cp.testing.assert_allclose(oo,ref,atol=1e-12,rtol=1e-11)
                    cp.testing.assert_array_equal(kk,refk)
                    print('trace error',float(abs(oo-ref).max()),flush=True)
                    oo,kk=ref,refk
                elif pack_trace!='1':raise ValueError(pack_trace)
            else:
                oo,kk=shared_traces(o,w1,pair) if share else add_block(o,p,w1)
            occ_fock+=oo
            traces+=kk
            if share or (getattr(engine,'adaptive',False) and os.getenv('FUSE_RHS')=='1'):
                from speed.fuse_rhs import packed_rhs
                zz=packed_rhs(f,w1,o,p)
            else:
                z=weighted(f,o[None])+weighted(w1,p)
                zz=z.transpose(1,2,0,3).reshape(4*len(w),-1)
            if first is not None:
                if engine.joint=='split':
                    linear,out=v.adjoint(z1),v.adjoint(zz)
                else:
                    zboth=cp.concatenate((z1,zz),axis=1)
                    if (engine.joint=="wide68" and os.getenv("QM_REVERSE")=="fixed60"
                            and len(zboth)==16384 and zboth.shape[1]*v.ao.shape[1]>=reverse_size):
                        both=wide_adjoint(v,zboth,response_cap or 60)
                        engine.wide_blocks+=1
                    elif (engine.joint in ('wide68','wide60') and len(zboth)==4*int(os.getenv('QM_GRID_BLOCK','4096'))
                            and zboth.shape[1]*v.ao.shape[1]>=72000):
                        both=wide_adjoint(v,zboth,int(engine.joint[4:]))
                        engine.wide_blocks+=1
                    elif (engine.joint=='select' and len(zboth)==16384 and
                            zboth.shape[1]>=320 and v.ao.shape[1]*zboth.shape[1]>=125000):
                        from speed.fp64_engine import reverse,fixed_precision
                        with fixed_precision(80):
                            both=v.coeff.T@reverse(v.ao,zboth)
                        engine.wide_blocks+=1
                    elif engine.joint=='emulate':
                        from speed.fp64_engine import reverse
                        both=v.coeff.T@reverse(v.ao,zboth)
                    else:
                        both=v.adjoint(zboth)
                    linear,out=cp.split(both,2,axis=1)
                first+=linear.reshape(n,m,h).transpose(1,0,2)
            else:
                out=v.adjoint(zz) if hasattr(v,'adjoint') else v.reshape(4*len(w),-1).T@zz
            potential+=out.reshape(u.shape[1],len(u),-1).transpose(1,0,2)
            continue
        if hasattr(v,'adjoint'):
            # A native fallback has the full first-order XC Fock matrix.
            # Contract just the second-order weights on the factored grid.
            from speed.direct import weighted
            z=weighted(f,o[None]).transpose(1,2,0,3).reshape(4*len(w),-1)
            potential+=v.adjoint(z).reshape(u.shape[1],len(u),-1).transpose(1,0,2)
            continue
        potential+=v[0].T@(f[:,:,:,None]*o).sum(1)
        for j in range(1,4):
            potential+=v[j].T@(f[:,j,:,None]*o[0])
    if fxc is not None and offset!=fxc.shape[-1]:raise ValueError("Inconsistent XC grid")
    if direct:
        correction,third=finish(u,occ_fock,traces)
        return energy,potential+correction,cub/6+third
    return energy,potential,cub/6

def analytic(mf,h,u,response,F1,screen):
    if mf.xc.upper()!='HYB_GGA_XC_WB97X_D3' or mf.mol.spin:raise ValueError('closed-shell wB97X-D3 only')
    C,V=orbitals(mf)
    U=V@u
    A=u.swapaxes(1,2)@u
    contracted=getattr(response,'contracted',False)
    if not contracted:
        D2=2*(U@U.swapaxes(1,2)-C@A@C.T)
    apply=None if screen else response.fp64.apply
    if F1 is None:F1=h+apply(tagged(C,U,False))
    if hasattr(response,"exact"):
        if getattr(response.exact,'bounded',False):
            if response.exact.reduced is None:
                response.exact.first(U,True,include_xc=False,normalization=A)
            G2C,quadratic=response.exact.reduced
            response.exact.reduced=None
        elif not response.exact.bu:
            response.exact.first(U,True)
        if contracted and not getattr(response.exact,'bounded',False):
            from speed.project_second import action
            G2C,quadratic=action(response.exact,U,A)
        elif not contracted:
            G2=response.exact.second(U,A,False)
        cached=getattr(response,'precomputed',None)
        if cached is not None:
            assert cached[0] is u
            xc,k,cub=cached[1]
            response.precomputed=None
            print('joint grid',response.joint)
            if response.joint in ('select','wide68','wide60'):print('wide blocks',response.wide_blocks)
        else:
            xc,k,cub=kernels(mf,C,V,u,response.exact.fx[2],getattr(response,"engine",None))
    else:
        L=cp.concatenate([U,cp.broadcast_to(C,U.shape)],axis=2)
        R2=cp.concatenate([U,-C@A],axis=2)
        G2=response.G2 if screen else apply(tag_array(D2,factor_l=2*L,factor_r=R2))
        xc,k,cub=kernels(mf,C,V,u)
    occ=mf.mo_occ>0
    gap=mf.mo_energy[~occ,None]-mf.mo_energy[occ]
    if not contracted:
        quadratic=.5*(D2*G2).sum((1,2))
        projected=V.T@G2@C
    else:
        projected=V.T@G2C
    frozen=2*(gap*u*(u@A)).sum((1,2))+quadratic+xc
    R=projected+k+V.T@F1@U-u@(C.T@F1@C)
    u2,res=solve_screen(response,R,5) if screen else refined(mf,response,R)
    relax=2*(R*u2).sum((1,2))
    return dict(cubic=(cub+cubic_fock(cp,C,U,u,F1)).get(),quartic_diag=(frozen+relax).get(),second_residual=res,frozen=frozen.get(),relax=relax.get())

def generate(mol,probes,points,mode='verified'):
    if mol.nao>=620 and os.getenv("QM_GC")=="layered":
        import gc
        gc.collect()
        pool=cp.get_default_memory_pool()
        rt=cp.cuda.runtime
        pool.free_all_blocks()
        cp.cuda.get_current_stream().synchronize()
        rt.memPoolTrimTo(rt.deviceGetMemPool(rt.getDevice()),0)
        print("large molecule pool",pool.used_bytes(),pool.free_bytes(),rt.memGetInfo()[0],flush=True)
    restore=None
    if mode=="carry" and mol.nao<=722 and os.getenv("QM_POOL") in ("all","driver"):
        restore=cp.cuda.get_allocator()
        # GPU4PySCF installs a conditional allocator during import.
        assert os.getenv("QM_GC")=="layered"
        small=cp.get_default_memory_pool().malloc
        if os.environ["QM_POOL"]=="driver":
            # Oversized panels can be released to the stream-ordered driver
            # pool as soon as their final consumer completes.
            def allocate(size):
                return cp.cuda.malloc_async(size) if size>100*1024**2 else small(size)
            cp.cuda.set_allocator(allocate)
        else:cp.cuda.set_allocator(small)
    try:
        if os.getenv('QM_GRID_BLOCK') and mode=='carry' and mol.nao<=722:
            from speed.local_grid import block_size
            with block_size(int(os.environ['QM_GRID_BLOCK'])):
                return _generate(mol,probes,points,mode)
        return _generate(mol,probes,points,mode)
    finally:
        if restore is not None:cp.cuda.set_allocator(restore)

def _generate(mol,probes,points,mode='verified'):
    """Four-probe minimum labels. Screening uses approximate residuals."""
    # Use the bounded path above the tested size for every panel variant.
    variant=mode if mode in ('augment','shared','checked','mask','ranked','tensor','delta','seed','carry') and mol.nao<=722 else None
    if mode in ('augment','shared','checked','mask','ranked','tensor','delta','seed','carry'):mode='panel'
    if mode=='panel' and mol.nao>722:
        mode='bounded'
    if mode=='auto':
        # Largest independently tested geometry on the resident path.
        mode='bounded' if mol.nao>722 else 'overlap'
    if mode not in ('verified','reuse','packed','projected','pipeline','direct','accelerated','warp','adaptive','gradient','ao','contracted','increment','local','overlap','bounded','panel','screen','light'):raise ValueError(mode)
    screen=mode in ('screen','light')
    if mol.spin!=0 or mol.nelectron%2:raise ValueError('closed shell only')
    start=now()
    mf=dft.RKS(mol).density_fit(auxbasis='def2-universal-jkfit')
    mf.xc='HYB_GGA_XC_WB97X_D3'
    mf.grids.level=1 if mode=="light" else 3
    mf.grids.prune=dft.gen_grid.nwchem_prune
    mf.small_rho_cutoff=0
    mf.conv_tol=1e-10
    mf=mf.to_gpu()
    if mode=='panel' and os.getenv('QM_DIIS_SPACE'):
        space=int(os.environ['QM_DIIS_SPACE'])
        if space not in (5,8,12):raise ValueError('Unexpected SCF history size')
        mf.diis_space=space
    pending=None
    core=None
    if mode=='panel' and variant=='carry' and os.getenv("QM_CORE"):
        from speed.onebody import prefetch_core
        core=prefetch_core(mol,os.environ["QM_CORE"])
    if mode=='panel':
        from speed.metric import install
        install(mf)
        if variant in ('seed','carry'):
            from speed.exchange_delta import prebuild
            prebuild(mf)
            if os.environ.get('QM_GC')=='slab':
                from speed.worker_memory import reserve
                reserve(cp)
    if mode=='bounded':
        mf.with_df.use_gpu_memory=False
    if mode in ('overlap','bounded','panel'):
        from speed.onebody import prefetch
        surface=os.getenv("QM_SURFACE")
        if mode=="panel" and surface in ("cpu","symmetric","packed","overlap"):
            from speed.onebody import prefetch_surface
            pending=prefetch_surface(mol,probes,points,surface)
        else:pending=prefetch(mol,probes)
    if mode in ('local','overlap','bounded','panel'):
        from speed.local_grid import prepare
        prepare(mf)
    if mode in ('accelerated','warp','adaptive','gradient','ao','contracted','increment','local','overlap','bounded','panel'):
        from speed.xc_start import start as xc_start
        if mode in ('gradient','ao','contracted','increment','local','overlap','bounded','panel'):
            from contextlib import nullcontext
            ctx=nullcontext()
            if mode=="panel" and variant=="carry" and os.getenv("QM_NUCLEAR") in ("grouped","check"):
                if core is not None:raise ValueError("Incompatible core options")
                from speed.onebody import grouped_nuclear
                ctx=grouped_nuclear(mf,os.environ["QM_NUCLEAR"]=="check")
            if core is not None:
                from speed.onebody import use_core
                ctx=use_core(mf,core,os.environ["QM_CORE"].endswith("check"))
            with ctx:counts=xc_start(mf,limit=12,exchange=True,gradient=2e-4,delta_k=variant in ('delta','seed','carry'),incremental=mode in ('increment','local','overlap','bounded','panel'))
        else:
            counts=xc_start(mf,exchange=mode in ('warp','adaptive'))
        print('SCF early and final builds',counts)
    elif mode in ('reuse','packed','projected','pipeline','direct'):
        from speed.scf_reuse import kernel
        kernel(mf)
    else:mf.kernel()
    if mode=='panel':print('Coulomb panels',getattr(mf.with_df,'panel_used',False))
    print('cycles',mf.cycles,mf.e_tot,len(mf.grids.weights))
    if not mf.converged:raise RuntimeError('SCF did not converge')
    if mode=="bounded":
        # RecomputedGrid does not consume the resident AO or occupied caches.
        vars(mf).pop("_response_aos",None)
        vars(mf).pop("_response_occupied",None)
    a=now()
    if mode in ('reuse','packed','projected','pipeline','direct','accelerated','warp','adaptive','gradient','ao','contracted','increment','local','overlap','bounded','panel'):
        from speed.fullgrid import response_labels
        pipeline={'gradient':'adaptive','adaptive':'adaptive','ao':'ao','contracted':'contracted','increment':'contracted','local':'contracted','overlap':'contracted','bounded':'bounded','panel':'contracted','warp':'warp',
                  'accelerated':'direct','direct':'direct','pipeline':True}.get(mode,False)
        if variant:pipeline='tensor' if variant in ('delta','seed') else variant
        if mode=="panel" and os.getenv("QM_DIRECT_DF")=="response":
            for dfobj in (mf.with_df,*mf.with_df._rsh_df.values()):
                dfobj._response_phase=True
        results=response_labels(mf,probes,points,packed=mode!='reuse',
                                projected=mode=='projected',pipeline=pipeline,
                                audit=os.getenv('AUDIT_REUSE')=='1',operators=pending.result() if pending else None)
        if os.getenv('QM_REVERSE')=='cutlass':
            from speed import cutlass_backend
            print('CUTLASS calls',cutlass_backend.calls)
            cutlass_backend.calls=0
        setup,solve,project_time,last=results['times']
        results.update(times=np.array([a-start,setup+solve,project_time,last]),probes_bohr=probes,charge_mol=mol.charge,xc=mf.xc,basis=mol.basis,solver=variant or mode,verified=True,grid_level=mf.grids.level,scf_energy=float(mf.e_tot))
        return results
    op=cp.asarray(-mol.intor('int1e_grids',grids=probes))
    response=ScreenResponse(mf) if screen and mol.nao>520 else BlockRefined(mf)
    C,V=orbitals(mf)
    b=V.T@op@C
    from refine import refined
    if screen:
        u,residual=solve_screen(response,b,9)
        response.F,response.G2=induced_pair(response,u)
    else:u,residual=refined(mf,response,b)
    end=now()
    results=project(mf,op,u,points,getattr(response,'F',None))
    results.update(residual=residual,probes_bohr=probes,charge_mol=mol.charge,xc=mf.xc,basis=mol.basis,solver=mode,verified=not screen,grid_level=mf.grids.level,scf_energy=float(mf.e_tot))
    t=now()
    results.update(analytic(mf,op,u,response,op+response.F,screen))
    results['times']=np.array([a-start,end-a,t-end,now()-t])
    print('SCF, response, labels, quartic',results['times'])
    return results
