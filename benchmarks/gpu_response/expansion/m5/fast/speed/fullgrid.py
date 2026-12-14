"""Benchmark and optionally audit the two response solves on a fixed SCF state."""
import os
import numpy as np
from cpks_gpu import now,cp,tagged,orbitals
from targeted import BlockRefined
from speed.minimum import project,analytic
from speed.exact_jk import Reuse

def response_labels(mf,probes,points,optimized=True,audit=False,packed=False,projected=False,pipeline=False,operators=None):
    t=now()
    h=cp.asarray(operators[0] if operators is not None else -mf.mol.intor('int1e_grids',grids=probes))
    if pipeline=='bounded':
        from speed.bounded import BoundedSolver
        solver=BoundedSolver(mf)
    elif pipeline=='tfgrid':
        from speed.tf_grid import TensorSolver
        solver=TensorSolver(mf)
        solver.contracted=True
    elif pipeline in ('ao','contracted','recycle','minres','augment','fresh','shared','checked','predict','coul','split','mask','ranked','tensor','resident','carry'):
        from speed.ao_grid import AOSolver
        if pipeline in ('tensor','resident','carry'):
            from speed.tf_grid import TensorSolver
            solver=TensorSolver(mf)
            if pipeline=='carry' and solver.fast.streaming:
                for df in solver.fast.double[1:]:
                    df.occupied_cache={}
            if pipeline=='carry' or (pipeline=='resident' and not solver.fast.streaming):
                solver.exact.resident=solver.fast.double[1:]
        else:solver=AOSolver(mf)
        solver.contracted=pipeline!='ao'
        solver.recycle=pipeline if pipeline in ('recycle','minres','augment','fresh') else False
        if pipeline in ('checked','predict','coul','split','mask','ranked','tensor','resident','carry'):
            from speed.checked_grid import grid
            solver.grid_fn=grid
            if pipeline=='predict':solver.preliminary=solver.fast
            if pipeline in ('split','mask','ranked','tensor','resident','carry'):
                from speed.predict import split
                solver.preliminary=lambda v:split(solver,v,pipeline=='mask',pipeline in ('ranked','tensor','resident','carry'))
            if pipeline=='coul' and not solver.fast.streaming:
                from speed.predict import interim
                solver.preliminary=lambda v:interim(solver,v)
        if pipeline in ('shared','checked','predict','coul','split','mask','ranked','tensor','resident','carry'):
            solver.recycle='augment'
            solver.share_grid=True
            if pipeline=='carry':
                solver.joint=os.getenv('QM_JOINT','')
                solver.wide_blocks=0
                if solver.joint not in ('','split','wide','emulate','select','wide68','wide60'):raise ValueError(solver.joint)
    elif pipeline=='adaptive':
        from speed.adaptive import Adaptive
        solver=Adaptive(mf)
    elif pipeline in ('direct','warp'):
        from speed.direct import Direct
        solver=Direct(mf,warp=pipeline=="warp")
    elif pipeline:
        from speed.pipeline import Pipeline
        solver=Pipeline(mf)
    else:
        solver=Reuse(mf,packed,projected) if optimized else BlockRefined(mf)
    C,V=orbitals(mf)
    b=V.T@h@C
    data=[]
    if audit:
        run=solver.solve
        def capture(rhs):
            val,res=run(rhs)
            data.append((rhs,val))
            return val,res
        solver.solve=capture
    a=now()
    u,res=solver.solve(b)
    first_calls=solver.fast.calls
    F1=h+solver.F
    btime=now()
    result=project(mf,h,u,points,operators=operators)
    c=now()
    result.update(analytic(mf,h,u,solver,F1,False))
    if '_surface' in result:result['esp']=-result.pop('_surface').result()
    end=now()
    result["fp64_cache"]=solver.fast.double is not None
    result.update(residual=res,times=np.array([a-t,btime-a,c-btime,end-c]))
    if audit:
        if operators is not None and len(operators)==5:
            from gpu4pyscf.gto.int3c1e import int1e_grids
            density=tagged(C,cp.asarray(result['first']),False)
            reference=-cp.asarray(int1e_grids(mf.mol,cp.asarray(points),dm=density)).get()
            err=float(np.max(abs(result['esp']-reference)))
            print('surface check',err,flush=True)
            assert reference.shape==result['esp'].shape and err<1e-10
            result['esp_error']=err
            del density
        print("matvecs",first_calls,solver.fast.calls-first_calls)
        result["matvecs"]=np.array([first_calls,solver.fast.calls-first_calls])
        if pipeline=="bounded":
            solver.fast.grid.blocks.clear()
            solver.fast.double[0].single.clear()
            solver.fast.global_df.cache=None
            solver.fast.lr_df.cache=None
            cp.get_default_memory_pool().free_all_blocks()
        stock=mf.gen_response(hermi=1)
        residuals=[]
        for rhs,val in data:
            f=stock(tagged(C,V@val,False))
            residuals.append(float(cp.max(cp.abs(rhs+solver.gap*val+V.T@f@C))))
        print('independent',residuals)
        result['independent']=np.array(residuals)
        assert len(residuals)==2 and max(residuals)<1.e-7
        if os.getenv("QM_SPATIAL","gpu")!="gpu" or os.getenv("QM_GRID_BLOCK"):
            from speed.spatial_order import audit_original
            del stock,f
            from speed.local_grid import block_size
            gap=solver.gap
            if os.getenv("QM_NATIVE_DF_AUDIT")=="1" or os.getenv("QM_METRIC") in ("both48","both40","both56"):
                # Release the response workspace before allocating an independent DF.
                import gc
                del solver,run
                gc.collect()
                cp.get_default_memory_pool().free_all_blocks()
            with block_size(4096):result["original_order"]=audit_original(mf,C,V,gap,data)
    return result
