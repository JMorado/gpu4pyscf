"""Factor the virtual grid into screened AO values and MO coefficients."""
import os
from speed.fp64_engine import response_product as product
from types import SimpleNamespace
from cpks_gpu import cp,orbitals,DF
from speed.fp64_engine import response_cap,reverse_size
from speed.warp_grid import Warp
from speed.occ_df import Stream
from speed.adaptive import Adaptive, HostGrid

class Factors:
    def __init__(self,ao,coeff):
        self.ao=ao
        self.coeff=coeff
    def apply(self,x):
        b=self.coeff@x
        if (os.getenv("QM_NARROW") and not getattr(self,"bounded",False) and len(self.ao)==16384 and response_cap==36
                and self.ao.shape[1]>=64 and b.shape[1]>=64
                and (self.ao.shape[1]<224 or b.shape[1]<96)):
            from speed import fp64_engine as fe
            bits=int(os.environ["QM_NARROW"])
            if bits not in (36,48):raise ValueError(bits)
            out=cp.empty((len(self.ao),b.shape[1]),dtype=cp.float64)
            with fe.fixed_precision(bits):fe._engine.run(self.ao,b,out)
            return out
        return product(self.ao,b)
    def adjoint(self,z):
        if (os.getenv("QM_REVERSE")=="fixed60" and len(self.ao)==16384
                and self.ao.shape[1]*z.shape[1]>=reverse_size and z.flags.c_contiguous):
            from speed.minimum import wide_adjoint
            return wide_adjoint(self,z,response_cap or 60)
        if response_cap==36 and os.getenv("QM_DIGIT_GRID")=="5":
            from speed.digit_product import eligible,project
            if eligible(self,z):return project(self,z)
        if (os.getenv('QM_REVERSE')=='cutlass'  and len(self.ao)==16384
                and self.ao.shape[1]*z.shape[1]<72000 and z.flags.c_contiguous):
            from speed.cutlass_backend import reverse
            return self.coeff.T@reverse(self.ao,z)
        return self.coeff.T@(self.ao.T@z)

class AOGrid:
    def __init__(self,mf,C,V,fx):
        ni=mf._numint
        opt=ni.gdftopt
        sm=opt._sorted_mol
        coeff=opt.sort_orbitals(cp.hstack((C,V)),axis=[0])
        self.blocks=[]
        # Reserve space for both FP32 DF caches and the nonlinear products.
        free=cp.cuda.runtime.memGetInfo()[0]+cp.get_default_memory_pool().free_bytes()
        from speed.grid_transfer import consume,iterate
        cached=consume(mf,sm)
        from speed.grid_transfer import take_occupied
        saved=take_occupied(mf,cached,C)
        if cached:
            print('reused SCF blocks',len(cached))
            free+=sum(x.nbytes for block in cached for x in block)
        estimate=4*len(mf.grids.weights)*len(C)*12+2*mf.with_df.naux*len(C)**2*5
        self.offload=estimate+(5<<30)>free
        self.host=[]
        self.single=[]
        pos=0
        source=iterate(cached) if cached else ni.block_loop(sm,mf.grids,sm.nao,1)
        for ao,idx,w,_ in source:
            # block_loop can reuse its storage. Persist the transposed copy.
            a=ao.transpose(0,2,1).copy(order='C').reshape(4*len(w),-1)
            cv=coeff[idx]
            if saved:
                occ=saved.pop()
                if os.getenv("QM_OCC_REUSE")=="audit":
                    cp.testing.assert_allclose(occ,(a@cv[:,:C.shape[1]]).reshape(4,len(w),-1),rtol=1e-11,atol=1e-12)
            else:occ=(a@cv[:,:C.shape[1]]).reshape(4,len(w),-1)
            fac=Factors(a,cp.ascontiguousarray(cv[:,C.shape[1]:]))
            fw=fx[:,:,pos:pos+len(w)]*w
            if self.offload:
                self.host.append((occ.get(),(Factors,a.get(),fac.coeff),fw))
            else:
                self.blocks.append((occ,fac,fw))
            # Only the inner Krylov iterations use the materialized FP32 matrix.
            vir32=a.astype('f')@fac.coeff.astype('f')
            self.single.append((occ.astype('f'),vir32,fw))
            pos+=len(w)
        assert pos==fx.shape[-1]

class AOAction(Warp):
    def __init__(self,mf,retain=True):
        self.calls=0
        self.mf=mf
        C,V=orbitals(mf)
        self.C,self.V=C.astype('f'),V.astype('f')
        ni=mf._numint
        w,alpha,hyb=ni.rsh_and_hybrid_coeff(mf.xc,0)
        from speed.grid_transfer import kernel
        self.xc_kernel=kernel(mf)
        g=getattr(self,'grid_class',AOGrid)(mf,C,V,self.xc_kernel[2])
        self.grid=SimpleNamespace(blocks=g.single)
        if g.offload:
            # The host-grid path needs room for the streamed exchange workspace.
            vars(mf).pop("_scf_projections",None)
            cp.get_default_memory_pool().free_all_blocks()
            if os.getenv("QM_GC")=="layered":
                cp.cuda.get_current_stream().synchronize()
                rt=cp.cuda.runtime
                rt.memPoolTrimTo(rt.deviceGetDefaultMemPool(rt.getDevice()),0)
            g=HostGrid(g)
            print('AO grid on host')
        free=cp.cuda.runtime.memGetInfo()[0]+cp.get_default_memory_pool().free_bytes()
        self.streaming=isinstance(g,HostGrid) or free < (6<<30)+int(1.7*8*len(C)**2*(mf.with_df.naux*2))
        def build(obj,scale,is_j):
            if hasattr(self,'stream_pair'):
                return self.stream_pair(obj,C,V,scale,is_j)
            record=None
            if os.getenv("QM_EXCHANGE_REUSE"):
                from speed.exchange_reuse import take,Resident
                record=take(mf,obj,C,is_j)
            if self.streaming:
                d=Stream(obj,C,V,scale,is_j)
                if record is not None:d.scf_projection=record
                return d,d.single()
            d=DF(obj,C,V,scale,is_j) if record is None else Resident(obj,C,V,scale,is_j,record)
            single=SimpleNamespace(C=self.C,V=self.V,hyb=scale,j=is_j,
                blocks=[tuple(t.astype('f') if t is not None else None for t in blk) for blk in d.blocks])
            return d,single
        j,self.global_df=build(mf.with_df,hyb,True)
        with mf.with_df.range_coulomb(w,None,None) as obj:
            l,self.lr_df=build(obj,alpha-hyb,False)
        self.double=(g,j,l)
        print('AO grid streaming DF',self.streaming)

class AOSolver(Adaptive):
    action_class=AOAction

    def blocks(self,original):
        pos=0
        for occ,fac,_ in self.fast.double[0].blocks:
            stop=pos+occ.shape[1]
            yield occ,fac,self.mf.grids.weights[pos:stop]
            pos=stop
        assert pos==len(self.mf.grids.weights)
