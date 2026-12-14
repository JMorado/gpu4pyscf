"""Apply the FP64 Coulomb metric in panels, skipping structural zeros."""
from speed.fp64_engine import enabled,product,long_range,fixed_precision
import os
import numpy as np
from cpks_gpu import cp
from gpu4pyscf.df import df
from cupy_backends.cuda.libs import cublas
ONE,ZERO=np.array(1.,dtype='d'),np.array(0.,dtype='d')

def panels(c,width=128):
    # A row participates iff it has a nonzero element before the panel end.
    nz=c.get()!=0
    first=np.where(nz.any(axis=1),nz.argmax(axis=1),c.shape[1])
    order=np.argsort(first,kind='stable')
    first=first[order]
    perm=cp.asarray(order,dtype=cp.int32)
    coeff=cp.ascontiguousarray(c[perm])
    chunks=[]
    for left in range(0,c.shape[1],width):
        right=min(left+width,c.shape[1])
        k=int(np.searchsorted(first,right))
        k=min(len(first),(k+15)//16*16)
        chunks.append((left,right,k,cp.ascontiguousarray(coeff[:k,left:right])))
    return perm,chunks

def transform(raw,out,plan):
    perm,chunks=plan
    a=cp.ascontiguousarray(raw[:,perm])
    assert a.dtype==out.dtype==cp.float64 and out.flags.c_contiguous
    handle=cp.cuda.device.get_cublas_handle()
    for left,right,k,c in chunks:
        if k==0:
            out[:,left:right]=0
            continue
        # Column-major BLAS computes C_panel.T @ A_prefix.T. Leading
        # dimensions avoid repacking A or allocating panel outputs.
        if enabled and k>=224 and right-left>=96:
            product(a[:,:k],c,out[:,left:right])
            continue
        cublas.dgemm(handle,0,0,right-left,len(a),k,ONE.ctypes.data,
                     c.data.ptr,right-left,a.data.ptr,a.shape[1],ZERO.ctypes.data,
                     out.data.ptr+left*8,out.shape[1])

class PanelDF(df.DF):
    def loop(self,blksize=None,unpack=True,*,startup=False):
        mode=os.getenv("QM_DIRECT_DF")
        if (unpack and mode in ("all","check","warm","response","flat") and
            (mode!="warm" or startup) and
            (mode!="response" or getattr(self,"_response_phase",False)) and
            self._cderi is not None and isinstance(self._cderi[0],cp.ndarray)
            and self._cderi[0].strides[0]==8 and df.multi_gpu.num_devices==1):
            from speed.direct_df import loop
            return loop(self,blksize,cp.float32 if startup else cp.float64,mode=="check")
        return super().loop(blksize=blksize,unpack=unpack)

    def build(self,*,direct_scf_tol=None,omega=None,lr_factor=None,sr_factor=None,build_cderi=True):
        params=dict(direct_scf_tol=direct_scf_tol,omega=omega,lr_factor=lr_factor,sr_factor=sr_factor)
        if (not build_cderi or self.use_gpu_memory is False or (omega and not long_range) or
            lr_factor is not None or sr_factor is not None or df.multi_gpu.num_devices!=1):
            return super().build(build_cderi=build_cderi,**params)
        from speed.df_screen import screen
        with screen(os.getenv("QM_DF_SCREEN")):
            self._prepare_panel(params,omega)
        return self._finish_panel(params,omega)

    def _prepare_panel(self,params,omega):
        shared=vars(self).pop('_shared_setup',None)
        if shared is None:
            super().build(build_cderi=False,**params)
        else:
            source=shared
            assert omega>0 and self.mol is source.mol and self.auxmol is source.auxmol
            self.nao,self.naux=source.nao,source.naux
            # Sorting is geometry-specific. The Schwarz masks depend on omega.
            def sorted_copy(basis):
                result=object.__new__(type(basis))
                vars(result).update(vars(basis))
                result._env=basis._env.copy()
                result.omega=omega
                return result
            self.intopt=df.int3c2e_bdiv.Int3c2eOpt(
                sorted_copy(source.intopt.mol),sorted_copy(source.intopt.auxmol)).build()
            print('shared DF basis',self.nao,self.naux,flush=True)
    def _finish_panel(self,params,omega):
        opt=self.intopt
        if np.any(cp.asnumpy(opt.mol.recontract_bas)[:,df.int3c2e_bdiv.NCTR_OF]!=1):
            return super().build(**params)
        free=df.get_avail_mem(exclude_memory_pool=True)
        dim=opt.auxmol.nao
        batch=max(1,int(free*.14)//(8*dim))
        evaluate,sort,offsets,_=opt.int3c2e_evaluator(ao_pair_batch_size=batch,reorder_aux=True,omega=omega)
        batched=os.getenv("QM_DF_SCREEN")=="batch"
        if batched:
            from speed.df_indices import addresses,two_center
            addr,diag=addresses(opt)
        else:addr,diag=opt.pair_and_diag_indices()
        if len(addr)*dim*8>free*.5:
            return super().build(**params)
        from contextlib import nullcontext
        with two_center() if batched else nullcontext():
            c,tag=df._decompose_j2c(opt.auxmol,sort,omega,None,None)
        mode=os.getenv('QM_METRIC','original')
        dual=mode in ('both40','both48','both56','dual64','dual68','dual72')
        if not dual and mode not in ('original','batch','fixed80','fixed96'):raise ValueError(mode)
        blocked=mode!='original' and long_range
        plan=panels(c,384 if blocked else 128) if tag=='cd' and not omega else None
        bits=int(mode[5:]) if blocked and plan and mode.startswith('fixed') else 0
        if dual and blocked:
            bits=int(mode[4:]) if omega or mode.startswith('both') else 68
        if blocked:print('metric blocks',tag,bits,flush=True)
        out=cp.empty((len(addr),c.shape[1]))
        for i,(l,r) in enumerate(zip(offsets[:-1],offsets[1:])):
            raw=evaluate(i)
            step=16384 if blocked else len(raw)
            with fixed_precision(bits):
                for j in range(0,len(raw),step):
                    target=out[l+j:min(r,l+j+step)]
                    if plan is None:
                        product(raw[j:j+step],c,out=target)
                    else:
                        transform(raw[j:j+step],target,plan)
            del raw
        self._cderi=[out.T]
        self._cderi_idx=(cp.asarray(addr,dtype=cp.int32),diag)
        self._rsh_parameters=omega,None,None
        self.panel_used=plan is not None
        return self

def install(mf):
    original=mf.with_df
    assert original._cderi is None
    mf.with_df=PanelDF(mf.mol,original.auxbasis)
    mf.with_df.max_memory=original.max_memory
