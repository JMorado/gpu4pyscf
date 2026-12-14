"""Temporary AO cache for a fixed, unpruned-by-density SCF grid on one GPU."""
import os
from cpks_gpu import cp
def kernel(mf):
    ni=mf._numint
    original=ni.block_loop
    had_override="block_loop" in vars(ni)
    blocks=[]
    dual=os.getenv('QM_AO_DUAL','')
    if dual not in ('','initial','delta'):raise ValueError(dual)
    originals=[]
    rounded=[]
    limit=min(5<<30,(cp.cuda.runtime.memGetInfo()[0]+(cp.get_default_memory_pool().free_bytes() if os.environ.get('QM_GC') in ('slab','persist','layered') else 0))//3)
    state={'bytes':0,'hits':0,'key':None}
    def loop(mol,grids,nao,deriv,*args,**kwargs):
        single=kwargs.pop('_startup32',False)
        incremental=kwargs.pop('_delta32',False)
        key=(single,id(mol),id(grids.coords),id(grids.weights),nao,deriv,args,kwargs)
        if state.get('single',False) and not single and originals and state['key']==(True,*key[1:]):
            if dual=='delta':rounded.extend(blocks)
            blocks[:]=originals
            originals.clear()
            state.update(single=False,key=key,bytes=sum(x.nbytes for b in blocks for x in b))
            print('full AO retained',len(blocks),state['bytes'],flush=True)
        if state.get('single',False) and not single:
            # Never widen rounded AO values for the final operator.
            originals.clear()
            rounded.clear()
            blocks.clear()
            state.update(key=None,bytes=0,single=False)
        if single and not state.get('single',False) and state['key'] is not None:
            yield from original(mol,grids,nao,deriv,*args,**kwargs)
            return
        state['single']=single
        if isinstance(state['key'],tuple) and state['key'][2:4]!=key[2:4]:
            # The fine quadrature replaces the temporary startup grid.
            originals.clear()
            rounded.clear()
            blocks.clear()
            state.update(key=None,bytes=0)
        if state['key']==key:
            state['hits']+=1
            yield from (rounded if incremental and rounded else blocks)
            return
        if state['key'] is not None or deriv!=1:
            yield from original(mol,grids,nao,deriv,*args,**kwargs)
            return
        retain=single and dual
        for block in original(mol,grids,nao,deriv,*args,**kwargs):
            if retain:
                if 3*state['bytes']+2*block[0].nbytes>limit:
                    originals.clear()
                    retain=False
                else:
                    raw=block[0].copy()
            if single:
                block=(cp.ascontiguousarray(block[0],dtype=cp.float32),*block[1:])
            state['bytes']+=sum(x.nbytes for x in block)
            if state['bytes']<=limit:
                if single:
                    blocks.append((block[0],*(x.copy() for x in block[1:])))
                    if retain:originals.append((raw,*blocks[-1][1:]))
                else:
                    blocks.append(tuple(x.copy() for x in block))
            else:
                originals.clear()
                blocks.clear()
                state['key']=False
            yield block
        if blocks:
            cp.cuda.get_current_stream().synchronize()
            state['key']=key
    if os.getenv("QM_START_POINTS"):loop.start_cache=blocks
    ni.block_loop=loop
    try:
        mf.kernel()
        if os.getenv('QM_GRID_REUSE')=='all':
            from speed.grid_transfer import store
            store(mf,blocks,state)
    finally:
        if had_override:ni.block_loop=original
        else:del ni.block_loop
        blocks.clear()
    return state['hits'],state['bytes']
