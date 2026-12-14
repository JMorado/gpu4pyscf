"""Print reference types for a retained response after an independent audit."""
import gc,types
from cpks_gpu import cp
def trace():
    from speed.tf_grid import TensorSolver,TensorAction
    from speed.metric import PanelDF
    owners=[o for o in gc.get_objects() if isinstance(o,(TensorSolver,TensorAction,PanelDF))]
    print('retained pools',cp.get_default_memory_pool().used_bytes(),[type(o).__name__ for o in owners],flush=True)
    for owner in owners[:5]:
        for obj in gc.get_referrers(owner):
            if obj is owners:continue
            print('owner',type(owner).__name__,'ref',type(obj).__name__,
                  obj.f_code.co_name if isinstance(obj,types.FrameType) else
                  [k for k,v in obj.items() if v is owner] if isinstance(obj,dict) else '',flush=True)
    for frame in [o for o in gc.get_objects() if isinstance(o,types.FrameType)]:
        if frame.f_code.co_name in ('response_labels','_generate','projected','build','grid','analytic','capture','take'):
            print('frame',frame.f_code.co_name,frame.f_code.co_filename,frame.f_lineno,flush=True)
