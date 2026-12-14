"""Benchmark the weighted GGA AO matrix product on the active grid."""
import os
from cpks_gpu import cp,now
from speed import fp64_engine as fe

class GridAO(cp.ndarray):
    def dot(self,b,out=None):
        if (self.ndim==2 and self.dtype==cp.float64 and self.shape[1]>=1024
                and b.shape==self.T.shape and self.flags.c_contiguous and
                b.flags.f_contiguous and out is not None):
            return matrix(self.view(cp.ndarray),b,out)
        return super().dot(b,out=out)

count=0
def matrix(a,b,out):
    global count
    count+=1
    mode=os.environ['QM_SCF_GRID']
    if mode=="select60":
        bits=int(os.getenv("QM_FINAL_GRID","60"))
        if bits not in (40,48,60):raise ValueError(bits)
        if a.shape[0]<(320 if bits==60 else 224) or a.shape[1]!=4096:return cp.matmul(a,b,out=out)
        with fe.fixed_precision(bits):return fe.product(a,b,out)
    if mode in ('probe','probe68','probe60','anchor_probe'):
        if count not in (1,7,13,19,25,31,37,43,49,55):return cp.matmul(a,b,out=out)
        ref=a@b
        modes={"probe":(-1,0,80,96),"probe68":(-1,64,68,72),"probe60":(-1,56,60,68),"anchor_probe":(-1,60,48,40,36,32)}[mode]
        for bits in (modes if mode=="probe" or count%12==1 else modes[::-1]):
            with fe.fixed_precision(max(bits,0)):
                def run():
                    if bits==-1:cp.matmul(a,b,out=out)
                    elif mode=='anchor_probe':fe._engine.run(a,b,out)
                    else:fe.product(a,b,out)
                run()
                t=now()
                for _ in range(4):run()
                ms=(now()-t)*250
                den=float(cp.linalg.norm(ref))
                rel=float(cp.linalg.norm(out-ref))/(den if den else 1.)
                print('grid_gemm',count,*a.shape,bits,ms,rel,float(abs(out-ref).max()),flush=True)
        out[:]=ref
        return out
    return fe.product(a,b,out)
