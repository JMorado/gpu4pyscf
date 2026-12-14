"""Direct FP64 checks independent of iterative convergence or reference labels."""
from types import SimpleNamespace
from cpks_gpu import cp
from speed import packed,checked_grid
from speed.ao_grid import Factors
from speed.direct import weighted,add_block
from speed.shared_grid import shared,traces
from speed.fuse_rhs import packed_rhs

def test(g,n,h,v):
    rng=cp.random.RandomState(473)
    def rand(*shape):return rng.standard_normal(shape)*0.07
    m=4
    o=rand(4,g,h)
    fac=Factors(rand(4*g,n),rand(n,v))
    fw=rand(4,4,g)
    obj=SimpleNamespace(blocks=[(o,fac,fw)])
    u=rand(m,v,h)
    left,right=[],[]
    x=packed.grid(obj,u,left)
    y=checked_grid.grid(obj,u,right)
    diffs={}
    def check(label,a,b):
        diffs[label]=float(abs(a-b).max())
        cp.testing.assert_allclose(a,b,atol=1e-11,rtol=1e-11)
    check('grid',x,y)
    for label,a,b in zip(('change','d1','w1'),left[0],right[0]):check(label,a,b)
    p,d1,w1=left[0]
    A=u.swapaxes(1,2)@u
    def product(x,y):
        a=(x*y[:,:1]).sum(-1)
        a[:,1:]+=(x[:,:1]*y[:,1:]).sum(-1)
        return a
    d2old=2*(product(p,p)-product(o[None]@A[:,None],o[None]))
    d2,pair=shared(o,p,A)
    check('d2',d2old,d2)
    for label,a,b in zip(('oo','mixed'),add_block(o,p,w1),traces(o,w1,pair)):check(label,a,b)
    f=rand(m,4,g)
    z=(weighted(f,o[None])+weighted(w1,p)).transpose(1,2,0,3).reshape(4*g,-1)
    check('rhs',z,packed_rhs(f,w1,o,p))
    print('shape',g,n,h,v,diffs)

for shape in [(17,27,7,20),(256,96,32,64),(4096,347,47,397),(319,390,81,541)]:
    test(*shape)
