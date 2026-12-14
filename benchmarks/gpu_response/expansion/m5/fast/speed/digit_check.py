"""Adversarial zero, scale, rounding, cancellation, stride and padding checks."""
from speed.digit_product import encode,adjoint
from cpks_gpu import cp
from types import SimpleNamespace
from speed.digit_product import eligible
cp.random.seed(50)
for m,n in [(111,111),(303,156),(393,368),(640,128),(240,396)]:
    a,b=[cp.random.standard_normal((16384,k)) for k in (m,n)]
    a[:,0]=0
    b[:,1]=0
    a[:,1]=1
    b[::2,0]=1
    b[1::2,0]=-1
    a[:,2]=cp.linspace(-126,126,len(a))
    a[1:7,2]=cp.asarray([.5,-.5,125.5,-125.5,1.5,-1.5])
    a*=cp.exp2(cp.linspace(-60.,60.,m))
    b*=cp.exp2(cp.linspace(60.,-60.,n))
    v=SimpleNamespace(ao=a)
    assert eligible(v,b) and not eligible(v,b[:,::2])
    for x in (a,b):
        packed,s,pad=encode(x,5)
        digits=packed.reshape(5,pad,-1)
        if pad>x.shape[1]:assert not bool(cp.any(digits[:,x.shape[1]:]))
        assert int(cp.abs(packed.astype('i')).max())<=127
        r=cp.zeros_like(x)
        for part in digits[::-1]:r=r/254.+part[:x.shape[1]].T
        err=float(abs(r-x/s).max())
        assert err<=.5/254**4+4e-14,err
    out=adjoint(a,b)
    ref=a.T@b
    scale=cp.linalg.norm(a,axis=0)[:,None]*cp.linalg.norm(b,axis=0)
    err=float((cp.abs(out-ref)/cp.maximum(scale,1.e-200)).max())
    assert err<1e-10 and out[1,0]==0
    assert not cp.any(out[0]) and not cp.any(out[:,1])
    print('passed',m,n,err)
