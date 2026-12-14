"""Fuse both GGA product rules and emit the packed second-order grid RHS."""
from cpks_gpu import cp

contract=cp.ElementwiseKernel(
    'raw float64 f, raw float64 w, raw float64 o, raw float64 p, int32 g, int32 m, int32 h',
    'float64 z',
    '''
    int a=i%h, u=i/h, r=u%m, t=u/m, b=t%g, k=t/g;
    int x=(r*4+k)*g+b, y=t*m+r;
    int j=b*h+a, l=(b*m+r)*h+a;
    z=f[x]*o[j]+w[y]*p[l];
    if(k==0){
        for (int d=1;d<4;++d)
            z+=f[x+d*g]*o[j+d*g*h]+w[y+d*g*m]*p[l+d*g*m*h];
    }
    ''','packed_nonlinear_rhs')

def packed_rhs(f,w,o,p):
    m,_,g,h=p.shape
    a=cp.ascontiguousarray(f)
    b=cp.ascontiguousarray(w.transpose(1,2,0))
    c=cp.ascontiguousarray(o)
    d=cp.ascontiguousarray(p.transpose(1,2,0,3))
    return contract(a,b,c,d,g,m,h,size=4*g*m*h).reshape(4*g,m*h)

if __name__=='__main__':
    from speed.direct import weighted
    from cpks_gpu import now
    for m,g,h in [(4,8192,32),(4,8192,47),(4,4096,66)]:
        rng=cp.random.RandomState(49)
        f=rng.randn(m,4,g)
        w=rng.randn(4,g,m).transpose(2,0,1)
        o=rng.randn(4,g,h)
        p=rng.randn(4,g,m,h).transpose(2,0,1,3)
        def stock():
            return (weighted(f,o[None])+weighted(w,p)).transpose(1,2,0,3).reshape(4*g,-1)
        def fused():return packed_rhs(f,w,o,p)
        cp.testing.assert_allclose(stock(),fused(),rtol=1e-13,atol=1e-13)
        for method in (stock,fused):
            a=now()
            for _ in range(50):method()
            print(h,method.__name__,(now()-a)*20,'ms')
