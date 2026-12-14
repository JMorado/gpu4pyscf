import numpy as np,ctypes
from pathlib import Path
kernel=ctypes.CDLL(str(Path(__file__).resolve().parent/'quartic/lxc.so')).eval4
kernel.argtypes=[ctypes.c_int]+[np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')]*3
kernel.restype=None
wide=ctypes.CDLL(str(Path(__file__).resolve().parent/"quartic/lxc.so")).eval4wide
wide.argtypes=kernel.argtypes
wide.restype=None
def deriv(rho):
    r=np.ascontiguousarray(rho[0],dtype=np.float64)
    s=np.ascontiguousarray(np.sum(rho[1:]**2,axis=0),dtype=np.float64)
    vals=np.zeros((12,len(r)))
    kernel(len(r),r,s,vals)
    mask=~np.isfinite(vals).all(0)
    if mask.any():
        fix=np.zeros((12,mask.sum()))
        wide(fix.shape[1],r[mask],s[mask],fix)
        vals[:,mask]=fix
    if not np.isfinite(vals).all():raise FloatingPointError('nonfinite XC kernel')
    return vals
if __name__=='__main__':
    from pyscf.dft import libxc
    x=10**np.linspace(-9,2,300)
    rho=np.array([x,.4*x,-.9*x,.2*x])
    _,_,f,k=libxc.eval_xc('HYB_GGA_XC_WB97X_D3',rho,deriv=3)
    vals=deriv(rho)
    np.testing.assert_allclose(vals[:7],np.array([*f,*k]),atol=1e-7,rtol=1e-6)
    print('lower derivatives passed')
    for var in (0,1):
        def displaced(t):
            y=rho.copy()
            if var==0:y[0]*=1+t
            else:y[1:]*=np.sqrt(1+t)
            return np.asarray(libxc.eval_xc('HYB_GGA_XC_WB97X_D3',y,deriv=3)[3])
        step=2.e-4
        diff=(displaced(-2*step)-8*displaced(-step)+8*displaced(step)-displaced(2*step))/(12*step)
        scale=x if var==0 else (rho[1:]**2).sum(0)
        expected=vals[7+var:11+var]*scale
        delta=abs(diff-expected)/(abs(expected)+1.e-8)
        print('4th derivative relative error median/max',np.median(delta),np.max(delta))
        np.testing.assert_allclose(diff,expected,rtol=5.e-5,atol=1.e-7)
