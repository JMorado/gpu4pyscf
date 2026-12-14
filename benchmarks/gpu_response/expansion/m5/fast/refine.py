from cpks_gpu import cp,cphf
def refined(mf,response,rhs):
    if hasattr(response,"solve"):return response.solve(rhs)
    occ=mf.mo_occ>0
    gap=mf.mo_energy[~occ,None]-mf.mo_energy[occ]
    u=cp.zeros_like(rhs)
    e=rhs
    for step in range(3):
        scale=1. if step==0 else max(1.,.1/float(cp.abs(e).max()))
        u+=cphf.solve(response,mf.mo_energy,mf.mo_occ,e*scale,tol=1e-9,max_cycle=60)[0].reshape(rhs.shape)/scale
        e=gap*u+response(u)+rhs
        residual=float(cp.max(cp.abs(e)))
        if residual<1e-7:return u,residual
    raise RuntimeError(residual)
