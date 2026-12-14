"""Four RHS share each MO-grid and three-centre matrix read during Krylov iterations."""
from cpks_gpu import cp
from mixed import Mixed

def grid(self,u,save=None):
    m,v,o=u.shape
    packed=u.transpose(1,0,2).reshape(v,-1)
    result=cp.zeros_like(packed)
    for occ,vir,fw in self.blocks:
        change=(vir.apply(packed) if hasattr(vir,"apply") else vir@packed).reshape(4,-1,m,o)
        rho=cp.sum(change*occ[0,:,None],axis=-1)
        rho[1:]+=cp.sum(change[:1]*occ[1:,:,None],axis=-1)
        wv=(4*cp.sum(fw[...,None]*rho[None],axis=1)).astype(u.dtype)
        if save is not None:
            save.append((change.transpose(2,0,1,3),4*rho.transpose(2,0,1),wv.transpose(2,0,1)))
        z=wv[...,None]*occ[0,:,None]
        z[0]+=cp.sum(wv[1:,:,:,None]*occ[1:,:,None],axis=0)
        z=z.reshape(-1,m*o)
        result+=vir.adjoint(z) if hasattr(vir,"adjoint") else vir.T@z
    return result.reshape(v,m,o).transpose(1,0,2).copy()
def df(self,U):
    m,n,o=U.shape
    packed=U.transpose(1,0,2).reshape(n,-1)
    result=cp.zeros((m,self.V.shape[1],o))
    for b,bc,by_aux in self.blocks:
        bu=(b@packed).reshape(n,-1,m,o).transpose(2,0,1,3).copy()
        vk=(bu.reshape(m*n,-1)@bc.T).reshape(m,n,n)
        result-=self.hyb*(self.V.T@(vk+vk.transpose(0,2,1))@self.C)
        if self.j:result+=4*(self.V.T@((U.reshape(m,-1)@by_aux.T@by_aux).reshape(m,n,o)))
    return result

class Packed(Mixed):
    def __call__(self,r):
        self.calls+=1
        u=r.astype(cp.float32).reshape(-1,self.V.shape[1],self.C.shape[1])
        U=self.V@u
        return (grid(self.grid,u)+df(self.global_df,U)+df(self.lr_df,U)).astype(cp.float64)
