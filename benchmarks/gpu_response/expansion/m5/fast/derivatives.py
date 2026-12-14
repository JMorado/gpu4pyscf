def sym(B):
 return (B+B.transpose(1,2,0)+B.transpose(2,0,1))/3
def cubic_fock(xp,C,U,u,F1):
 # Occupied projector to order 2 along any linear combination of probes.
 K=U.reshape(len(U),-1)@(F1[:,None]@U[None]).reshape(len(F1)*len(U),-1).T
 J=u.reshape(len(u),-1)@(u[None]@(C.T@F1@C)[:,None]).reshape(len(F1)*len(u),-1).T
 B=2*(K-J).reshape(len(u),len(u),len(u))
 return sym(B)
def first_rho(xp,ao,C,U):
 # AO values + Cartesian derivatives; AO shape (4,ngrids,nao).
 o=ao@C
 v=ao[None]@U[:,None]
 rho=2*xp.sum(o*o[0],axis=-1)
 rho[1:]*=2
 drho=4*xp.sum(v*o[0],axis=-1)
 drho[:,1:]+=4*xp.sum(v[:,:1]*o[1:],axis=-1)
 return rho,drho
def cubic_xc(xp,w,kxc,drho):
 kxc=kxc*w/6
 return xp.einsum('abcg,iag,jbg,kcg->ijk',kxc,drho,drho,drho,optimize=True)
