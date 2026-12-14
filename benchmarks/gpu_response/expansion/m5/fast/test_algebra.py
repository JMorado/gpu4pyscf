"""Check the optimized DF and GGA contractions against their dense CPU formulas."""
import numpy as np
from pathlib import Path
src=Path('cpks_gpu.py').read_text()
cp=np
exec(src[src.index('class Grid:'):src.index('class Response:')])
rng=cp.random.default_rng(5)
normal=rng.normal
N,O,L,G,R=33,7,45,103,4
C,V=cp.split(cp.linalg.qr(normal(size=(N,N)))[0],[O],axis=1)
u=normal(size=(R,N-O,O))
U=V@u
eri=normal(size=(L,N,N))
eri=eri+eri.transpose(0,2,1)
class Fake:
 _cderi=True
 def loop(self,**kw):
  for block in np.array_split(eri,3):yield block,None
D=2*(U@C.T+C@U.transpose(0,2,1))
J=cp.einsum('Lij,Lkl,bkl->bij',eri,eri,D,optimize=True)
K=cp.einsum('Lik,Ljl,bkl->bij',eri,eri,D,optimize=True)
for j in (False,True):
 pred=DF(Fake(),C,V,.44,j)(U)
 np.testing.assert_allclose(pred,V.T@(j*J-.22*K)@C,atol=1e-10)
print('DF passed')
grid=Grid.__new__(Grid)
grid.occ=O;grid.vir=N-O
ao=normal(size=(4,G,N))
fw=normal(size=(4,4,G))
grid.blocks=[(ao@C,(ao@V).reshape(-1,N-O),fw)]
gg=cp.einsum('agi,gj->agij',ao,ao[0])
gg[1:]+=gg[1:].swapaxes(-1,-2).copy()
rho=cp.einsum('agij,rij->rag',gg,D)
F=cp.einsum('abg,rbg,agij->rij',fw,rho,gg,optimize=True)
np.testing.assert_allclose(grid(u),V.T@F@C,atol=1e-10)
print('GGA passed')
