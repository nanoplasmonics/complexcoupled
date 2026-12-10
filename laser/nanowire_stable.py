exec(open(__import__('pathlib').Path(__file__).resolve().with_name('nanowire_active.py')).read().split('b,rs=calc')[0])
from scipy.linalg import eigvals
# Complete square basis: match H and E directly in coefficient space.
def full(x,g):
 k0=x/R; W=section([6-1j*g,1],k0); p=np.argmin(abs(W.neff-1.19)); ph=np.exp(1j*W.beta*10); mats=[]
 Y=W.M@ (W.C*W.beta[None,:]);
 for e in [1,3.24]:
  A=section([e,e],k0); YA=A.M@(A.C*A.beta[None,:]); Z=YA@solve(A.C,W.C); mats.append(solve(Y+Z,Y-Z))
 z=eigvals((mats[0]*ph[None,:])@(mats[1]*ph[None,:])); return z[np.argmin(abs(z-1))],W.beta[p],[m[p,p] for m in mats]
def fun(v):
 z,b,r=full(*v); print(v,z,flush=True); return [z.real-1,z.imag]
s=root(fun,[1.4967,.04041],options={'eps':1e-8},tol=1e-9); print('RESULT',s.success,s.x,full(*s.x),flush=True); print('PASSIVE',full(s.x[0],0),flush=True)
