exec(open(__import__('pathlib').Path(__file__).resolve().with_name('nanowire_active.py')).read().split('b,rs=calc')[0])
from smatrix import interface_S
from scipy.linalg import eigvals

def full(x,g):
 k0=x/R; W=section([6-1j*g,1],k0); p=np.argmin(abs(W.neff-1.19)); ph=np.exp(1j*W.beta*10); mats=[]
 for e in [1,3.24]:
  A=section([e,e],k0); mats.append(interface_S(W,A)[0])
 z=eigvals((mats[0]*ph[None,:])@(mats[1]*ph[None,:])); target=z[np.argmin(abs(z-1))]; return target,W.beta[p], [m[p,p] for m in mats]
def fun(v):
 z,b,r=full(*v); print(v,z,flush=True); return [z.real-1,z.imag]
s=root(fun,[1.4967,.04041],tol=1e-9);print('RESULT',s.success,s.x,full(*s.x),flush=True);print('PASSIVE',full(s.x[0],0),flush=True)
