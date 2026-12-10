exec(open(__import__('pathlib').Path(__file__).resolve().with_name('nanowire_active.py')).read().split('b,rs=calc')[0])
from scipy.linalg import eigvals
# Complete square basis: match H and E directly in coefficient space.
def full(x,g):
 k0=x/R; W=section([6-1j*g,1],k0); p=np.argmin(abs(W.neff-1.19)); ph=np.exp(1j*W.beta*10); mats=[]
 Y=W.M@ (W.C*W.beta[None,:]);
 for e in [1,3.24]:
  A=section([e,e],k0); YA=A.M@(A.C*A.beta[None,:]); Z=YA@solve(A.C,W.C); mats.append(solve(Y+Z,Y-Z))
 z=eigvals((mats[0]*ph[None,:])@(mats[1]*ph[None,:])); return z[np.argmin(abs(z-1))],W.beta[p],[m[p,p] for m in mats]
from scipy.optimize import brentq
x,g=1.4967173244327365,0.040395612985481125
def phase(t):
 z,b,r=full(t,0); print('passive',t,z,flush=True);return np.angle(z)
y=brentq(phase,x-.0002,x+.0002,xtol=1e-13)
print('wavelengths nm',2*np.pi*60/y,2*np.pi*60/x,'shift',2*np.pi*60*(1/x-1/y),flush=True)
