exec(open(__import__('pathlib').Path(__file__).resolve().with_name('nanowire_sweep.py')).read().split('for x in np.arange')[0])
from scipy.optimize import root
from scipy.linalg import eig
N=int(sys.argv[1]); B=Basis(.8,N); P=PML(.6,.2,float(sys.argv[2])); S1,S0=region_integrals_cached(B,[0,R,P.rp]); D=B.G*B.k
r,w=gl_grid([P.rp,B.a],panels=200); J0=jv(0,np.outer(B.k,r)); Qp=(J0*(w*P.s(r)*P.rt(r)/r))@J0.T
cache={e:pml_matrices(B,P,e) for e in [1,3.24]}
def section(ep,k0):
 Mp,Mu,_=cache[ep[-1]]; obj=Section.__new__(Section);obj.b=B;obj.k0=k0;obj.M=sum(x/e for x,e in zip(S1,ep))+Mp; Q=sum(x*e for x,e in zip(S0,ep))+ep[-1]*Qp
 K=k0*k0*(sum(S1)+Mu)-D@solve(Q,D); lam,C=eig(K,obj.M); beta=np.sqrt(lam.astype(complex)); beta[(beta.real+beta.imag)<0]*=-1; obj.beta=beta;obj.C=C;obj.neff=beta/k0;obj.Nmode=beta/k0*((C.T@obj.M)*C.T).sum(1);return obj
def calc(x,g):
 k0=x/R; W=section([6-1j*g,1],k0); p=np.argmin(abs(W.neff-1.19)); rs=[]
 for e in [1,3.24]:
  A=section([e,e],k0); _,rr,_,_=match(W,A,p);rs.append(rr[p])
 return W.beta[p],rs

from scipy.linalg import eigvals
# Complete square basis: match H and E directly in coefficient space.
def full(x,g):
 k0=x/R; W=section([6-1j*g,1],k0); p=np.argmin(abs(W.neff-1.19)); ph=np.exp(1j*W.beta*10); mats=[]
 Y=W.M@ (W.C*W.beta[None,:]);
 for e in [1,3.24]:
  A=section([e,e],k0); YA=A.M@(A.C*A.beta[None,:]); Z=YA@solve(A.C,W.C); mats.append(solve(Y+Z,Y-Z))
 z=eigvals((mats[0]*ph[None,:])@(mats[1]*ph[None,:])); return z[np.argmin(abs(z-1))],W.beta[p],[m[p,p] for m in mats]

from scipy.optimize import brentq
s=root(lambda v: [ (z:=full(*v)[0]).real-1,z.imag],[1.4967173,.0403956],options={'eps':1e-9},tol=1e-8)
x,g=s.x; z,b,r=full(x,g); y=brentq(lambda t: np.angle(full(t,0)[0]),x-.0002,x+.0002,xtol=1e-12); print(N,P.sig,s.success,z,2*np.pi*60/x,2*np.pi*60*(1/x-1/y),-2*b.imag*1e4,flush=True); zp,bp,rp=full(y,0); gp=-np.log(abs(zp))/10*1e4; print("PASSIVE",gp,"CORRECTION",100*(-2*b.imag*1e4/gp-1),flush=True)
