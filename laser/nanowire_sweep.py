import sys
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'original/complexcoupled'))
from besselmm import *
from scipy.linalg import solve
import time
R=.06;k0=1.5/R
for x in np.arange(1.2,2.41,.1):
 N=320; k0=x/R
 t=time.time(); B=Basis(.8,N); P=PML(.6,.2,6)
 r,w=gl_grid([P.rp,B.a],panels=200); s,rt=P.s(r),P.rt(r)
 J0=jv(0,np.outer(B.k,r)); Qp=(J0*(w*s*rt/r))@J0.T
 def section(ep):
  S1,S0=region_integrals_cached(B,[0,R,P.rp]); Mp,Mu,_=pml_matrices(B,P,ep[-1]); obj=Section.__new__(Section);obj.b=B;obj.k0=k0
  obj.M=sum(x/e for x,e in zip(S1,ep))+Mp
  Q=sum(x*e for x,e in zip(S0,ep))+ep[-1]*Qp
  D=B.G*B.k; K=k0*k0*(sum(S1)+Mu)-D@solve(Q,D)
  lam,C=np.linalg.eig(solve(obj.M,K)); beta=np.sqrt(lam.astype(complex)); beta[(beta.real+beta.imag)<0]*=-1
  obj.beta=beta;obj.C=C;obj.neff=beta/k0;obj.Nmode=beta/k0*((C.T@obj.M)*C.T).sum(1);return obj
 W=section([6,1]); nf=fiber_tm01_neff(R,np.sqrt(6),1,k0, max(1.001, 2.45-1.9/x)); p=np.argmin(abs(W.neff-nf)); vals=[]
 for e in [1,3.24]:
  A=section([e,e]); _,rr,_,_=match(W,A,p);vals.append(abs(rr[p]))
 print(x,nf,W.neff[p],vals,time.time()-t,flush=True)
