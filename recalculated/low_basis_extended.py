from besselmm import *
from scipy.linalg import sqrtm,solve
import json,time
for N,sig in [(n,4) for n in list(range(3,17))+[24,32,48,64]]:
 k0=2*np.pi/.633; eps=-18.30+.48j; b1=.164;b2=.342;nsi=1.457;rp=1.2;d=.4
 B=Basis(rp+d,N);P=PML(rp,d,sig);m=pml_matrices(B,P)
 W=PMLSection(B,[b1],[eps,1],k0,P,m);F=PMLSection(B,[b2],[nsi**2,1],k0,P,m)
 ns=sommerfeld_neff(b1,eps,1,k0,1.08+.002j);nf=fiber_tm01_neff(b2,nsi,1,k0,1.13)
 c=project_closed(B,spp_mode(b1,eps,1,k0,ns),rp,P);q=np.argmin(abs(F.neff-nf));p=np.argmin(abs(W.neff-ns));g=np.sqrt(np.diag(B.G));Y=[];res=[]
 for S in (W,F):
  M=S.M/g[:,None]/g[None,:];K=S.K/g[:,None]/g[None,:];A=solve(M,K);Z=np.exp(1j*np.pi/4)*sqrtm(-1j*A).astype(complex);Y.append(M@Z/k0);res.append(np.linalg.norm(Z@Z-A)/np.linalg.norm(A))
 Yw,Yf=Y;M=W.M/g[:,None]/g[None,:];v=F.C[:,q];Hs=spp_H(b1,eps,1,k0,ns);Pin=analytic_power(Hs,lambda r:np.where(r<b1,eps,1),ns*k0,k0,[0,b1,rp]);rho=np.linspace(.0001,rp,1000);J=jv(1,np.outer(rho,B.k));out=[]
 for ci,ni,pi in [(c,ns,Pin),(W.C[:,p],W.neff[p],W.power(p))]:
  x=ci*g;h=solve(Yw+Yf,Yw@x+ni*M@x)/g;amp=(v.T@F.M@h)/(v.T@F.M@v);f=abs(J@h);out.append([float(100*abs(amp)**2*F.power(q)/pi),float(f.max()/abs(J@ci).max()),float(rho[f.argmax()])])
 overlap=abs(np.vdot(J@c,J@W.C[:,p]))/(np.linalg.norm(J@c)*np.linalg.norm(J@W.C[:,p])); print(json.dumps(dict(overlap=float(overlap),neff=[float(W.neff[p].real),float(W.neff[p].imag)],exact_neff=[float(ns.real),float(ns.imag)],N=N,sig=sig,analytic=out[0],solved=out[1],sqrt_res=max(res),cond=float(np.linalg.cond(Yw+Yf)))),flush=True)
