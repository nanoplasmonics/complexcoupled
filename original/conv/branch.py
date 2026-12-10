import sys, numpy as np, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/complexcoupled")
from besselmm import *
lam=0.633;k0=2*np.pi/lam;eps=-18.30+0.48j;b1=0.164;b2=0.342;nsi=1.457;rp,d=1.2,0.4
ns=sommerfeld_neff(b1,eps,1.0,k0,1.08+0.002j);nf=fiber_tm01_neff(b2,nsi,1.0,k0,1.13)
ms=spp_mode(b1,eps,1.0,k0,ns);mf=fiber_mode(b2,nsi,1.0,k0,nf);Hs=spp_H(b1,eps,1.0,k0,ns)
Pin=analytic_power(Hs,lambda r:np.where(r<b1,eps,1.0),ns*k0,k0,[0,b1,rp])
def rebranch(S,rule):
    b=S.beta.copy()
    if rule=="im": b[b.imag<0]*=-1; b[(abs(b.imag)<1e-12)&(b.real<0)]*=-1
    S.beta=b; S.neff=b/k0; S.Nmode=(b/k0)*((S.C.T@S.M)*S.C.T).sum(1)
for N in (320,640,680,800,960):
    B=Basis(rp+d,N);P=PML(rp,d,6);m=pml_matrices(B,P)
    c=project_closed(B,ms,rp,P)
    out=[]
    for rule in ("re+im","im"):
        W=PMLSection(B,[b1],[eps,1],k0,P,m);F=PMLSection(B,[b2],[nsi**2,1],k0,P,m)
        nflip=0
        if rule=="im":
            nflip=int(np.sum(W.beta.imag<0)+np.sum(F.beta.imag<0)); rebranch(W,"im"); rebranch(F,"im")
        cf=project_closed(B,mf,rp,P);q=pick_by_field(F,cf)
        t,_=match_input(W,F,c,ns*k0); out.append((100*abs(t[q])**2*F.power(q)/Pin,nflip))
    near=int(np.sum(abs((W.beta.real+W.beta.imag)/abs(W.beta))<0.05))
    print(f"N={N}: eta (Re+Im rule) {out[0][0]:.2f}% | eta (Im>0 rule) {out[1][0]:.2f}%  [{out[1][1]} modes flipped; wire modes near the 45-deg line: {near}]",flush=True)
