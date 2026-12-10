import sys, numpy as np, warnings; warnings.filterwarnings("ignore")
from scipy.linalg import solve
sys.path.insert(0, "/home/claude/complexcoupled")
from besselmm import *
lam=0.633;k0=2*np.pi/lam;eps=-18.30+0.48j;b1=0.164;b2=0.342;nsi=1.457;rp,d=1.2,0.4
ns=sommerfeld_neff(b1,eps,1.0,k0,1.08+0.002j);nf=fiber_tm01_neff(b2,nsi,1.0,k0,1.13)
ms=spp_mode(b1,eps,1.0,k0,ns);mf=fiber_mode(b2,nsi,1.0,k0,nf);Hs=spp_H(b1,eps,1.0,k0,ns)
Pin=analytic_power(Hs,lambda r:np.where(r<b1,eps,1.0),ns*k0,k0,[0,b1,rp])
def mi(W,F,c,keep):
    O=(W.beta/k0)[:,None]*(W.C.T@W.M@F.C); O=O[keep]; N1=W.Nmode[keep]; N2=F.Nmode
    gE=ns*(c@W.M@F.C); gH=((W.beta/k0)*(W.C.T@W.M@c))[keep]
    A=np.diag(N2)+O.T@(O/N1[:,None]); return solve(A,gE+O.T@(gH/N1))
for N in (320,400,480,560,640,680,720,800,880,960):
    B=Basis(rp+d,N);P=PML(rp,d,6);m=pml_matrices(B,P)
    W=PMLSection(B,[b1],[eps,1],k0,P,m);F=PMLSection(B,[b2],[nsi**2,1],k0,P,m)
    S1,_=region_integrals_cached(B,[0.0,b1,rp])
    fm=np.array([abs(np.conj(c)@S1[0]@c)/abs(np.conj(c)@(S1[0]+S1[1]+m[1])@c) for c in W.C.T])
    e=W.neff**2; bad=(fm>0.5)&(e.real>1.0)               # metal-confined but 'propagating': unphysical
    c=project_closed(B,ms,rp,P);q=pick_by_field(F,project_closed(B,mf,rp,P))
    ea=abs(mi(W,F,c,np.arange(N))[q])**2*F.power(q)/Pin
    eb=abs(mi(W,F,c,np.where(~bad)[0])[q])**2*F.power(q)/Pin
    print(f"N={N}: spurious metal modes {bad.sum():3d} (largest Re eps_eff {e[bad].real.max() if bad.any() else 0:.0f}) | eta all {100*ea:.2f}%  eta without them {100*eb:.2f}%",flush=True)
