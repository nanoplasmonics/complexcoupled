import sys, numpy as np, warnings; warnings.filterwarnings("ignore")
from scipy.linalg import eig, solve
sys.path.insert(0,"/home/claude/complexcoupled"); sys.path.insert(0,"/home/claude/conv")
from fdmm import grid, FEBasis, nodal
from besselmm import PML, sommerfeld_neff, fiber_tm01_neff, spp_H, analytic_power
lam=0.633;k0=2*np.pi/lam;eps_ag=-18.30+0.48j;b2,nsi=0.342,1.457;rp,d=1.2,0.4;P=PML(rp,d,6)
h=0.002
def setup(bw, bref):
    r=grid(bref if bref else 0.1, b2, rp, rp+d, h,h,h,h)
    # make sure all interfaces are nodes: add bw and bref explicitly
    r=np.unique(np.r_[r, bw, bref if bref else bw]); B=FEBasis(r,P,k0)
    Mr,Kr,_=B.matrices(lambda x: np.where(x<bref-1e-15,eps_ag,1.0) if bref else np.ones_like(x,dtype=complex))
    lr,Rm=eig(Kr,Mr); Rm=Rm/np.sqrt((Rm.T@Mr*Rm.T).sum(1))
    nref=np.sqrt(lr.astype(complex))/k0; nref[(nref.real+nref.imag)<0]*=-1
    Mw,Kw,Mpw=B.matrices(lambda x: np.where(x<bw-1e-15,eps_ag,1.0))
    Mf,Kf,Mpf=B.matrices(lambda x: np.where(x<b2-1e-15,nsi**2,1.0))
    return B,Mr,Rm,nref,(Mw,Kw,Mpw),(Mf,Kf,Mpf)
class Sec:
    def __init__(s,M,K,Mp,RK):
        s.M=RK.T@M@RK;s.K=RK.T@K@RK;s.Mp=Mp;s.RK=RK
        l,C=eig(s.K,s.M);b=np.sqrt(l.astype(complex));b[(b.real+b.imag)<0]*=-1
        s.beta,s.C,s.neff=b,C,b/k0;s.Nm=(b/k0)*((C.T@s.M)*C.T).sum(1)
    def power(s,i):
        u=s.RK@s.C[:,i];return 0.5*np.real((s.beta[i]/k0)*(u@s.Mp@np.conj(u)))
def eta(B,Mr,RK,Wm,Fm,bw):
    ns=sommerfeld_neff(bw,eps_ag,1.0,k0,1.08+0.004j);nf=fiber_tm01_neff(b2,nsi,1.0,k0,1.13)
    Hs=spp_H(bw,eps_ag,1.0,k0,ns);Pin=analytic_power(Hs,lambda x:np.where(x<bw,eps_ag,1.0),ns*k0,k0,[0,bw,rp])
    W=Sec(*Wm,RK);F=Sec(*Fm,RK);c=RK.T@Mr@nodal(B,Hs)
    O=(W.beta/k0)[:,None]*(W.C.T@W.M@F.C);A=np.diag(F.Nm)+O.T@(O/W.Nm[:,None])
    t=solve(A,ns*(c@W.M@F.C)+O.T@(((W.beta/k0)*(W.C.T@W.M@c))/W.Nm))
    q=int(np.argmin(abs(F.neff-nf)));p=int(np.argmin(abs(W.neff-ns)))
    ea=abs(t[q])**2*F.power(q)/Pin
    ep=np.zeros(RK.shape[1],complex);ep[p]=1;t2=solve(A,2*O.T@ep);en=abs(t2[q])**2*F.power(q)/W.power(p)
    return ea,en,abs(W.neff[p]-ns)/abs(ns)*100
for bw,bref,lab in [(0.100,0.164,"100 nm wire, reference 164 nm wire (metal removed)"),
                    (0.164,0.100,"164 nm wire, reference 100 nm wire (metal added)")]:
    B,Mr,Rm,nref,Wm,Fm=setup(bw,bref)
    keep=np.where(nref.real<3)[0]                      # drop the metal-confined high-index family
    keep=keep[np.argsort(abs(nref[keep]))]             # then order by |n_eff|
    print(lab, f"(grid {B.r.size} nodes, {keep.size} reference modes kept)")
    full=eta(B,Mr,Rm,Wm,Fm,bw); print(f"   full basis       : eta_a {100*full[0]:.2f}  eta_s {100*full[1]:.2f}  SPP err {full[2]:.3f}%")
    for K in (100,150,200,300,400,500):
        e=eta(B,Mr,Rm[:,np.sort(keep[:K])],Wm,Fm,bw)
        print(f"   K={K:4d}           : eta_a {100*e[0]:.2f}  eta_s {100*e[1]:.2f}  SPP err {e[2]:.3f}%",flush=True)
