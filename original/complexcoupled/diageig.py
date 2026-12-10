import numpy as np, warnings; warnings.filterwarnings("ignore")
from besselmm import *
from scipy.linalg import eig
lam=0.633;k0=2*np.pi/lam;b1=0.164;b2=0.342;nsi=1.457
def diag(S,label):
    C,b2_=S.C,S.beta**2
    res=np.linalg.norm(S.K@C-S.M@C*b2_[None,:],axis=0)/(np.linalg.norm(S.K)*np.linalg.norm(C,axis=0))
    G=C.T@S.M@C; d=np.abs(np.diag(G)); off=np.abs(G-np.diag(np.diag(G)))/np.sqrt(np.outer(d,d))
    lamv=S.beta**2; gaps=np.array([np.min(np.abs(np.delete(lamv,i)-lamv[i]))/abs(lamv[i]) for i in range(len(lamv))])
    print(f"{label:34s} max resid {res.max():.1e} | max orth. defect {off.max():.1e} | cond(C) {np.linalg.cond(C):.1e} | min rel. eig gap {gaps.min():.1e}")
for N in (480,800):
    B=Basis(1.6,N)
    for name,eps in (("J&C",-18.30+0.48j),("0.72 dB/um",-16+1.72j)):
        diag(Section(B,[b1],[eps,1],k0),f"PEC N={N} wire {name}")
        diag(Section(B,[b1-0.0075+0.0066],[eps,1],k0),f"PEC N={N} slice r=163 nm {name}")
    diag(Section(B,[b2],[nsi**2,1],k0),f"PEC N={N} fiber")
B=Basis(1.6,320);P=PML(1.2,0.4,6);m=pml_matrices(B,P)
diag(PMLSection(B,[b1],[-18.30+0.48j,1],k0,P,m),"PML N=320 wire J&C")
diag(PMLSection(B,[b2],[nsi**2,1],k0,P,m),"PML N=320 fiber")
