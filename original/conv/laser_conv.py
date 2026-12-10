import sys, numpy as np, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/complexcoupled")
from besselmm import *
R=0.060; eps=6.0
for wRc in (1.5,2.0):
    k0=wRc/R; nf=fiber_tm01_neff(R,np.sqrt(eps),1.0,k0,0.5*(1+np.sqrt(eps)))
    rp,d=0.6,0.2; a=rp+d; line=[]
    for N in (40,60,80,120,160,240,320,480,640):
        B=Basis(a,N);P=PML(rp,d,6);m=pml_matrices(B,P)
        Wd=PMLSection(B,[R],[eps,1],k0,P,m); Air=PMLSection(B,[R],[1,1],k0,P,m)
        p=int(np.argmin(abs(Wd.neff-nf)))
        t,r,_,_=match(Wd,Air,p)
        line.append(f"N={N}: |r|={abs(r[p]):.4f} (neff {Wd.neff[p].real:.4f})")
    print(f"wR/c={wRc} (TM01 exact neff {nf:.4f}):\n  "+"\n  ".join(line),flush=True)
