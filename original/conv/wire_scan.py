import sys, numpy as np, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/complexcoupled")
from besselmm import *
lam=0.633;k0=2*np.pi/lam;eps=-18.30+0.48j;b1=0.164
ns=sommerfeld_neff(b1,eps,1.0,k0,1.08+0.002j)
rp,d=1.2,0.4;a=rp+d;P=PML(rp,d,6)
for N in range(560,1001,20):
    B=Basis(a,N);m=pml_matrices(B,P);W=PMLSection(B,[b1],[eps,1],k0,P,m)
    p=int(np.argmin(abs(W.neff-ns)))
    # metal radius in units of the basis node spacing a/N
    print(N, f"b1*N/a={b1*N/a:6.2f}", f"neff={W.neff[p]:.5f}", f"err={abs(W.neff[p]-ns)/abs(ns)*100:.2f}%",flush=True)
print("exact",ns)
