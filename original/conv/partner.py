import sys, numpy as np, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/complexcoupled")
from besselmm import *
lam=0.633;k0=2*np.pi/lam;eps=-18.30+0.48j;b1=0.164
ns=sommerfeld_neff(b1,eps,1.0,k0,1.08+0.002j)
rp,d=1.2,0.4;a=rp+d;P=PML(rp,d,6)
for N in (600,640,660,680,700,800):
    B=Basis(a,N);m=pml_matrices(B,P);W=PMLSection(B,[b1],[eps,1],k0,P,m)
    S1,_=region_integrals_cached(B,[0.0,b1,rp])
    Mabs=abs(1/eps)*S1[0]+S1[1]+m[0]          # |1/eps|-weighted (no sign cancellation)
    rows=[]
    for i in np.argsort(abs(W.neff-ns))[:4]:
        c=W.C[:,i]
        ind=abs(c@W.M@c)/abs(np.conj(c)@Mabs@c)   # ~1 physical, ~0 if sign-cancelling
        fin=abs(np.conj(c)@S1[0]@c)/abs(np.conj(c)@(S1[0]+S1[1])@c)  # |H|^2 fraction in metal
        rows.append(f"neff={W.neff[i]:.4f} ind={ind:.3f} metal={fin:.2f}")
    print(N," | ".join(rows),flush=True)
print("exact",ns)
