import sys, numpy as np, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/complexcoupled")
from besselmm import *
lam=0.633;k0=2*np.pi/lam;eps=-18.30+0.48j;b1=0.164
ns=sommerfeld_neff(b1,eps,1.0,k0,1.08+0.002j); es=ns**2
rp,d=1.2,0.4;a=rp+d;P=PML(rp,d,6)
for N in (600,630,650,660,670,680,700,740):
    B=Basis(a,N);m=pml_matrices(B,P);W=PMLSection(B,[b1],[eps,1],k0,P,m)
    S1,_=region_integrals_cached(B,[0.0,b1,rp])
    e=W.neff**2
    sel=np.where((e.real>0.3)&(e.real<3.0)&(abs(e.imag)<3))[0]
    rows=[]
    for i in sel[np.argsort(e[sel].real)]:
        c=W.C[:,i]; fm=abs(np.conj(c)@S1[0]@c)/abs(np.conj(c)@(S1[0]+S1[1]+m[1]*0)@c)
        if fm>0.02 or abs(e[i]-es)<0.2: rows.append(f"{e[i].real:.3f}{e[i].imag:+.3f}i(metal {fm:.2f})")
    print(N," ".join(rows),flush=True)
print("exact SPP eps_eff",es)
