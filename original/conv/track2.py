import sys, numpy as np, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/complexcoupled")
from besselmm import *
lam=0.633;k0=2*np.pi/lam;eps=-18.30+0.48j;b1=0.164
ns=sommerfeld_neff(b1,eps,1.0,k0,1.08+0.002j); es=ns**2
rp,d=1.2,0.4;a=rp+d;P=PML(rp,d,6)
for N in (640,660,670,680,700):
    B=Basis(a,N);m=pml_matrices(B,P);W=PMLSection(B,[b1],[eps,1],k0,P,m)
    S1,_=region_integrals_cached(B,[0.0,b1,rp])
    e=W.neff**2; fm=np.array([abs(np.conj(c)@S1[0]@c)/abs(np.conj(c)@(S1[0]+S1[1])@c) for c in W.C.T])
    sel=np.where((abs(e-es)<60)&(fm>0.3))[0]
    print(N,"metal-localised modes within |eps-eps_spp|<60:",", ".join(f"{e[i].real:.1f}{e[i].imag:+.1f}i({fm[i]:.2f})" for i in sel[np.argsort(abs(e[sel]-es))][:6]),flush=True)
