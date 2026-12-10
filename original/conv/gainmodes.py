import sys, numpy as np, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/complexcoupled")
from besselmm import *
lam=0.633;k0=2*np.pi/lam;eps=-18.30+0.48j;b1=0.164;b2=0.342;nsi=1.457;rp,d=1.2,0.4
for N in (320,640,680,800,960):
    B=Basis(rp+d,N);P=PML(rp,d,6);m=pml_matrices(B,P)
    S1,_=region_integrals_cached(B,[0.0,b1,rp])
    for lab,S in (("wire",PMLSection(B,[b1],[eps,1],k0,P,m)),("fibre",PMLSection(B,[b2],[nsi**2,1],k0,P,m))):
        g=np.where(S.beta.imag<0)[0]
        for i in g:
            c=S.C[:,i]; tot=abs(np.conj(c)@(S1[0]+S1[1]+m[1])@c)
            fm=abs(np.conj(c)@S1[0]@c)/tot; fp=abs(np.conj(c)@m[1]@c)/tot
            print(f"N={N} {lab}: gain mode n_eff={S.neff[i]:.4f}  eps_eff={S.neff[i]**2:.3f}  metal {fm:.2f}  PML {fp:.2f}")
