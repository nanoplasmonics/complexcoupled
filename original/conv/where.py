import sys, numpy as np, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/complexcoupled")
from besselmm import *
lam=0.633;k0=2*np.pi/lam;eps=-18.30+0.48j;b1=0.164
ns=sommerfeld_neff(b1,eps,1.0,k0,1.08+0.002j); Hs=spp_H(b1,eps,1.0,k0,ns)
rp,d=1.2,0.4;a=rp+d;P=PML(rp,d,6)
r=np.linspace(1e-4,rp,6000)
for N in (670,800):
    B=Basis(a,N);m=pml_matrices(B,P);W=PMLSection(B,[b1],[eps,1],k0,P,m)
    p=int(np.argmin(abs(W.neff-ns))); H=B.H(W.C[:,p],r); He=Hs(r)
    i0=np.argmin(abs(r-0.4)); H=H*He[i0]/H[i0]           # normalise in air
    E=np.where(r<b1,np.gradient(r*H,r)/r/eps,np.gradient(r*H,r)/r)   # ~E_z
    Ee=np.where(r<b1,np.gradient(r*He,r)/r/eps,np.gradient(r*He,r)/r)
    for lo,hi,lab in [(0,0.12,"deep metal 0-120nm"),(0.12,b1,"metal skin 120-164"),(b1,0.2,"air 164-200"),(0.2,1.2,"air 200-1200")]:
        s=(r>=lo)&(r<hi)
        print(N,lab,f"|H err|/|H| = {np.sqrt(np.mean(abs(H[s]-He[s])**2)/np.mean(abs(He[s])**2)):.3f}",
              f" |Ez err|/|Ez| = {np.sqrt(np.mean(abs(E[s]-Ee[s])**2)/np.mean(abs(Ee[s])**2)):.3f}")
    np.save(f"fld_{N}.npy",np.vstack([r,H,He,E,Ee]))
