import numpy as np, warnings; warnings.filterwarnings("ignore")
from besselmm import *
lam=0.633;k0=2*np.pi/lam;b1=0.164;b2=0.342;nsi=1.457
E=1.2398/lam
mats={"J&C":-18.30+0.48j,"CRC table":-15.9+1.08j,"Generic Drude (eps_inf=6, wp=7.89 eV, g=0.051 eV)":6-7.89**2/(E**2+1j*0.051*E),"Loss matched to 0.72 dB/um":-16+1.72j}
rp,d,N=1.2,0.4,320
B=Basis(rp+d,N);P=PML(rp,d,6);m=pml_matrices(B,P)
nf=fiber_tm01_neff(b2,nsi,1.0,k0,1.13);mf=fiber_mode(b2,nsi,1.0,k0,nf)
F=PMLSection(B,[b2],[nsi**2,1],k0,P,m);cf=project_closed(B,mf,rp,P);q=pick_by_field(F,cf)
for name,eps in mats.items():
    ns=sommerfeld_neff(b1,eps,1.0,k0,1.1+0.004j);ms=spp_mode(b1,eps,1.0,k0,ns)
    W=PMLSection(B,[b1],[eps,1],k0,P,m);c=project_closed(B,ms,rp,P)
    Pin=analytic_power(spp_H(b1,eps,1.0,k0,ns),lambda r:np.where(r<b1,eps,1.0),ns*k0,k0,[0,b1,rp])
    t,r=match_input(W,F,c,ns*k0)
    print(f"{name:34s} eps={eps:.2f}  loss={8.686*ns.imag*k0:.2f} dB/um  eta={100*abs(t[q])**2*F.power(q)/Pin:.2f}%")
