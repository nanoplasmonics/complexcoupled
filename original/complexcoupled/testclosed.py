import numpy as np, time, warnings; warnings.filterwarnings("ignore")
from besselmm import *
lam=0.633;k0=2*np.pi/lam;nsi=1.457;b1=0.164;b2=0.342;eps=-18.30+0.48j
ns=sommerfeld_neff(b1,eps,1.0,k0,1.08+0.002j);nf=fiber_tm01_neff(b2,nsi,1.0,k0,1.13)
Hs=spp_H(b1,eps,1.0,k0,ns);Hf=fiber_H(b2,nsi,1.0,k0,nf)
ms=spp_mode(b1,eps,1.0,k0,ns); mf=fiber_mode(b2,nsi,1.0,k0,nf)
print("field check", np.max(abs(ms.H(np.linspace(1e-3,1,500))-Hs(np.linspace(1e-3,1,500)))))
T=time.perf_counter
# PEC case
B=Basis(3.0,600)
t=T(); cq=project(B,Hs,[0,b1,3.0]); tq=T()-t
t=T(); cc=project_closed(B,ms,3.0); tc=T()-t
print(f"PEC N=600: quadrature {tq*1e3:.0f} ms, closed form {tc*1e3:.2f} ms, rel diff {np.linalg.norm(cc-cq)/np.linalg.norm(cq):.1e}")
cqf=project(B,Hf,[0,b2,3.0]); ccf=project_closed(B,mf,3.0)
print(f"fiber: rel diff {np.linalg.norm(ccf-cqf)/np.linalg.norm(cqf):.1e}")
# PML case, full pipeline
rp,d,N=1.2,0.4,320
B=Basis(rp+d,N);P=PML(rp,d,6)
t=T(); cq=project_pml(B,Hs,[0,b1,rp],P); tq=T()-t
t=T(); cc=project_closed(B,ms,rp,P); tc=T()-t
print(f"PML N={N}: quadrature {tq*1e3:.0f} ms, closed form (+PML shell) {tc*1e3:.0f} ms, rel diff {np.linalg.norm(cc-cq)/np.linalg.norm(cq):.1e}")
t0=T(); m=pml_matrices(B,P); t1=T()
W=PMLSection(B,[b1],[eps,1],k0,P,m);F=PMLSection(B,[b2],[nsi**2,1],k0,P,m); t2=T()
c=project_closed(B,ms,rp,P); cf=project_closed(B,mf,rp,P); t3=T()
Pin=analytic_power(Hs,lambda r:np.where(r<b1,eps,1.0),ns*k0,k0,[0,b1,rp])
tt,_=match_input(W,F,c,ns*k0); q=pick_by_field(F,cf); t4=T()
print(f"eta={abs(tt[q])**2*F.power(q)/Pin:.4f}")
print(f"timing: PML shell {t1-t0:.2f}s, two sections+eig {t2-t1:.2f}s, projections {t3-t2:.3f}s, matching {t4-t3:.3f}s")
