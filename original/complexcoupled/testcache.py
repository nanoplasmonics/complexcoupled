import numpy as np, time, warnings; warnings.filterwarnings("ignore")
from besselmm import *
b1,b2,nsi=0.164,0.342,1.457
def eps_ag(lam):
    E=1.2398/lam; return 3.7-9.1**2/(E*(E+1j*0.03))
rp,d,N=1.2,0.4,320
def sweep(lams, cached):
    B=Basis(rp+d,N); P=PML(rp,d,6); m=pml_matrices(B,P); out=[]
    for lam in lams:
        if not cached: B._lom.clear()
        k0=2*np.pi/lam; eps=eps_ag(lam)
        ns=sommerfeld_neff(b1,eps,1.0,k0,1.08+0.003j); nf=fiber_tm01_neff(b2,nsi,1.0,k0,1.13)
        W=PMLSection(B,[b1],[eps,1],k0,P,m); F=PMLSection(B,[b2],[nsi**2,1],k0,P,m)
        ms=spp_mode(b1,eps,1.0,k0,ns); mf=fiber_mode(b2,nsi,1.0,k0,nf)
        c=project_closed(B,ms,rp,P); cf=project_closed(B,mf,rp,P)
        Pin=analytic_power(spp_H(b1,eps,1.0,k0,ns),lambda r:np.where(r<b1,eps,1.0),ns*k0,k0,[0,b1,rp])
        t,_=match_input(W,F,c,ns*k0); q=pick_by_field(F,cf)
        out.append(abs(t[q])**2*F.power(q)/Pin)
    return np.array(out)
lams=np.linspace(0.60,0.70,21)
t=time.perf_counter(); e0=sweep(lams,False); t0=time.perf_counter()-t
t=time.perf_counter(); e1=sweep(lams,True); t1=time.perf_counter()-t
print(f"21-wavelength sweep: no cache {t0:.1f}s, cached {t1:.1f}s, max |diff| {np.max(abs(e0-e1)):.1e}")
print("eta at 633 nm-ish:", np.round(e1[[0,10,20]],4))
B=Basis(rp+d,N); k0=2*np.pi/0.633; P=PML(rp,d,6); m=pml_matrices(B,P)
t=time.perf_counter(); PMLSection(B,[b1],[eps_ag(0.633),1],k0,P,m); a_=time.perf_counter()-t
t=time.perf_counter(); PMLSection(B,[b1],[eps_ag(0.64),1],k0,P,m); b_=time.perf_counter()-t
print(f"one section: first build {a_:.2f}s, rebuild with cache {b_:.2f}s")
