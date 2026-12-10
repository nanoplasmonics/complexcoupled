import numpy as np, time, warnings, json; warnings.filterwarnings("ignore")
from besselmm import *
b1,b2,nsi=0.164,0.342,1.457
def eps_ag(lam):
    E=1.2398/lam; return 3.7-9.1**2/(E*(E+1j*0.03))
def eta(lam,N,a=None,pml=None):
    k0=2*np.pi/lam; eps=eps_ag(lam)
    ns=sommerfeld_neff(b1,eps,1.0,k0,1.08+0.003j); nf=fiber_tm01_neff(b2,nsi,1.0,k0,1.13)
    Hs=spp_H(b1,eps,1.0,k0,ns); Hf=fiber_H(b2,nsi,1.0,k0,nf)
    t0=time.time()
    if pml is None:
        B=Basis(a,N); W=Section(B,[b1],[eps,1],k0); F=Section(B,[b2],[nsi**2,1],k0)
        c=project(B,Hs,[0,b1,a]); cf=project(B,Hf,[0,b2,a]); R=a
    else:
        rp,d,sig=pml; B=Basis(rp+d,N); P=PML(rp,d,sig); m=pml_matrices(B,P)
        W=PMLSection(B,[b1],[eps,1],k0,P,m); F=PMLSection(B,[b2],[nsi**2,1],k0,P,m)
        c=project_pml(B,Hs,[0,b1,rp],P); cf=project_pml(B,Hf,[0,b2,rp],P); R=rp
    Pin=analytic_power(Hs,lambda r:np.where(r<b1,eps,1.0),ns*k0,k0,[0,b1,R])
    t,_=match_input(W,F,c,ns*k0); q=pick_by_field(F,cf)
    return float(abs(t[q])**2*F.power(q)/Pin), time.time()-t0
res=json.load(open("compare2.json"))
def save(): json.dump(res,open("compare2.json","w"))
for a in np.arange(1.0,3.001,0.05)[len(res["pec_box"]):]:
    e,dt=eta(0.633,int(round(200*a)),a=a); res["pec_box"].append([a,e,dt]); save(); print("pec",round(a,2),round(e,4),round(dt,1),flush=True)
for rp in np.arange(0.6,2.01,0.1)[len(res["pml_box"]):]:
    e,dt=eta(0.633,int(round(200*(rp+0.4))),pml=(rp,0.4,6)); res["pml_box"].append([rp+0.4,e,dt]); save(); print("pml",round(rp+0.4,2),round(e,4),round(dt,1),flush=True)
for lam in np.linspace(0.60,0.70,41)[len(res["lam"]):]:
    e1,_=eta(lam,280,a=1.4); e2,_=eta(lam,280,pml=(1.0,0.4,6))
    res["lam"].append([lam,e1,e2]); save(); print("lam",round(lam,4),round(e1,4),round(e2,4),flush=True)
print("DONE")
