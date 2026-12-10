import numpy as np, time, warnings, json; warnings.filterwarnings("ignore")
from stable_helpers import *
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
    h=stable_match(W,F,c,ns*k0); q=np.argmin(abs(F.neff-nf)); v=F.C[:,q]; amp=(v.T@F.M@h)/(v.T@F.M@v)
    return float(abs(amp)**2*F.power(q)/Pin), time.time()-t0

from pathlib import Path
path=Path("radiation_stable.jsonl")
done={(r['kind'],r['x'],r['pml']) for r in map(json.loads,path.read_text().splitlines())} if path.exists() else set()
jobs=[('radius',round(float(a),6),p) for a in np.linspace(1,2.4,15) for p in (False,True)]+[('radius',round(float(a),6),False) for a in np.linspace(1,3,41)]+[('wavelength',round(float(l),6),p) for l in np.linspace(.6,.7,41) for p in (False,True)]
for kind,x,p in jobs:
 if (kind,x,p) in done: continue
 a=x if kind=='radius' else 1.4
 e,dt=eta(.633 if kind=='radius' else x,round(200*a),a=a,pml=(a-.4,.4,4) if p else None)
 r=dict(kind=kind,x=x,pml=p,eta=e,seconds=dt)
 with path.open('a') as f: f.write(json.dumps(r)+'\n')
 print(r,flush=True); done.add((kind,x,p))
