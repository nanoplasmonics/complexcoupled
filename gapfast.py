import numpy as np, time, warnings, json; warnings.filterwarnings("ignore")
from besselmm import *
from smatrix import *
lam=0.633;k0=2*np.pi/lam;eps=-18.30+0.48j;b1=0.164;b2=0.342;nsi=1.457;a=1.6;N=480
T=time.perf_counter
B=Basis(a,N)
ns=sommerfeld_neff(b1,eps,1.0,k0,1.08+0.002j);nf=fiber_tm01_neff(b2,nsi,1.0,k0,1.13)
ms=spp_mode(b1,eps,1.0,k0,ns);mf=fiber_mode(b2,nsi,1.0,k0,nf);Hs=spp_H(b1,eps,1.0,k0,ns)
t0=T()
W=Section(B,[b1],[eps,1],k0); F=Section(B,[b2],[nsi**2,1],k0); A=Section(B,[],[1.0],k0)
c=project_closed(B,ms,a);cf=project_closed(B,mf,a);q=pick_by_field(F,cf)
Pin=analytic_power(Hs,lambda r:np.where(r<b1,eps,1.0),ns*k0,k0,[0,b1,a])
fg=FastGap(W,A,F,c,ns*k0); t_setup=T()-t0
ref=json.load(open("gap.json")); gaps=np.array(ref["gap"])
t0=T(); eta=np.array([abs(fg.transmitted(g)[q])**2*F.power(q)/Pin for g in gaps]); t_sweep=T()-t0
print(f"setup {t_setup:.1f}s; 101 gaps {t_sweep:.2f}s ({1e3*t_sweep/101:.0f} ms each); max diff vs generic cascade {np.max(abs(eta-np.array(ref['eta']))):.1e}")
ref.update({"t_sweep_fast":t_sweep,"t_setup_fast":t_setup}); json.dump(ref,open("gap.json","w"))
