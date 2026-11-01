import numpy as np, time, warnings, json; warnings.filterwarnings("ignore")
from besselmm import *
from smatrix import *
lam=0.633;k0=2*np.pi/lam;eps=-18.30+0.48j;b1=0.164;b2=0.342;nsi=1.457;a=1.6;N=480
T=time.perf_counter
t0=T()
B=Basis(a,N)
ns=sommerfeld_neff(b1,eps,1.0,k0,1.08+0.002j);nf=fiber_tm01_neff(b2,nsi,1.0,k0,1.13)
ms=spp_mode(b1,eps,1.0,k0,ns);mf=fiber_mode(b2,nsi,1.0,k0,nf);Hs=spp_H(b1,eps,1.0,k0,ns)
W=Section(B,[b1],[eps,1],k0); F=Section(B,[b2],[nsi**2,1],k0)
A=Section(B,[],[1.0],k0)                     # air gap: its modes ARE the basis modes
print("air-gap mode matrix is diagonal:", np.allclose(abs(A.C)/abs(A.C).max(0), np.eye(N)[:,np.argmax(abs(A.C),0)]))
c=project_closed(B,ms,a);cf=project_closed(B,mf,a);q=pick_by_field(F,cf)
Pin=analytic_power(Hs,lambda r:np.where(r<b1,eps,1.0),ns*k0,k0,[0,b1,a])
S_af=interface_S(A,F)
t_setup=T()-t0
# direct junction for reference
tdir,_=match_input(W,F,c,ns*k0); eta_dir=abs(tdir[q])**2*F.power(q)/Pin
gaps=np.linspace(0,0.2,101); out=[]
t0=T()
for g in gaps:
    SR=star(prop_S(A,g),S_af)
    am,tf=inject(W,A,SR,c,ns*k0)
    out.append(abs(tf[q])**2*F.power(q)/Pin)
t_sweep=T()-t0
out=np.array(out)
print(f"setup (3 sections, 1 interface S-matrix, projections): {t_setup:.1f}s;  101 gap thicknesses: {t_sweep:.1f}s ({1e3*t_sweep/101:.0f} ms each)")
print(f"direct junction {100*eta_dir:.2f}%  vs  zero-thickness gap {100*out[0]:.2f}%")
for g in (0,0.01,0.02,0.05,0.1,0.15,0.2):
    i=np.argmin(abs(gaps-g)); print(f"gap {1000*gaps[i]:5.0f} nm: eta {100*out[i]:.2f}%")
json.dump({"gap":gaps.tolist(),"eta":out.tolist(),"t_setup":t_setup,"t_sweep":t_sweep,"eta_dir":eta_dir},open("gap.json","w"))
