import numpy as np, time, warnings, json; warnings.filterwarnings("ignore")
from besselmm import *
lam=0.633;k0=2*np.pi/lam;eps=-18.30+0.48j;b1=0.164;b2=0.342;nsi=1.457
rp,d=1.2,0.4
ns=sommerfeld_neff(b1,eps,1.0,k0,1.08+0.002j);nf=fiber_tm01_neff(b2,nsi,1.0,k0,1.13)
ms=spp_mode(b1,eps,1.0,k0,ns);mf=fiber_mode(b2,nsi,1.0,k0,nf);Hs=spp_H(b1,eps,1.0,k0,ns)
Pin=analytic_power(Hs,lambda r:np.where(r<b1,eps,1.0),ns*k0,k0,[0,b1,rp])
conv=[]
for N in (160,240,320,400,480,560,640):
    B=Basis(rp+d,N);P=PML(rp,d,6);m=pml_matrices(B,P)
    W=PMLSection(B,[b1],[eps,1],k0,P,m);F=PMLSection(B,[b2],[nsi**2,1],k0,P,m)
    c=project_closed(B,ms,rp,P);cf=project_closed(B,mf,rp,P);q=pick_by_field(F,cf);p=pick_by_field(W,c)
    t,_=match_input(W,F,c,ns*k0); ea=abs(t[q])**2*F.power(q)/Pin
    t2,_,_,_=match(W,F,p); en=abs(t2[q])**2*F.power(q)/W.power(p)
    conv.append([N,float(ea),float(en)]); print("conv",N,round(100*ea,2),round(100*en,2),flush=True)
# radius sweep with PML, N=320
N=320;B=Basis(rp+d,N);P=PML(rp,d,6);m=pml_matrices(B,P)
Rm=np.linspace(0.10,0.24,8);Rd=np.linspace(0.20,0.46,8)
t0=time.time();wires=[];fibers=[]
for r in Rm:
    n_=sommerfeld_neff(r,eps,1.0,k0,1.1+0.004j);mm=spp_mode(r,eps,1.0,k0,n_)
    wires.append((PMLSection(B,[r],[eps,1],k0,P,m),project_closed(B,mm,rp,P),n_,
        analytic_power(spp_H(r,eps,1.0,k0,n_),lambda x,r=r:np.where(x<r,eps,1.0),n_*k0,k0,[0,r,rp])))
for r in Rd:
    S=PMLSection(B,[r],[nsi**2,1],k0,P,m)
    cut=2.405/(k0*np.sqrt(nsi**2-1))
    if r>cut:
        n_=fiber_tm01_neff(r,nsi,1.0,k0,1.12); fibers.append((S,pick_by_field(S,project_closed(B,fiber_mode(r,nsi,1.0,k0,n_),rp,P))))
    else: fibers.append((S,None))
t_sec=time.time()-t0;t0=time.time();eta=np.full((8,8),np.nan)
for i,(W,c,n_,Pi) in enumerate(wires):
    for j,(F,q) in enumerate(fibers):
        if q is None: continue
        t,_=match_input(W,F,c,n_*k0);eta[i,j]=abs(t[q])**2*F.power(q)/Pi
t_match=time.time()-t0
print(f"sections {t_sec:.1f}s, 64 junctions {t_match:.2f}s");print(np.round(100*eta,1))
json.dump({"conv":conv,"Rm":Rm.tolist(),"Rd":Rd.tolist(),"eta":np.where(np.isnan(eta),None,eta).tolist(),"t_sec":t_sec,"t_match":t_match},open("pmlfig2.json","w"))
