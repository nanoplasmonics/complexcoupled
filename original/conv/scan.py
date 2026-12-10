import sys, json, numpy as np, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/complexcoupled")
from besselmm import *
lam=0.633;k0=2*np.pi/lam;eps=-18.30+0.48j;b1=0.164;b2=0.342;nsi=1.457
rp,d=1.2,0.4
ns=sommerfeld_neff(b1,eps,1.0,k0,1.08+0.002j);nf=fiber_tm01_neff(b2,nsi,1.0,k0,1.13)
ms=spp_mode(b1,eps,1.0,k0,ns);mf=fiber_mode(b2,nsi,1.0,k0,nf);Hs=spp_H(b1,eps,1.0,k0,ns)
Pin=analytic_power(Hs,lambda r:np.where(r<b1,eps,1.0),ns*k0,k0,[0,b1,rp])
out=[]
for N in list(range(160,1361,40))+[1600,1920,2240,2560]:
    B=Basis(rp+d,N);P=PML(rp,d,6);m=pml_matrices(B,P)
    W=PMLSection(B,[b1],[eps,1],k0,P,m);F=PMLSection(B,[b2],[nsi**2,1],k0,P,m)
    c=project_closed(B,ms,rp,P);cf=project_closed(B,mf,rp,P);q=pick_by_field(F,cf);p=pick_by_field(W,c)
    t,_=match_input(W,F,c,ns*k0); ea=abs(t[q])**2*F.power(q)/Pin
    t2,_,_,_=match(W,F,p); en=abs(t2[q])**2*F.power(q)/W.power(p)
    out.append([N,ea,en,W.neff[p].real,W.neff[p].imag]); print(N,round(100*ea,2),round(100*en,2),W.neff[p],flush=True)
    json.dump({"ns":[ns.real,ns.imag],"rows":out},open("scan.json","w"))
