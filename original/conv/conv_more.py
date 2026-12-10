import sys, time, json, numpy as np, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/complexcoupled")
from besselmm import *
lam=0.633;k0=2*np.pi/lam;eps=-18.30+0.48j;b1=0.164;b2=0.342;nsi=1.457
rp,d=1.2,0.4
ns=sommerfeld_neff(b1,eps,1.0,k0,1.08+0.002j);nf=fiber_tm01_neff(b2,nsi,1.0,k0,1.13)
ms=spp_mode(b1,eps,1.0,k0,ns);mf=fiber_mode(b2,nsi,1.0,k0,nf);Hs=spp_H(b1,eps,1.0,k0,ns)
Pin=analytic_power(Hs,lambda r:np.where(r<b1,eps,1.0),ns*k0,k0,[0,b1,rp])
Ns=[int(x) for x in sys.argv[1:]]
out=[]
for N in Ns:
    t0=time.time()
    B=Basis(rp+d,N);P=PML(rp,d,6);m=pml_matrices(B,P)
    W=PMLSection(B,[b1],[eps,1],k0,P,m);F=PMLSection(B,[b2],[nsi**2,1],k0,P,m)
    c=project_closed(B,ms,rp,P);cf=project_closed(B,mf,rp,P);q=pick_by_field(F,cf);p=pick_by_field(W,c)
    t,_=match_input(W,F,c,ns*k0); ea=abs(t[q])**2*F.power(q)/Pin
    t2,_,_,_=match(W,F,p); en=abs(t2[q])**2*F.power(q)/W.power(p)
    nW=W.beta[p]/k0 if hasattr(W,"beta") else None
    out.append([N,float(ea),float(en),time.time()-t0])
    print(N, round(100*ea,3), round(100*en,3), f"{time.time()-t0:.1f}s", "neff_num", nW, flush=True)
    json.dump(out,open(f"conv_{'_'.join(sys.argv[1:])}.json","w"))
print("analytic neff", ns)
