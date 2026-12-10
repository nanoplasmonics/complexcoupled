import sys, time, json, numpy as np, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/complexcoupled")
from besselmm import *
lam=0.633;k0=2*np.pi/lam;eps=-18.30+0.48j;b1=0.164;b2=0.342;nsi=1.457
ns=sommerfeld_neff(b1,eps,1.0,k0,1.08+0.002j);nf=fiber_tm01_neff(b2,nsi,1.0,k0,1.13)
ms=spp_mode(b1,eps,1.0,k0,ns);mf=fiber_mode(b2,nsi,1.0,k0,nf);Hs=spp_H(b1,eps,1.0,k0,ns)
def run(rp,d,sig,dens):
    a=rp+d;N=int(round(dens*a));t0=time.time()
    Pin=analytic_power(Hs,lambda r:np.where(r<b1,eps,1.0),ns*k0,k0,[0,b1,rp])
    B=Basis(a,N);P=PML(rp,d,sig);m=pml_matrices(B,P)
    W=PMLSection(B,[b1],[eps,1],k0,P,m);F=PMLSection(B,[b2],[nsi**2,1],k0,P,m)
    c=project_closed(B,ms,rp,P);cf=project_closed(B,mf,rp,P)
    qf=pick_by_field(F,cf);pf=pick_by_field(W,c)
    qn=int(np.argmin(abs(F.neff-nf)));pn=int(np.argmin(abs(W.neff-ns)))
    t,_=match_input(W,F,c,ns*k0)
    ea_f=abs(t[qf])**2*F.power(qf)/Pin; ea_n=abs(t[qn])**2*F.power(qn)/Pin
    t2,_,_,_=match(W,F,pn); en_n=abs(t2[qn])**2*F.power(qn)/W.power(pn)
    r=dict(rp=rp,d=d,sig=sig,N=N,ea_field=ea_f,ea_neff=ea_n,en_neff=en_n,
           wire_neff=complex(W.neff[pn]),fib_neff=complex(F.neff[qn]),same_pick=(pf==pn and qf==qn),t=time.time()-t0)
    print(f"rp={rp} d={d} sig={sig} N={N}: analytic(field-pick)={100*ea_f:.2f} analytic(neff-pick)={100*ea_n:.2f} solved(neff-pick)={100*en_n:.2f} | wire neff {W.neff[pn]:.4f} fiber {F.neff[qn]:.4f} samepick={r['same_pick']} {r['t']:.0f}s",flush=True)
    return r
res=[]
for rp,d,sig in [(1.2,0.4,6),(1.2,0.4,3),(1.2,0.4,12),(2.0,0.6,6),(3.0,1.0,6)]:
    for dens in (400,500,600):
        res.append(run(rp,d,sig,dens))
        json.dump([{k:(str(v) if isinstance(v,complex) else v) for k,v in x.items()} for x in res],open("diag.json","w"),indent=1)
print("exact: SPP",ns,"TM01",nf)
