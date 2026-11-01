import numpy as np, warnings, json; warnings.filterwarnings("ignore")
from besselmm import *
lam=0.633; k0=2*np.pi/lam; eps=-18.30+0.48j; b1=0.164; b2=0.342; nsi=1.457
ns=sommerfeld_neff(b1,eps,1.0,k0,1.08+0.002j); nf=fiber_tm01_neff(b2,nsi,1.0,k0,1.13)
Hs=spp_H(b1,eps,1.0,k0,ns)
a,N=3.0,600
B=Basis(a,N); W=Section(B,[b1],[eps,1],k0); F=Section(B,[b2],[nsi**2,1],k0)
c=project(B,Hs,[0,b1,a]); P=analytic_power(Hs,lambda r:np.where(r<b1,eps,1.0),ns*k0,k0,[0,b1,a])
t,r=match_input(W,F,c,ns*k0)
# weight of each transmitted mode: |t|^2 * |N| / Pinc-ish  (power-like)
wt=abs(t)**2*abs(F.Nmode)/(2*P)
wr=abs(r)**2*abs(W.Nmode)/(2*P)
q=F.pick(nf)
print("TM01",F.neff[q],wt[q])
o=np.argsort(-wt)[:10]
for j in o: print("F",j,np.round(F.neff[j],4),round(wt[j],4))
o=np.argsort(-wr)[:8]
for j in o: print("W",j,np.round(W.neff[j],4),round(wr[j],4))
rad=[j for j in range(N) if abs(F.neff[j].imag)<1e-8 and 0<F.neff[j].real<1]
rad=sorted(rad,key=lambda j:-wt[j]); print("radiation total power",sum(wt[j] for j in rad))
for j in rad[:5]: print("rad",np.round(F.neff[j],4),round(wt[j],5))
eva=[j for j in np.argsort(-wt) if F.neff[j].real<1e-8 and F.neff[j].imag>0][:4]
rho=np.linspace(1e-4,1.2,1500)
def fields(s,cvec,beta,epsf):
    H=jv(1,np.outer(rho,B.k))@cvec
    Ez=(1j/(k0*epsf(rho)))*(jv(0,np.outer(rho,B.k))@(B.k*cvec))
    Er=(beta/k0)*H/epsf(rho); return H,Er,Ez
ew=lambda r:np.where(r<b1,eps,1.0); ef=lambda r:np.where(r<b2,nsi**2,1.0)
# analytic SPP fields
beta=ns*k0; pm=np.sqrt(beta**2-k0**2*eps); pd=np.sqrt(beta**2-k0**2)
Hspp=Hs(rho); Ezspp=(1j/(k0*ew(rho)))*np.where(rho<b1,pm*iv(0,pm*rho)/iv(1,pm*b1),-pd*kv(0,pd*rho)/kv(1,pd*b1))
Erspp=(ns)*Hspp/ew(rho)
H1,Er1,Ez1=fields(F,F.C[:,q],F.beta[q],ef)
HT=jv(1,np.outer(rho,B.k))@(F.C@t)
out={"rho":rho.tolist(),
 "spp":{"H":np.abs(Hspp).tolist(),"E2":(abs(Erspp)**2+abs(Ezspp)**2).tolist(),"neff":[ns.real,ns.imag]},
 "tm01":{"H":(H1*t[q]).real.tolist(),"E2":(abs(Er1)**2+abs(Ez1)**2).tolist(),"neff":nf},
 "HT":np.abs(HT).tolist(),"HTM01":np.abs(H1*t[q]).tolist(),"Hinc":np.abs(Hspp).tolist(),
 "eva":[{"H":(jv(1,np.outer(rho,B.k))@F.C[:,j]).real.tolist(),"neff":F.neff[j].imag,"w":wt[j]} for j in eva],
 "rad":[{"H":(jv(1,np.outer(rho,B.k))@F.C[:,j]).real.tolist(),"neff":F.neff[j].real,"w":wt[j]} for j in rad[:3]],
 "radtot":sum(wt[j] for j in rad)}
json.dump(out,open("modes_closed.json","w"))
# analytic TM01 fields (cleaner than the basis version for plotting)
u=k0*np.sqrt(nsi**2-nf**2); wq=k0*np.sqrt(nf**2-1)
Hfa=fiber_H(b2,nsi,1.0,k0,nf)(rho)
Ezf=(1j/(k0*ef(rho)))*np.where(rho<b2,u*jv(0,u*rho)/jv(1,u*b2),-wq*kv(0,wq*rho)/kv(1,wq*b2))
Erf=nf*Hfa/ef(rho)
out["tm01"]["E2"]=(abs(Erf)**2+abs(Ezf)**2).tolist()
json.dump(out,open("modes_closed.json","w"))
