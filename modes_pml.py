import numpy as np, warnings, json; warnings.filterwarnings("ignore")
from besselmm import *
lam=0.633;k0=2*np.pi/lam;eps=-18.30+0.48j;b1=0.164;b2=0.342;nsi=1.457
rp,d,N=1.2,0.4,320
B=Basis(rp+d,N);P=PML(rp,d,6);m=pml_matrices(B,P)
ns=sommerfeld_neff(b1,eps,1.0,k0,1.08+0.002j);nf=fiber_tm01_neff(b2,nsi,1.0,k0,1.13)
ms=spp_mode(b1,eps,1.0,k0,ns);mf=fiber_mode(b2,nsi,1.0,k0,nf);Hs=spp_H(b1,eps,1.0,k0,ns)
W=PMLSection(B,[b1],[eps,1],k0,P,m);F=PMLSection(B,[b2],[nsi**2,1],k0,P,m)
c=project_closed(B,ms,rp,P);cf=project_closed(B,mf,rp,P);q=pick_by_field(F,cf);p=pick_by_field(W,c)
Pin=analytic_power(Hs,lambda r:np.where(r<b1,eps,1.0),ns*k0,k0,[0,b1,rp])
t,r=match_input(W,F,c,ns*k0)
Pf=np.array([F.power(j) for j in range(N)]); Pw=np.array([W.power(j) for j in range(N)])
wt=abs(t)**2*abs(F.Nmode)/(2*Pin)        # amplitude weight (as before)
pw=abs(t)**2*Pf/Pin                       # power share in physical region
eta=pw[q]; R=abs(r[p])**2*Pw[p]/Pin
evan=[j for j in np.argsort(-wt) if j!=q and F.neff[j].imag>abs(F.neff[j].real)][:4]
rad=[j for j in range(N) if j!=q and abs(F.neff[j].real)>=F.neff[j].imag]
radtot=float(sum(pw[j] for j in rad)); rad=sorted(rad,key=lambda j:-pw[j])
print(f"PML: eta={100*eta:.2f}%  R(SPP)={100*R:.2f}%")
# NOTE: individual PML-mode amplitudes are ill-conditioned (near exceptional points),
# so per-mode powers are not meaningful here; only eta, R and the total H_phi are used.
rho=np.linspace(1e-4,1.15,1400); J1=jv(1,np.outer(rho,B.k))
ew=lambda x:np.where(x<b1,eps,1.0); ef=lambda x:np.where(x<b2,nsi**2,1.0)
beta=ns*k0;pm=np.sqrt(beta**2-k0**2*eps);pd=np.sqrt(beta**2-k0**2)
Hsp=Hs(rho);Ezs=(1j/(k0*ew(rho)))*np.where(rho<b1,pm*iv(0,pm*rho)/iv(1,pm*b1),-pd*kv(0,pd*rho)/kv(1,pd*b1))
u=k0*np.sqrt(nsi**2-nf**2);wq=k0*np.sqrt(nf**2-1);Hfa=fiber_H(b2,nsi,1.0,k0,nf)(rho)
Ezf=(1j/(k0*ef(rho)))*np.where(rho<b2,u*jv(0,u*rho)/jv(1,u*b2),-wq*kv(0,wq*rho)/kv(1,wq*b2))
H1=J1@F.C[:,q]
out={"rho":rho.tolist(),
 "spp":{"E2":(abs(ns*Hsp/ew(rho))**2+abs(Ezs)**2).tolist(),"neff":[ns.real,ns.imag]},
 "tm01":{"E2":(abs(nf*Hfa/ef(rho))**2+abs(Ezf)**2).tolist(),"neff":nf},
 "HT":np.abs(J1@(F.C@t)).tolist(),"HTM01":np.abs(H1*t[q]).tolist(),"Hinc":np.abs(Hsp).tolist(),
 "eva":[{"H":(J1@F.C[:,j]).real.tolist(),"neff":F.neff[j].imag,"w":float(wt[j])} for j in evan],
 "rad":[{"H":(J1@F.C[:,j]).real.tolist(),"neff":F.neff[j].real,"w":float(pw[j])} for j in rad[:3]],
 "radtot":radtot}
json.dump(out,open("modes_pml.json","w"))
HT=np.abs(J1@(F.C@t)); i=np.argmax(HT)
print(f"PML: |H_phi| at the junction peaks at {HT[i]/np.abs(Hsp).max():.2f}x the incident maximum, rho = {1000*rho[i]:.0f} nm")
print("condition number of the fiber-section eigenvector matrix: %.1e" % np.linalg.cond(F.C))
