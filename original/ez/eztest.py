import sys, json, numpy as np
sys.path[:0] = ['/home/claude/complexcoupled', '/home/claude/conv']
from scipy.special import jv, jn_zeros
from scipy.linalg import eig
from besselmm import PML
from fdmm import grid, FEBasis, FESection
lam=0.633; k0=2*np.pi/lam; eag=-18.30+0.48j; b1=0.164; rp,d,sig=1.2,0.4,6; a=rp+d
P=PML(rp,d,sig)
def epsm(r): return np.where(r<b1,eag,1.0+0j)
# reference: fine FE grid
B=FEBasis(grid(b1,0.342,rp,a,0.0005,0.005,0.002,0.001),P,k0); S=FESection(B,epsm)
ee=(S.beta/k0)**2; eref=ee[np.argmin(abs(ee-1.17))]; print('ref eps_eff',eref)
# quadrature
gx,gw=np.polynomial.legendre.leggauss(8)
def panels(x0,x1,h):
    n=max(1,int(np.ceil((x1-x0)/h))); e=np.linspace(x0,x1,n+1); r=[];w=[]
    for i in range(n):
        hh=e[i+1]-e[i]; r.append(e[i]+(gx+1)/2*hh); w.append(gw*hh/2)
    return np.concatenate(r),np.concatenate(w)
r,w=map(np.concatenate,zip(panels(0,b1,0.0015),panels(b1,rp,0.0015),panels(rp,a,0.0015)))
pml=r>rp; s,rt=P.s(r),P.rt(r); em=epsm(r)
er=np.where(pml,(rt/r)/s,em); ez=np.where(pml,s*rt/r,em); mu=np.where(pml,s*r/rt,1)
wr=w*r
def pick(lmb):
    e=lmb/k0**2; ok=np.isfinite(e)&(abs(e)>1e-6); e=e[ok]; return e[np.argmin(abs(e-eref))]
out={'N':[],'H':[],'E':[]}
for N in list(range(40,201,10))+list(range(220,801,20)):
    k=jn_zeros(0,N)/a; J1=jv(1,np.outer(k,r)); J0=jv(0,np.outer(k,r))
    # H_phi formulation: K c = b^2 M c ; (1/rho)(rho J1)' = k J0
    C=k[:,None]*J0
    M=(J1/er*wr)@J1.T; K=k0**2*(J1*mu*wr)@J1.T-(C/ez*wr)@C.T
    eH=pick(eig(K,M,right=False))
    # E formulation: u=E_rho basis J1/eps_mat, v (E_z) basis J0, v' = -k J1
    U=J1/em; V=J0; Vp=-k[:,None]*J1
    Buu=(U/mu*wr)@U.T; Buv=-(U/mu*wr)@Vp.T; Bvu=(Vp/mu*wr)@U.T
    Bvv=-(Vp/mu*wr)@Vp.T+k0**2*(V*ez*wr)@V.T
    A=np.zeros((2*N,2*N),complex); A[:N,:N]=k0**2*(U*er*wr)@U.T
    Bm=np.block([[Buu,Buv],[Bvu,Bvv]])
    eE=pick(eig(A,Bm,right=False))
    out['N'].append(N); out['H'].append([eH.real,eH.imag]); out['E'].append([eE.real,eE.imag])
    print(N, abs(eH-eref)/abs(eref), abs(eE-eref)/abs(eref), flush=True)
out['ref']=[eref.real,eref.imag]; json.dump(out,open('ez.json','w'))
