import time, numpy as np
from fdmm import *
from besselmm import PML
lam=0.633;k0=2*np.pi/lam;eps_ag=-18.30+0.48j;b1,b2,nsi=0.164,0.342,1.457
for h in (0.008,0.004):
    P=PML(1.2,0.4,6);r=grid(b1,b2,1.2,1.6,h,h,h,h);B=FEBasis(r,P,k0)
    t=time.time();W=FESection(B,lambda x:np.where(x<b1-1e-15,eps_ag,1.0));t_eig=time.time()-t
    F=FESection(B,lambda x:np.where(x<b2-1e-15,nsi**2,1.0))
    n=len(W.beta)
    t=time.time()
    for _ in range(20): O=overlap(W,F)
    t_ov=(time.time()-t)/20
    # "conventional": fields sampled on the same nodes, weighted dot product (lumped quadrature)
    w=np.gradient(B.r[1:])*B.r[1:]; inv=1/np.where(B.r[1:]<b1,eps_ag,1.0)
    t=time.time()
    for _ in range(20): Oq=(W.beta/k0)[:,None]*((W.C*(w*inv)[:,None]).T@F.C)
    t_q=(time.time()-t)/20
    t=time.time(); tt=match(W,F,0); t_m=time.time()-t
    print(f"h={h*1e3:g} nm, n={n}: eigensolve {t_eig:.2f}s | overlap C^T M C {1e3*t_ov:.1f} ms | same-grid weighted sum {1e3*t_q:.1f} ms | one junction solve {1e3*t_m:.1f} ms")
