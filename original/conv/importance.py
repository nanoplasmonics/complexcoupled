import sys, numpy as np, warnings; warnings.filterwarnings("ignore")
sys.argv=["x","0.002"]
exec(open("refavg.py").read().split('if __name__ == "__main__":')[0])
from scipy.linalg import solve
Kall=R.shape[1]; RK=R
W=Sec(Mw,Kw,Mpw,RK); F=Sec(Mf,Kf,Mpf,RK)
c_inc=RK.T@Mr@u_spp
O=(W.beta/k0)[:,None]*(W.C.T@W.M@F.C); A=np.diag(F.Nm)+O.T@(O/W.Nm[:,None])
gE=ns*(c_inc@W.M@F.C); gH=(W.beta/k0)*(W.C.T@W.M@c_inc)
t=solve(A,gE+O.T@(gH/W.Nm))
c_int=F.C@t                               # total field at z=0 in reference coefficients
q=int(np.argmin(abs(F.neff-nf))); p=int(np.argmin(abs(W.neff-ns)))
c_tm=F.C[:,q]; c_sp=W.C[:,p]
def nrm(v): v=abs(v); return v/v.max()
imp=np.maximum.reduce([nrm(c_inc),nrm(c_int),nrm(c_tm),nrm(c_sp)])
nref=np.sqrt(lam_r.astype(complex))/k0; nref[(nref.real+nref.imag)<0]*=-1
order_imp=np.argsort(-imp)
print("top 15 reference modes by importance:")
for i in order_imp[:15]:
    print(f"  ref mode {i:4d}  n_eff={nref[i]:.4f}  imp={imp[i]:.3f}  |c_inc|={nrm(c_inc)[i]:.3f} |c_int|={nrm(c_int)[i]:.3f}")
for thr in (1e-2,1e-3,1e-4,1e-5,1e-6):
    print(f"modes with importance > {thr:g}: {np.sum(imp>thr)}")
# where do the important modes sit in the Re(beta^2) ordering?
print("ranks (Re beta^2 order) of the 50 most important:", sorted(order_imp[:50].tolist())[:50])
np.save("imp.npy",np.vstack([imp,nref.real,nref.imag]))
# rerun eta with importance-ranked subsets
def eta_idx(idx):
    RKs=R[:,idx]; W=Sec(Mw,Kw,Mpw,RKs); F=Sec(Mf,Kf,Mpf,RKs)
    c_inc=RKs.T@Mr@u_spp
    O=(W.beta/k0)[:,None]*(W.C.T@W.M@F.C); A=np.diag(F.Nm)+O.T@(O/W.Nm[:,None])
    gE=ns*(c_inc@W.M@F.C); gH=(W.beta/k0)*(W.C.T@W.M@c_inc)
    t=solve(A,gE+O.T@(gH/W.Nm))
    q=int(np.argmin(abs(F.neff-nf))); p=int(np.argmin(abs(W.neff-ns)))
    ea=abs(t[q])**2*F.power(q)/Pin
    ep=np.zeros(len(idx),complex); ep[p]=1; t2=solve(A,2*O.T@ep); en=abs(t2[q])**2*F.power(q)/W.power(p)
    return ea,en,W.neff[p],F.neff[q]
print("\nK | importance-ranked: eta_a eta_s SPP-err TM01 || Re(beta^2)-ranked: eta_a eta_s")
for K in (20,30,40,60,80,100,150,200):
    a1,s1,nw,nfq=eta_idx(np.sort(order_imp[:K])); a2,s2,_,_=eta_idx(np.arange(K))
    print(f"{K:4d} | {100*a1:6.2f} {100*s1:6.2f} {abs(nw-ns)/abs(ns)*100:6.3f}% {nfq.real:.5f} || {100*a2:7.2f} {100*s2:7.2f}")
