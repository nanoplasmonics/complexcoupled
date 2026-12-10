import numpy as np
exec(open("union.py").read().split("for bw,bref,lab in")[0])
from scipy.linalg import eig
a,b=0.100,0.164; c_area=np.sqrt((a*a+b*b)/2); c_lin=(a+b)/2
def setup_ref(bw, epsref):
    r=grid(0.1, b2, rp, rp+d, h,h,h,h); r=np.unique(np.r_[r,a,b,c_area,c_lin]); B=FEBasis(r,P,k0)
    Mr,Kr,_=B.matrices(epsref); lr,Rm=eig(Kr,Mr); Rm=Rm/np.sqrt((Rm.T@Mr*Rm.T).sum(1))
    nref=np.sqrt(lr.astype(complex))/k0; nref[(nref.real+nref.imag)<0]*=-1
    Mw,Kw,Mpw=B.matrices(lambda x: np.where(x<bw-1e-15,eps_ag,1.0)); Mf,Kf,Mpf=B.matrices(lambda x: np.where(x<b2-1e-15,nsi**2,1.0))
    return B,Mr,Rm,nref,(Mw,Kw,Mpw),(Mf,Kf,Mpf)
refs={f"wire c={c_area*1e3:.0f} nm (equal area)": lambda x: np.where(x<c_area-1e-15,eps_ag,1.0),
      f"wire c={c_lin*1e3:.0f} nm (midpoint)":   lambda x: np.where(x<c_lin-1e-15,eps_ag,1.0),
      "averaged eps (shell 100-164 at (eps_Ag+1)/2)": lambda x: np.where(x<a-1e-15,eps_ag,np.where(x<b-1e-15,(eps_ag+1)/2,1.0))}
for name,f in refs.items():
    print("REFERENCE:",name)
    for bw in (a,b):
        B,Mr,Rm,nref,Wm,Fm=setup_ref(bw,f)
        keep=np.where(nref.real<3)[0]; keep=keep[np.argsort(abs(nref[keep]))]
        line=[]
        for K in (150,200,300,400,500):
            e=eta(B,Mr,Rm[:,np.sort(keep[:K])],Wm,Fm,bw); line.append(f"K{K}: {100*e[0]:.2f}/{100*e[1]:.2f}/{e[2]:.2f}%")
        full=eta(B,Mr,Rm,Wm,Fm,bw)
        print(f"  wire {bw*1e3:.0f} nm | "+" | ".join(line)+f" | full {100*full[0]:.2f}/{100*full[1]:.2f}",flush=True)
print("format: eta_analytic / eta_solved / SPP neff error")
