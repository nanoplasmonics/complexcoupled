import sys, numpy as np, warnings; warnings.filterwarnings("ignore")
sys.argv=["x","0.002"]
exec(open("refbasis.py").read().split('if __name__ == "__main__":')[0])
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
W=Sec(Mw,Kw,Mpw,R); p=int(np.argmin(abs(W.neff-ns)))
c=W.C[:,p]; c=c/abs(c).max(); a=abs(c)
nref=np.sqrt(lam_r.astype(complex))/k0; nref[(nref.real+nref.imag)<0]*=-1
kt=np.sqrt((1-lam_r/k0**2).astype(complex))*k0            # transverse wavenumber of reference mode
fig,(ax,bx)=plt.subplots(1,2,figsize=(12,4.3))
ax.semilogy(np.arange(a.size),a,".",ms=3,color="k")
ax.set_xlabel("empty-pipe mode index (ordered by Re β², i.e. increasing transverse order)"); ax.set_ylabel("|coefficient| (normalized)")
ax.set_title(f"(a) Ag-wire SPP in empty-pipe + PML modes ({a.size} modes, 2 nm grid)",loc="left",fontsize=10); ax.set_ylim(1e-8,2)
s=np.sort(a)[::-1]; cum=np.sqrt(np.cumsum(s**2)/np.sum(s**2))
bx.semilogy(np.arange(1,s.size+1),np.sqrt(np.maximum(1-cum**2,1e-30)),color="k")
bx.set_xlabel("number of coefficients kept, M (largest first)"); bx.set_ylabel("relative norm of the dropped part")
bx.set_title("(b) Truncation error vs M",loc="left",fontsize=10); bx.grid(alpha=0.3); bx.set_ylim(1e-8,1)
fig.tight_layout(); fig.savefig("spp_coeffs.png",dpi=140)
for t in (1e-2,1e-3,1e-4,1e-6): print(f"coefficients above {t:g}: {np.sum(a>t)}")
for e in (1e-2,1e-3,1e-4): print(f"M for dropped norm < {e:g}: {np.argmax(np.sqrt(np.maximum(1-cum**2,0))<e)+1}")
