import json, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
d=json.load(open("modes_closed.json")); rho=np.array(d["rho"]); dp=json.load(open("modes_pml.json")); rhop=np.array(dp["rho"])
ink="#2b2b28"; mut="#6b6a63"; grid="#e4e3dd"
C=["#2a78d6","#eb6834","#1baf7a","#eda100"]
plt.rcParams.update({"font.size":9.5,"axes.edgecolor":mut,"axes.labelcolor":ink,"xtick.color":mut,"ytick.color":mut,"axes.spines.top":False,"axes.spines.right":False})
cmap=LinearSegmentedColormap.from_list("b",["#ffffff","#cde2fb","#86b6ef","#3987e5","#256abf","#104281","#0d366b"])
fig,ax=plt.subplots(2,3,figsize=(13,8))
b1,b2=0.164,0.342
def xs(a,E2,R,title):
    L=0.8; x=np.linspace(-L,L,400); X,Y=np.meshgrid(x,x); r=np.hypot(X,Y)
    I=np.interp(r,rho,np.array(E2)); I/=I.max()
    a.imshow(I,extent=[-L*1e3,L*1e3,-L*1e3,L*1e3],origin="lower",cmap=cmap,vmin=0,vmax=1)
    a.add_patch(plt.Circle((0,0),R*1e3,fill=False,ec="#eb6834",lw=1.2,ls="--"))
    a.set_title(title,fontsize=10,color=ink,loc="left"); a.set_xlabel("x (nm)"); a.set_ylabel("y (nm)")
    for s in a.spines.values(): s.set_visible(False)
ns=d["spp"]["neff"]
xs(ax[0,0],d["spp"]["E2"],b1,f"(a) SPP on Ag wire, |E|²\n$n_{{eff}}$ = {ns[0]:.4f} + {ns[1]:.4f}i  (dashed: wire, r=164 nm)")
xs(ax[0,1],d["tm01"]["E2"],b2,f"(b) TM$_{{01}}$ of silica fiber, |E|²\n$n_{{eff}}$ = {d['tm01']['neff']:.4f}  (dashed: fiber, r=342 nm)")
a=ax[0,2]
for key,col,lab in [("spp",C[0],"SPP (wire)"),("tm01",C[1],"TM$_{01}$ (fiber)")]:
    E=np.sqrt(np.array(d[key]["E2"])); a.plot(rho*1e3,E/E.max(),color=col,lw=2,label=lab)
a.axvline(164,color=C[0],ls=":",lw=1); a.axvline(342,color=C[1],ls=":",lw=1)
a.text(168,0.93,"wire\nedge",fontsize=8,color=mut); a.text(346,0.93,"fiber\nedge",fontsize=8,color=mut)
a.set_xlim(0,900); a.set_xlabel("ρ (nm)"); a.set_ylabel("|E| (normalized)")
a.set_title("(c) Radial |E| profiles",fontsize=10,color=ink,loc="left"); a.legend(frameon=False,loc="upper right"); a.grid(color=grid)
a=ax[1,0]
for i,m in enumerate(d["eva"]):
    H=np.array(m["H"]); a.plot(rho*1e3,H/np.max(abs(H)),color=C[i],lw=1.8,label=f"$n_{{eff}}$ = {m['neff']:.2f}i")
a.axvline(342,color=mut,ls=":",lw=1); a.axvline(164,color=mut,ls=":",lw=1)
a.set_xlim(0,900); a.set_xlabel("ρ (nm)"); a.set_ylabel("$H_\\phi$ (normalized)")
a.set_title("(d) Fiber-side evanescent modes with the largest\namplitudes (decay within tens of nm of the interface)",fontsize=10,color=ink,loc="left")
a.legend(frameon=True,facecolor="white",edgecolor="none",framealpha=0.95,fontsize=8.5,loc="lower right"); a.grid(color=grid)
a=ax[1,1]
for i,m in enumerate(d["rad"]):
    H=np.array(m["H"]); a.plot(rho*1e3,H/np.max(abs(H)),color=C[i],lw=1.6,label=f"$n_{{eff}}$ = {m['neff']:.3f},  {100*m['w']:.2f}% of power")
a.axvline(342,color=mut,ls=":",lw=1)
a.set_xlim(0,1200); a.set_xlabel("ρ (nm)"); a.set_ylabel("$H_\\phi$ (normalized)")
a.set_title(f"(e) Fiber-side radiation modes (strongest three;\nall radiation together: {100*d['radtot']:.1f}% of power)",fontsize=10,color=ink,loc="left")
a.legend(frameon=False,fontsize=8,loc="lower right"); a.grid(color=grid)
a=ax[1,2]
Hi=np.array(d["Hinc"]); n=Hi.max()
a.plot(rho*1e3,Hi/n,color=C[0],lw=2,label="Incident SPP")
a.plot(rho*1e3,np.array(d["HTM01"])/n,color=C[1],lw=2,label="Transmitted TM$_{01}$ part alone")
a.plot(rho*1e3,np.array(d["HT"])/n,color=ink,lw=1.4,ls="--",label="Full transmitted field, closed pipe")
a.plot(rhop*1e3,np.array(dp["HT"])/np.max(dp["Hinc"]),color="#1baf7a",lw=1.6,ls=":",label="Full transmitted field, PML")
a.axvline(164,color=mut,ls=":",lw=1); a.axvline(342,color=mut,ls=":",lw=1)
a.set_xlim(0,900); a.set_xlabel("ρ (nm)"); a.set_ylabel("|$H_\\phi$| at z = 0 (incident peak = 1)")
a.set_title("(f) |$H_\\phi$| at z = 0, closed pipe and PML: peaks\nacross the wire end face (ρ ≈ 115 nm)",fontsize=10,color=ink,loc="left")
a.legend(frameon=False,fontsize=8.5,loc="upper right"); a.grid(color=grid)
fig.tight_layout(); fig.savefig("modes_figure.png",dpi=160)
