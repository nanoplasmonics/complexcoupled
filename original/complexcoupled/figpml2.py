import json, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
d=json.load(open("pmlfig2.json")); cv=np.array(d["conv"]); cv=cv[cv[:,0]>=240]
ink="#2b2b28"; mut="#6b6a63"; grid="#e4e3dd"
plt.rcParams.update({"font.size":10,"axes.edgecolor":mut,"axes.labelcolor":ink,"xtick.color":mut,"ytick.color":mut,"axes.spines.top":False,"axes.spines.right":False})
fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.3),gridspec_kw={"width_ratios":[1,1.1]})
ax.axhspan(95,97,color="#f0efec",zorder=0)
ax.plot(cv[:,0],100*cv[:,1],"-o",color="#2a78d6",lw=2,ms=6,label="SPP injected analytically")
ax.plot(cv[:,0],100*cv[:,2],"--s",color="#eb6834",lw=1.8,ms=6,label="SPP solved numerically")
for y,l in [(95,"FDTD [21] (95%)"),(91.1,"two-mode overlap, analytic fields (91%)"),(87,"two-mode matching [21] (87%)")]:
    ax.axhline(y,color=mut,lw=1,ls=":"); ax.text(650,y-0.2,l,ha="right",va="top",fontsize=8.5,color=mut)
ax.text(250,97.1,"96 ± 1%",fontsize=8.5,color=mut,va="bottom")
ax.set_ylim(85.5,98.5); ax.set_xlim(220,660)
ax.set_xlabel("Number of basis modes, N"); ax.set_ylabel("Conversion efficiency η (%)")
ax.set_title("(a) Convergence with PML (a = 1.6 µm, PML from 1.2 µm)",fontsize=10,color=ink,loc="left")
ax.grid(axis="y",color=grid); ax.legend(frameon=False,fontsize=8.5,loc="lower left",bbox_to_anchor=(0,0.14))
eta=np.array([[np.nan if v is None else v for v in r] for r in d["eta"]],float)*100
Rm=np.array(d["Rm"])*1000; Rd=np.array(d["Rd"])*1000
cmap=LinearSegmentedColormap.from_list("b",["#cde2fb","#86b6ef","#3987e5","#256abf","#104281","#0d366b"])
im=bx.pcolormesh(Rd,Rm,eta,cmap=cmap,shading="nearest",vmin=35,vmax=96,edgecolors="white",linewidth=1.5)
for i in range(len(Rm)):
    for j in range(len(Rd)):
        if not np.isnan(eta[i,j]): bx.text(Rd[j],Rm[i],f"{eta[i,j]:.0f}",ha="center",va="center",fontsize=7.5,color="white" if eta[i,j]>70 else ink)
bx.plot(342,164,marker="*",ms=16,mfc="none",mec="#eb6834",mew=2)
bx.axvspan(181,218,color="#f3f2ee"); bx.text(200,170,"TM₀₁\ncut off",ha="center",fontsize=8,color=mut)
bx.set_xlabel("Fiber radius (nm)"); bx.set_ylabel("Wire radius (nm)")
bx.set_title(f"(b) η (%) with PML, N = 320: 16 eigensolves, 64 junctions in {d['t_match']:.1f} s\n☆ = optimum of [21] (164 nm, 342 nm)",fontsize=10,color=ink,loc="left")
cb=fig.colorbar(im,ax=bx,shrink=0.85); cb.set_label("η (%)",color=ink); cb.outline.set_visible(False)
fig.tight_layout(); fig.savefig("fig2_pml.png",dpi=160)
