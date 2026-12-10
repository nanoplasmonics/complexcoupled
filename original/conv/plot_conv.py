import json, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
s=json.load(open("scan.json")); ns=complex(*s["ns"]); R=np.array(s["rows"])
extra=json.load(open("conv_800_960_1280_1600_1920_2560.json"))
ex=np.array([[r[0],r[1],r[2]] for r in extra if r[0]>1000])
NB=np.r_[R[:,0],ex[:,0]]; eaB=np.r_[R[:,1],ex[:,1]]; enB=np.r_[R[:,2],ex[:,2]]
errB=abs(R[:,3]+1j*R[:,4]-ns)/abs(ns)*100
F=np.array(json.load(open("fd_conv.json")))   # f, nodes, Re, Im, ea, en
errF=abs(F[:,2]+1j*F[:,3]-ns)/abs(ns)*100
blue,orange="#2b6cb0","#dd6b20"
fig,(ax,bx)=plt.subplots(1,2,figsize=(12,4.6))
ax.axhspan(95,97,color="0.93",zorder=0)
ax.plot(NB,100*eaB,"o-",color=blue,ms=3.5,lw=1,alpha=0.45,label="Bessel basis, analytic SPP")
ax.plot(NB,100*enB,"s-",color=orange,ms=3.5,lw=1,alpha=0.45,label="Bessel basis, solved SPP")
ax.plot(F[:,1],100*F[:,4],"o-",color=blue,ms=6,lw=2.2,label="Non-uniform grid, analytic SPP")
ax.plot(F[:,1],100*F[:,5],"s-",color=orange,ms=6,lw=2.2,label="Non-uniform grid, solved SPP")
ax.axhline(95,ls=":",color="0.4"); ax.text(2500,95.05,"FDTD 95%",ha="right",fontsize=8,color="0.3")
ax.set_xscale("log"); ax.set_xlabel("Number of basis functions (Bessel N, or grid nodes)")
ax.set_ylabel("Conversion efficiency η (%)"); ax.set_ylim(93.5,98.5)
ax.set_title("(a) Efficiency",loc="left",fontsize=11); ax.legend(fontsize=8,frameon=False,loc="lower right")
bx.semilogy(R[:,0],errB,"o-",color="0.5",ms=3.5,lw=1,label="Bessel basis")
bx.semilogy(F[:,1],errF,"o-",color="k",ms=6,lw=2.2,label="Non-uniform grid")
bx.set_xscale("log"); bx.set_xlabel("Number of basis functions (Bessel N, or grid nodes)")
bx.set_ylabel("Error in solved SPP n_eff (%)"); bx.set_title("(b) Solved wire plasmon vs exact Sommerfeld mode",loc="left",fontsize=11)
bx.legend(fontsize=8,frameon=False)
fig.suptitle("Ag wire (164 nm) → silica fibre (342 nm), λ = 633 nm, radial PML 1.2–1.6 µm. Grid: 1 nm in wire, 20 nm in air, 5 nm in PML at 316 nodes; all scaled together.",fontsize=9,y=0.995)
fig.tight_layout(); fig.savefig("convergence_compare.png",dpi=150)
