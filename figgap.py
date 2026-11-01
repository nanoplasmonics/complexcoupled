import json, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
d=json.load(open("gap.json")); g=1000*np.array(d["gap"]); e=100*np.array(d["eta"])
ink="#2b2b28"; mut="#6b6a63"; grid="#e4e3dd"
plt.rcParams.update({"font.size":10,"axes.edgecolor":mut,"axes.labelcolor":ink,"xtick.color":mut,"ytick.color":mut,"axes.spines.top":False,"axes.spines.right":False})
fig,ax=plt.subplots(figsize=(7.2,4.3))
ax.plot(g,e,color="#2a78d6",lw=2.2,label="Three-layer Bessel-basis S-matrix (N = 480)")
ax.errorbar([50],[94.0],yerr=[[0],[1.0]],lolims=True,fmt="D",color="#eb6834",ms=7,capsize=0,label="Chen et al.: \"> 94%\" with a 50 nm gap (FDTD)")
ax.set_xlabel("Air gap between wire end and fiber (nm)"); ax.set_ylabel("Conversion efficiency η (%)")
ax.set_ylim(75,99); ax.grid(axis="y",color=grid); ax.legend(frameon=False,loc="lower left",fontsize=9)
ax.set_title(f"Ag wire | air gap | silica fiber, λ = 633 nm\n101 gap thicknesses in {d['t_sweep_fast']:.1f} s ({1e3*d['t_sweep_fast']/101:.0f} ms each) after a {d['t_setup_fast']:.1f} s setup",fontsize=10,color=ink,loc="left")
fig.tight_layout(); fig.savefig("gap_sweep.png",dpi=160)
