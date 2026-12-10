import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
s=json.load(open("scan.json")); ns=complex(*s["ns"]); R=np.array(s["rows"])
ex=[r for r in json.load(open("conv_800_960_1280_1600_1920_2560.json")) if r[0]>1000]
neff_ex={1280:1.0852016807016809+0.0019516358890860734j,1600:1.0824711121371084+0.0021289199468227825j,
         1920:1.0955651369478803+0.006640233607010526j,2560:1.084763877823937+0.001884624652130919j}
N=np.r_[R[:,0],[r[0] for r in ex]]; ea=np.r_[R[:,1],[r[1] for r in ex]]; en=np.r_[R[:,2],[r[2] for r in ex]]
ne=np.r_[R[:,3]+1j*R[:,4],[neff_ex[int(r[0])] for r in ex]]; err=abs(ne-ns)/abs(ns)*100
fig,(ax,bx)=plt.subplots(1,2,figsize=(12,4.3))
ax.axhspan(95,97,color="0.93",zorder=0)
ax.plot(N,100*ea,"o-",color="#2b6cb0",ms=4,label="analytic SPP injected")
ax.plot(N,100*en,"s-",color="#dd6b20",ms=4,label="SPP solved in basis")
ax.axhline(95,ls=":",color="0.4"); ax.set_ylim(93.5,98.5); ax.set_xlabel("Bessel basis size N"); ax.set_ylabel("η (%)")
ax.set_title("(a) Efficiency, Bessel (Lommel) basis, PML 1.2–1.6 µm",loc="left",fontsize=10); ax.legend(frameon=False,fontsize=9)
bx.semilogy(N,err,"o-",color="k",ms=4); bx.set_xlabel("Bessel basis size N"); bx.set_ylabel("|n_eff − exact| / |exact| (%)")
bx.set_title("(b) Solved wire SPP vs exact Sommerfeld mode",loc="left",fontsize=10)
for a_ in (ax,bx): a_.set_xlim(100,2700)
fig.tight_layout(); fig.savefig("bessel_conv.png",dpi=140)
print(list(zip(N.astype(int),np.round(100*ea,2),np.round(100*en,2),np.round(err,3))))
