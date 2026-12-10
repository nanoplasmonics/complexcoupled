import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
s=json.load(open("scan.json")); ns=complex(*s["ns"])
pts={int(r[0]):r[3]+1j*r[4] for r in s["rows"]}
ws={560:1.09447+0.00249j,580:1.09590+0.00271j,600:1.09804+0.00313j,620:1.10171+0.00412j,640:1.10954+0.00741j,660:1.13161+0.03299j,
    680:1.04346+0.03280j,700:1.06771+0.00658j,720:1.07587+0.00354j,740:1.07963+0.00269j,760:1.08178+0.00236j,780:1.08319+0.00220j,
    800:1.08420+0.00211j,820:1.08497+0.00206j,840:1.08560+0.00203j,860:1.08613+0.00201j,880:1.08660+0.00201j,900:1.08705+0.00201j,
    920:1.08748+0.00202j,940:1.08794+0.00204j,960:1.08844+0.00208j,980:1.08903+0.00213j,1000:1.08977+0.00222j}
pts.update({670:1.0835917403258848*(1+0.08173)}) if False else None
pts.update(ws)
pts.update({1280:1.0852016807016809+0.0019516358890860734j,1600:1.0824711121371084+0.0021289199468227825j,
            1920:1.0955651369478803+0.006640233607010526j,2560:1.084763877823937+0.001884624652130919j})
N=np.array(sorted(pts)); n=np.array([pts[k] for k in N])
fig,(ax,bx)=plt.subplots(2,1,figsize=(11,6.5),sharex=True)
ax.plot(N,(n**2).real-(ns**2).real,"o-",ms=3.5,color="k"); ax.axhline(0,color="0.6",lw=0.8)
ax.set_ylabel("Re ε_eff − exact"); ax.set_ylim(-0.11,0.13)
ax.set_title("Solved wire SPP, Bessel basis (a = 1.6 µm, PML 1.2–1.6 µm): ε_eff = n_eff² error, linear scale (existing runs only)",loc="left",fontsize=10)
bx.plot(N,(n**2).imag-(ns**2).imag,"o-",ms=3.5,color="#c53030"); bx.axhline(0,color="0.6",lw=0.8)
bx.set_ylabel("Im ε_eff − exact"); bx.set_xlabel("Bessel basis size N"); bx.set_ylim(-0.01,0.08)
for a_ in (ax,bx): a_.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("saw_eps.png",dpi=140)
