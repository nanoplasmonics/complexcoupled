import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
fig,ax=plt.subplots(figsize=(10,5.2))
Ag="#9aa3ad"; SiO2="#bfe0f2"; AIR="white"; PML="#d9d9d9"
b1,b2,rp,a=0.164,0.342,1.2,1.6; L=1.6
# r on vertical axis (0..a), z horizontal; wire z<0, fiber z>0
ax.add_patch(Rectangle((-L,0),L,b1,fc=Ag,ec="k",lw=0.8))
ax.add_patch(Rectangle((0,0),L,b2,fc=SiO2,ec="k",lw=0.8))
ax.add_patch(Rectangle((-L,rp),2*L,a-rp,fc=PML,ec="none"))
ax.plot([-L,L],[a,a],"k",lw=2.5)
ax.axvline(0,color="crimson",ls="--",lw=1.2)
ax.text(-L/2,b1/2,"Ag wire, R = 164 nm\nε = −18.30 + 0.48i",ha="center",va="center",fontsize=9)
ax.text(L/2,b2/2,"silica fibre, R = 342 nm\nn = 1.457",ha="center",va="center",fontsize=9)
ax.text(0,0.75,"air",ha="center",fontsize=10)
ax.text(0,(rp+a)/2,"radial PML, 1.2–1.6 µm  (σ₀ = 6, quadratic)",ha="center",va="center",fontsize=9)
ax.text(L-0.05,a+0.04,"PEC wall at a = 1.6 µm (basis: J₁(k_m ρ), J₀(k_m a) = 0)",ha="right",fontsize=9)
ax.text(0.03,1.05,"junction z = 0",color="crimson",fontsize=9)
ax.text(-L+0.05,1.05,"semi-infinite wire section",fontsize=9); ax.text(L-0.05,1.05,"semi-infinite fibre section",fontsize=9,ha="right")
ax.annotate("incident SPP →",(-0.25,b1+0.05),(-1.1,b1+0.05),arrowprops=dict(arrowstyle="->"),va="center",fontsize=9)
ax.set_xlim(-L,L); ax.set_ylim(0,1.75); ax.set_xlabel("z (µm, schematic)"); ax.set_ylabel("ρ (µm, to scale)")
ax.set_title("Junction geometry used for Fig. 2(a)   λ = 633 nm, TM₀ (H_φ)",loc="left",fontsize=11)
ax.text(1.62,0.02,"N = 640 → basis node spacing a/N = 2.5 nm\nAg skin depth ≈ 23 nm; H′ jumps ×ε at ρ = 164 nm",fontsize=8.5,ha="right",va="bottom",
        bbox=dict(fc="white",ec="0.7"))
fig.tight_layout(); fig.savefig("junction_geom.png",dpi=150)
