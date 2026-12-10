import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle, Polygon
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({"font.family":"serif","mathtext.fontset":"cm","font.size":11})
fig,ax=plt.subplots(figsize=(7.2,3.0))
k=0.35  # perspective: ellipse width / height
from matplotlib.patches import Arc
def cyl(z0,z1,r,c_lo,c_hi,cap,alpha=1.0,ec="0.25",zo=2):
    # viewed from the -z side: the left (near) cap is seen face-on, the right (far) end only as its outer arc
    grad=LinearSegmentedColormap.from_list("g",[c_lo,c_hi,c_lo])
    ax.add_patch(Ellipse((z1,0),2*k*r,2*r,fc=c_lo,ec="none",alpha=alpha,zorder=zo))
    im=ax.imshow(np.linspace(0,1,200)[:,None],extent=[z0,z1,-r,r],cmap=grad,aspect="auto",alpha=alpha,zorder=zo+0.1)
    body=Rectangle((z0,-r),z1-z0,2*r,fc="none",ec="none",zorder=zo); ax.add_patch(body); im.set_clip_path(body)
    ax.add_patch(Arc((z1,0),2*k*r,2*r,theta1=-90,theta2=90,color=ec,lw=0.8,zorder=zo+0.2))
    ax.plot([z0,z1],[r,r],color=ec,lw=0.8,zorder=zo+0.2); ax.plot([z0,z1],[-r,-r],color=ec,lw=0.8,zorder=zo+0.2)
    ax.add_patch(Ellipse((z0,0),2*k*r,2*r,fc=cap,ec=ec,lw=0.8,alpha=alpha,zorder=zo+0.3))
g=0.12
cyl(g,2.1,0.342*2.2,"#a9a9b4","#e8e8ee","#9a95c8",alpha=1.0,zo=2)   # silica fiber (behind)
cyl(-2.1,0.0,0.164*2.2,"#b8860b","#f5c542","#e0a820",zo=5)           # Ag wire, in front
# axis
ax.annotate("",xy=(2.45,0),xytext=(-2.45,0),arrowprops=dict(arrowstyle="-|>",lw=0.8,ls=(0,(5,3)),color="0.2"),zorder=1)
ax.text(2.48,0,"$z$",va="center"); 
ax.annotate("",xy=(-2.35,1.35),xytext=(-2.35,0),arrowprops=dict(arrowstyle="-|>",lw=0.8,color="0.2"))
ax.text(-2.42,1.38,r"$\rho$",ha="right",va="center")
# computational domain: dashed outline (PEC wall at rho=a), PML band
a=1.25; rp=0.95
ax.plot([-2.25,2.25],[a,a],color="#2a78d6",lw=1.1,ls="--",zorder=1)
ax.add_patch(Rectangle((-2.25,rp),4.5,a-rp,fc="#2a78d6",alpha=0.10,ec="none",zorder=0))
ax.text(2.2,(rp+a)/2,"PML",ha="right",va="center",fontsize=10,color="#1c5cab")
ax.text(2.2,a+0.06,r"PEC, $\rho=a$",ha="right",va="bottom",fontsize=10,color="#1c5cab")
ax.text(-1.05,-0.62,"Ag",ha="center",fontsize=11); ax.text(1.1,-1.02,r"SiO$_2$",ha="center",fontsize=11)
ax.annotate("",xy=(0,-0.95),xytext=(g,-0.95),arrowprops=dict(arrowstyle="<->",lw=0.7,color="0.2"))
ax.plot([0,0],[-0.85,-1.0],color="0.2",lw=0.6); ax.plot([g,g],[-0.85,-1.0],color="0.2",lw=0.6)
ax.text(g/2,-1.08,r"$g$",ha="center",va="top",fontsize=10)
ax.set_xlim(-2.6,2.65); ax.set_ylim(-1.3,1.55); ax.axis("off")
fig.tight_layout(); fig.savefig("geometry2.png",dpi=200,facecolor="white")
