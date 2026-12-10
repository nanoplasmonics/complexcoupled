import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from fdccmt import FD
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':12,'font.family':'DejaVu Sans'})
k=2*np.pi/1.55
for pml in [0,.05]:
 x=np.linspace(-.6,.6,61); y=np.linspace(-.6,.6,61); f=FD(x,y,(pml,pml),(pml,pml)); a=np.maximum(0,np.minimum(x[1:],.25)-np.maximum(x[:-1],-.25))/np.diff(x); b=np.maximum(0,np.minimum(y[1:],.11)-np.maximum(y[:-1],-.11))/np.diff(y); e=1.444**2+(3.476**2-1.444**2)*a[:,None]*b[None,:]; K,Y=f.ops(e,k)
 rows=[];cols=[];vals=[];off=nc=0
 for nx,ny,sign in [(f.nx,f.ny-1,1),(f.nx-1,f.ny,-1)]:
  for i in range((nx+1)//2):
   for j in range((ny+1)//2):
    if sign==-1 and (i==nx-1-i or j==ny-1-j): continue
    d={ii*ny+jj+off:a*b for ii,a in [(i,1),(nx-1-i,sign)] for jj,b in [(j,1),(ny-1-j,sign)]}
    for r,v in d.items(): rows.append(r);cols.append(nc);vals.append(v/np.sqrt(len(d)))
    nc+=1
  off+=nx*ny
 S=sp.csr_matrix((vals,(rows,cols)),shape=(off,nc)); A=K@Y; Ar=(S.T@K@S)@(S.T@Y@S); v,P=sla.eigs(Ar,k=10,sigma=(3.5*k)**2,tol=1e-10); ix=np.argsort(-v.real);v=v[ix];P=S@P[:,ix]; print('PML',pml,'DOF',off,nc,'indices',np.sqrt(v)/k,'residual',np.linalg.norm(A@P-P*v,axis=0)/np.linalg.norm(P*v,axis=0),flush=True)
 fig,axs=plt.subplots(2,5,figsize=(7,3.5),layout='constrained'); n=f.nx*(f.ny-1)
 for j,ax in enumerate(axs.flat):
  ex=P[:n,j].reshape(f.nx,f.ny-1)/.02; ey=P[n:,j].reshape(f.nx-1,f.ny)/.02; mag=np.sqrt(abs((ex[:-1]+ex[1:])/2)**2+abs((ey[:,:-1]+ey[:,1:])/2)**2); ax.imshow(mag.T/mag.max(),extent=[-.6,.6,-.6,.6],origin='lower',cmap='gray');ax.add_patch(plt.Rectangle((-.25,-.11),.5,.22,fill=False,edgecolor='orange'));ax.set_xticks([-.5,0,.5]);ax.set_yticks([-.5,0,.5]);ax.tick_params(labelsize=8)
 fig.savefig(f'symmetry_12_{pml}.png',dpi=180);plt.close(fig)
