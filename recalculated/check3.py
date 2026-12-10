exec(open('modes_pml.py').read().split('t,r=match_input')[0])
from scipy.linalg import solve,schur,funm
# direct coefficient matching via matrix square root, avoiding ill-conditioned eigenvectors
from scipy.linalg import sqrtm
Y=[]
for S in (W,F):
 A=solve(S.M,S.K); Z=sqrtm(A); Y.append(S.M@Z/k0)
Yw,Yf=Y
h=solve(Yw+Yf,Yw@c+(ns)*W.M@c)
rho=np.linspace(.0001,1.15,1400);J=jv(1,np.outer(rho,B.k)); oldt,oldr=match_input(W,F,c,ns*k0)
for name,v in [('direct',h),('old',F.C@oldt)]:
 f=abs(J@v);i=f.argmax();print(name,f[i]/abs(Hs(rho)).max(),rho[i],flush=True)
print('residual',np.linalg.norm((Yw+Yf)@h-Yw@c-ns*W.M@c)/np.linalg.norm(ns*W.M@c))
print('sqrt residual',np.linalg.norm(Z@Z-A)/np.linalg.norm(A))
# guided-mode coefficient via left eigenvector (bilinear metric)
v=F.C[:,q]; amp=(v.T@F.M@h)/(v.T@F.M@v); print('direct eta',abs(amp)**2*F.power(q)/Pin)
