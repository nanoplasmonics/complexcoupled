import numpy as np, scipy.linalg as la, scipy.sparse as sp, scipy.sparse.linalg as sla
from fdccmt import FD
import sys
L=float(sys.argv[1]) if len(sys.argv)>1 else 1.2
k=2*np.pi/1.55;pml=0
x=np.linspace(-L/2,L/2,round(L/.02)+1);y=x.copy();f=FD(x,y,(pml,pml),(pml,pml))
exec(open('validate_12.py').read().split(' rows=[]')[1].split(' A=K@Y')[0].join(['rows=[]','']) if False else 'pass')
s=open('validate_12.py').read();exec('\n'.join(t[1:] for t in s[s.index(' rows=[]'):s.index('; A=K@Y')].splitlines()))
def ops(w):
 a=np.maximum(0,np.minimum(x[1:],w/2)-np.maximum(x[:-1],-w/2))/np.diff(x);b=np.maximum(0,np.minimum(y[1:],.11)-np.maximum(y[:-1],-.11))/np.diff(y);e=1.444**2+(3.476**2-1.444**2)*a[:,None]*b[None,:];return tuple(S.T@q@S for q in f.ops(e,k))
K,Y=ops(.5);A=K@Y;v,p=la.eig(A.toarray());ix=np.argsort(-v.real);v=v[ix];p=p[:,ix];j=0;h=Y@p;norm=np.sqrt(np.sum(p*h,axis=0));p=p/norm;h=h/norm;print('complete',len(v),'reference',np.sqrt(v[0])/k,flush=True)
widths=np.linspace(.45,.55,11);oo=[ops(w) for w in widths];aa=[a@b for a,b in oo];seeds=np.column_stack([(a-A)@p[:,0] for a in aa]);score=np.max(abs(h.T@seeds),axis=1)/np.maximum(abs(v-v[0]),1e-12);score[0]=np.inf;rank=np.argsort(-score);direct=[];coeff=[]
for a,b in oo:
 z,u=sla.eigs(a@b,k=1,sigma=v[0]);direct.append(np.sqrt(z[0])/k);u=u[:,0];u=u/np.sqrt(u.T@(b@u));coeff.append(abs(h.T@u))
ref=np.array(direct);cs=np.max(coeff,axis=0);cs[0]=np.inf;rank2=np.argsort(-cs);print('direct',ref,'perturbation top20',rank[:20]+1,'exact top20',rank2[:20]+1,flush=True)
for name,r in [('perturbation',rank),('exact',rank2)]:
 for n in [1,5,10,20,40,80,160,320]:
  pp=p[:,r[:n]];hh=h[:,r[:n]];g=pp.T@hh;hh=hh@la.inv(g);out=[]
  for a,b in oo:
   z=np.sqrt(la.eigvals((hh.T@(a@hh))@(pp.T@(b@pp))))/k;out.append(z[np.argmin(abs(z-ref[5]))])
  print(name,n,np.linalg.cond(g),max(abs(out-ref)),max(abs((np.real(out)-ref.real)/ref.real)),flush=True)
np.savez('pec_reselect.npz',v=v/k**2,score=score,cs=cs,rank=rank,rank2=rank2,ref=ref,widths=widths)
