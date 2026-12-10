exec(open('pec_reselect.py').read().split('K,Y=ops(.5);A=')[0])
from time import perf_counter
for lam in [1578,1550]:
 start=perf_counter();k=2*np.pi/(lam/1000);mm=[]
 for width in [.540,.464]:
  a,b=ops(width);v,u=la.eig((a@b).toarray());ix=np.argsort(-v.real);v=v[ix];u=u[:,ix];beta=np.sqrt(v.astype(complex));beta=np.where(beta.imag<-1e-9,-beta,beta);t=(b@u)/beta;mm.append((u,t,beta));print(lam,width,len(v),beta[0]/k,perf_counter()-start,flush=True)
 N=len(v);I=np.eye(N);O=np.zeros((N,N));u,t,bw=mm[0];v,w,bn=mm[1];X=la.solve(u,v);Y=la.solve(t,w);D=la.solve(X+Y,I);r=(X-Y)@D;tl=2*D;tr=2*X@D@Y;rr=2*D@Y-I
 # reverse interface swaps ports; cascade propagation and interfaces
 def star(a,b):
  a11,a12,a21,a22=a;b11,b12,b21,b22=b;F=la.lu_factor(I-a22@b11);x=la.lu_solve(F,a21);y=la.lu_solve(F,a22@b12);return a11+a12@b11@x,a12@(b12+b11@y),b21@x,b22+b21@y
 pw=np.exp(1j*bw*.164);pn=np.exp(1j*bn*.164);a=(pw[:,None]*r*pw[None,:],pw[:,None]*tr,tl*pw[None,:],rr);a=(a[0],a[1]*pn[None,:],pn[:,None]*a[2],pn[:,None]*a[3]*pn[None,:]);a,b,c,d=star(a,(rr,tl,tr,r));print('cascade',perf_counter()-start,flush=True)
 # Block elimination at shift -1, without forming dense 3540-square matrices.
 F=la.lu_factor(I+b); G=la.lu_solve(F,a); H=la.lu_factor(c+I-d@G); print('factorized',perf_counter()-start,flush=True)
 def mv(q):
  x,y=q[:N],q[N:]; z=la.lu_solve(F,a@x+b@y); h=la.lu_solve(H,x-d@z); return np.r_[h,z-G@h]
 op=sla.LinearOperator((2*N,2*N),matvec=mv,dtype=np.complex128)
 z,V=sla.eigs(op,k=2,which='LM',tol=1e-8,ncv=12,maxiter=20,v0=np.r_[1.,np.zeros(2*N-1)].astype(complex));z=1/z-1
 for j,zz in enumerate(z):
  x,y=V[:N,j],V[N:,j];res=np.linalg.norm(np.r_[c@x+d@y-zz*x,y-zz*(a@x+b@y)]);print('RESULT',lam,zz,'phase',np.angle(zz),'logabs',np.log(abs(zz)),'residual',res,'weight',abs(x[0])**2+abs(y[0])**2,flush=True)
 print('seconds',perf_counter()-start,flush=True)
