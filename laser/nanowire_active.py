exec(open(__import__('pathlib').Path(__file__).resolve().with_name('nanowire_sweep.py')).read().split('for x in np.arange')[0])
from scipy.optimize import root
from scipy.linalg import eig
N=int(sys.argv[1]); B=Basis(.8,N); P=PML(.6,.2,6); S1,S0=region_integrals_cached(B,[0,R,P.rp]); D=B.G*B.k
r,w=gl_grid([P.rp,B.a],panels=200); J0=jv(0,np.outer(B.k,r)); Qp=(J0*(w*P.s(r)*P.rt(r)/r))@J0.T
cache={e:pml_matrices(B,P,e) for e in [1,3.24]}
def section(ep,k0):
 Mp,Mu,_=cache[ep[-1]]; obj=Section.__new__(Section);obj.b=B;obj.k0=k0;obj.M=sum(x/e for x,e in zip(S1,ep))+Mp; Q=sum(x*e for x,e in zip(S0,ep))+ep[-1]*Qp
 K=k0*k0*(sum(S1)+Mu)-D@solve(Q,D); lam,C=eig(K,obj.M); beta=np.sqrt(lam.astype(complex)); beta[(beta.real+beta.imag)<0]*=-1; obj.beta=beta;obj.C=C;obj.neff=beta/k0;obj.Nmode=beta/k0*((C.T@obj.M)*C.T).sum(1);return obj
def calc(x,g):
 k0=x/R; W=section([6-1j*g,1],k0); p=np.argmin(abs(W.neff-1.19)); rs=[]
 for e in [1,3.24]:
  A=section([e,e],k0); _,rr,_,_=match(W,A,p);rs.append(rr[p])
 return W.beta[p],rs
b,rs=calc(1.5,0); print('passive',b,rs,flush=True); phase=np.angle(rs[0]*rs[1])+20*b.real; m=round(phase/(2*np.pi)); print('m',m,flush=True)
def f(v):
 x,g=v; b,rs=calc(x,g); z=rs[0]*rs[1]; a=np.log(abs(z))-20*b.imag; ph=np.angle(z)+20*b.real-2*np.pi*m; print(x,g,a,ph,flush=True);return [a,ph]
s=root(f,[1.5,.04],tol=1e-8);print(s.success,s.x,calc(*s.x),flush=True)
