exec(open('pec_reselect.py').read().split('K,Y=ops(.5);A=')[0])
from time import perf_counter, process_time
from datetime import datetime, timezone
import os
def stamp(label):
 print(datetime.now(timezone.utc).isoformat(), label, "wall", round(perf_counter()-start,3), "cpu", round(process_time()-cpu0,3), flush=True)
def save(i,s):
 stamp(f"save {i} start"); np.savez(f"checkpoint_{i}.tmp.npz",*s); os.replace(f"checkpoint_{i}.tmp.npz",f"checkpoint_{i}.npz"); stamp(f"save {i} end")
import resource
def mem(): return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
k=2*np.pi/1.578
Nper=int(sys.argv[2]); start=perf_counter(); cpu0=process_time(); cache={}; stamp("run start")
def modes(width):
 if width in cache:return cache[width]
 a,b=ops(width);v,u=la.eig((a@b).toarray());ix=np.argsort(-v.real);v=v[ix];u=u[:,ix];be=np.sqrt(v.astype(complex));be=np.where(be.imag<-1e-9,-be,be);t=(b@u)/be;cache[width]=(u,t,be);print('mode',width,perf_counter()-start,flush=True);return cache[width]
N=1770;I=np.eye(N);O=np.zeros((N,N));
def interface(l,r):
 u,t,_=l;v,w,_=r;X=la.solve(u,v);print("X",perf_counter()-start,flush=True);Y=la.solve(t,w);print("Y",perf_counter()-start,flush=True);D=la.solve(X+Y,I,overwrite_a=True,check_finite=False);print("D",perf_counter()-start,flush=True);return (X-Y)@D,2*X@D@Y,2*D,2*D@Y-I
def clean(q):
 for v in (q.real,q.imag):
  print("subnormal",np.count_nonzero((abs(v)>0)&(abs(v)<np.finfo(float).tiny)),flush=True);v[abs(v)<1e-280]=0
 return q
def star(a,b):
 a11,a12,a21,a22=a;b11,b12,b21,b22=b;print("star start",perf_counter()-start,flush=True);F=la.lu_factor(I-a22@b11);print("star LU",perf_counter()-start,flush=True);
 def timed(label,fn):
  stamp(label+" start");t0=perf_counter();out=fn();stamp(label+" end");print(label,perf_counter()-t0,flush=True);return out
 x=timed('solve x',lambda:la.lu_solve(F,a21));rhs=timed('rhs y',lambda:a22@b12);y=timed('solve y',lambda:la.lu_solve(F,rhs));return timed('out11',lambda:a11+a12@b11@x),timed('out12',lambda:a12@(b12+b11@y)),timed('out21',lambda:b21@x),timed('out22',lambda:b22+b21@y)
z=(np.arange(Nper)-(Nper-1)/2)*2000/Nper;g=np.exp(-z*z/2e5);widths=np.r_[.5,np.column_stack([.5+.04*g,.5-.036*g]).ravel(),.5]
import pathlib
stage=sys.argv[3]; i=int(sys.argv[4]);
def loadmode(w):
 with np.load(f"mode_{w:.12f}.npz") as f:return tuple(f[k] for k in f.files)
if stage=="mode":
 w=widths[i];stamp(f"mode {w} start");savepath=f"mode_{w:.12f}.npz";m=modes(w);stamp("save mode start");np.savez(savepath,*m);stamp("save mode end")
elif stage=="interface":
 stamp("load modes start");l=loadmode(widths[i]);r=loadmode(widths[i+1]);stamp("load modes end");a=interface(l,r);p=np.exp(1j*r[2]*.164) if i<2*Nper else np.ones(N);a=(a[0],a[1]*p[None,:],p[:,None]*a[2],p[:,None]*a[3]*p[None,:]);save(f"interface_{i}",a)
elif stage=="cascade":
 def load(i):
  with np.load(f"checkpoint_{i}.npz") as f:return tuple(f[k] for k in f.files)
 stamp("load cascade start");s=load(i-1);a=load(f"interface_{i}");stamp("load cascade end");s=star(s,a);save(i,s)
 if i==2*Nper:
  u,t,be=loadmode(.5);flux=np.real(np.sum(u.conj()*t,axis=0));prop=abs(be.imag)<1e-8;R=np.sum(abs(s[0][prop,0])**2*flux[prop])/flux[0];T=np.sum(abs(s[2][prop,0])**2*flux[prop])/flux[0];print('RESULT',Nper,R,T,R+T-1,flush=True)
