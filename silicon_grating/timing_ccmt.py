exec(open('pec_reselect.py').read().split('K,Y=ops(.5);A=')[0])
from time import perf_counter
start=perf_counter(); K,Y=ops(.5); v,p=la.eig((K@Y).toarray()); ix=np.argsort(-v.real);v=v[ix];p=p[:,ix];h=Y@p;n=np.sqrt(np.sum(p*h,axis=0));p/=n;h/=n
rank=np.load('pec_reselect.npz')['rank']; r=[]
for j in rank:
 if j in r: continue
 group=[j] if abs(v[j].imag)<1e-7 else [j,int(np.argmin(abs(v-v[j].conjugate()))) ]
 if len(r)+len(group)<=20:r.extend(group)
 if len(r)==20:break
print('selected',r,flush=True)
# Real spanning bases for both electric and magnetic subspaces.
def realspan(a):
 u,ss,_=la.svd(np.column_stack([a.real,a.imag]),full_matrices=False); print('span singular values',ss[:22],flush=True);return u[:,:20]
p=realspan(p[:,r]);h=realspan(h[:,r]);h=h@la.inv(p.T@h)
ws=np.linspace(.464,.540,153); KK=[];YY=[]
for w in ws:
 a,b=ops(w);KK.append(h.T@(a@h));YY.append(p.T@(b@p))
KK=np.array(KK);YY=np.array(YY);KM=h.T@(S.T@sp.diags(f.mu)@S@h);YC=p.T@(S.T@f.CC@S@p)
from scipy.interpolate import interp1d
z=np.arange(2000)-999.5;g=np.exp(-z*z/2e5);widths=np.column_stack([.5+.04*g,.5-.036*g]).ravel();ka=interp1d(ws,KK,axis=0)(widths);ya=interp1d(ws,YY,axis=0)(widths);I=np.eye(20);O=I*0

def modes(a,b):
 v,u=la.eig(a@b); beta=np.sqrt(v.astype(complex));beta=np.where((beta.imag<-1e-9),-beta,beta);j=np.argmax(v.real);return u,(b@u)/beta,beta,j

def interface(l,r):
 u,t,_,_=l;v,w,_,_=r
 s=la.solve(np.block([[u,-v],[-t,-w]]),np.block([[-u,v],[-t,-w]]));return s[:20,:20],s[:20,20:],s[20:,:20],s[20:,20:]
def star(a,b):
 a11,a12,a21,a22=a;b11,b12,b21,b22=b
 x=la.solve(I-a22@b11,a21);y=la.solve(I-a22@b11,a22@b12)
 return a11+a12@b11@x,a12@(b12+b11@y),b21@x,b22+b21@y
print("setup seconds",perf_counter()-start,flush=True)
for lam in [1550.,1578.]:
 tick=perf_counter()
 q=2*np.pi/(lam/1000);a=ka+(q*q-k*k)*KM;b=ya+(1/k**2-1/q**2)*YC
 ar,br=ops(.5);ref=modes(h.T@(ar@h)+(q*q-k*k)*KM,p.T@(br@p)+(1/k**2-1/q**2)*YC);j=ref[3]
 w=modes(a[1998],b[1998]);n=modes(a[1999],b[1999]);pw=np.diag(np.exp(1j*w[2]*.164));pn=np.diag(np.exp(1j*n[2]*.164));cell=star(star(star((O,pw,pw,O),interface(w,n)),(O,pn,pn,O)),interface(n,w));su=(O,I,I,O);N=2000
 while N:
  if N%2:su=star(su,cell)
  N//=2
  if N:cell=star(cell,cell)
 su=star(star(interface(ref,w),su),interface(w,ref))
 print("uniform seconds",perf_counter()-tick,flush=True); tick=perf_counter()
 half=[modes(aa,bb) for aa,bb in zip(a[:2000],b[:2000])]; prev=ref;s=(O,I,I,O)
 for cur in half+ [half[i^1] for i in range(1999,-1,-1)]:
  s=star(s,interface(prev,cur));ph=np.diag(np.exp(1j*cur[2]*.164));s=star(s,(O,ph,ph,O));prev=cur
 ss=star(s,interface(prev,ref));u,t,be,_=ref;flux=np.real(np.sum(u.conj()*t,axis=0));R=np.sum(abs(ss[0][:,j])**2*flux)/flux[j];T=np.sum(abs(ss[2][:,j])**2*flux)/flux[j];print('RESULT',lam,R,T,np.sum(abs(su[0][:,j])**2*flux)/flux[j],np.sum(abs(su[2][:,j])**2*flux)/flux[j],flush=True)
 print("apodized seconds",perf_counter()-tick,flush=True)
