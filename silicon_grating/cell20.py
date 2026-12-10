exec(open('fastscan20.py').read().split('ws=np.linspace')[0])
KM=h.T@(S.T@sp.diags(f.mu)@S@h);YC=p.T@(S.T@f.CC@S@p)
# generalized scattering Bloch eigenproblem, avoids inverse evanescent propagation
exec(open('fastscan20.py').read().split('def modes')[1].split('for lam in')[0].join(['def modes','']))
I=np.eye(20);O=I*0
for lam in range(1540,1606,2):
 q=2*np.pi/(lam/1000); mm=[]; nn=[]
 for width in [.540,.464]:
  a,b=ops(width);a=a+(q*q-k*k)*(S.T@sp.diags(f.mu)@S);b=b+(1/k**2-1/q**2)*(S.T@f.CC@S);mm.append(modes(h.T@(a@h),p.T@(b@p)));nn.append(np.sqrt(sla.eigs(a@b,k=1,sigma=(2.44*q)**2,return_eigenvectors=False)[0])/q)
 w,n=mm; pw=np.diag(np.exp(1j*w[2]*.164));pn=np.diag(np.exp(1j*n[2]*.164));s=star(star(star((O,pw,pw,O),interface(w,n)),(O,pn,pn,O)),interface(n,w));a,b,c,d=s
 vals,vec=la.eig(np.block([[c,d],[O,I]]),np.block([[I,O],[a,b]]));j=w[3];weight=(abs(vec[j])**2+abs(vec[j+20])**2)/np.sum(abs(vec)**2,axis=0);idx=np.argmax(weight);z=vals[idx];print(lam, 'bloch',np.angle(z),np.log(abs(z)), 'weight',weight[idx],'indices',*[round(float(t.real),6) for t in nn], 'reduced',*[round(float(t[2][t[3]].real/q),6) for t in mm],flush=True)
