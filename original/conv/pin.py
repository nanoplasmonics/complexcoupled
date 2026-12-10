import sys, numpy as np, warnings; warnings.filterwarnings("ignore")
from scipy.linalg import eig
sys.path.insert(0, "/home/claude/complexcoupled")
from besselmm import *
lam=0.633;k0=2*np.pi/lam;eps=-18.30+0.48j;b1=0.164
ns=sommerfeld_neff(b1,eps,1.0,k0,1.08+0.002j)
rp,d=1.2,0.4;a=rp+d;P=PML(rp,d,6)
for N in [int(x) for x in sys.argv[1:]]:
    B=Basis(a,N);m=pml_matrices(B,P);W=PMLSection(B,[b1],[eps,1],k0,P,m)
    p=int(np.argmin(abs(W.neff-ns)))
    # conditioning of M (scale by Gram to make it dimensionless)
    g=np.sqrt(np.diag(B.G)); Ms=W.M/np.outer(g,g)
    ev=np.linalg.eigvals(Ms); emin=ev[np.argmin(abs(ev))]
    lamq,Cq=eig(W.K,W.M); bq=np.sqrt(lamq.astype(complex)); bq[(bq.real+bq.imag)<0]*=-1; nq=bq/k0
    pq=int(np.argmin(abs(nq-ns)))
    print(f"N={N}: std-form SPP err {abs(W.neff[p]-ns)/abs(ns)*100:6.3f}% | QZ SPP err {abs(nq[pq]-ns)/abs(ns)*100:6.3f}% | smallest |eig(M)| = {abs(emin):.2e}  cond(M) = {np.linalg.cond(Ms):.1e}",flush=True)
