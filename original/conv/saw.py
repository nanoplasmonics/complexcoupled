import sys, json, numpy as np, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/complexcoupled")
from besselmm import *
lam=0.633;k0=2*np.pi/lam;eps=-18.30+0.48j
b1=float(sys.argv[1]); a=float(sys.argv[2]); rp=a-0.4; Ns=range(int(sys.argv[3]),int(sys.argv[4])+1,int(sys.argv[5]))
ns=sommerfeld_neff(b1,eps,1.0,k0,1.08+0.002j); P=PML(rp,0.4,6); out=[]
for N in Ns:
    B=Basis(a,N);m=pml_matrices(B,P);W=PMLSection(B,[b1],[eps,1],k0,P,m)
    p=int(np.argmin(abs(W.neff-ns))); e=(W.neff[p]-ns)/abs(ns)*100
    out.append([N,e.real,e.imag]); print(N, f"{e.real:+.3f} {e.imag:+.3f}", flush=True)
json.dump(out,open(f"saw_{b1}_{a}.json","w"))
