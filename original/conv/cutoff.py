import sys, numpy as np, warnings; warnings.filterwarnings("ignore")
exec(open("spurious.py").read().split("for N in")[0])
cuts=(30,100,1000)
print("N    | all modes | " + " | ".join(f"|eps|<{c}" for c in cuts) + " | sign rule")
for N in (320,480,560,640,660,680,720,800,960):
    B=Basis(rp+d,N);P=PML(rp,d,6);m=pml_matrices(B,P)
    W=PMLSection(B,[b1],[eps,1],k0,P,m);F=PMLSection(B,[b2],[nsi**2,1],k0,P,m)
    S1,_=region_integrals_cached(B,[0.0,b1,rp])
    fm=np.array([abs(np.conj(c)@S1[0]@c)/abs(np.conj(c)@(S1[0]+S1[1]+m[1])@c) for c in W.C.T])
    e=W.neff**2; c=project_closed(B,ms,rp,P);q=pick_by_field(F,project_closed(B,mf,rp,P))
    f=lambda keep: 100*abs(mi(W,F,c,keep)[q])**2*F.power(q)/Pin
    row=[f(np.arange(N))]+[f(np.where(abs(e)<C)[0]) for C in cuts]+[f(np.where(~((fm>0.5)&(e.real>1.0)))[0])]
    print(f"{N:4d} | "+" | ".join(f"{x:8.2f}" for x in row),flush=True)
