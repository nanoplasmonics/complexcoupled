"""Fig. 2(a): convergence of the silver-wire plasmon -> silica-fibre TM01 coupling efficiency.

Recovered from the session notebook (cell that wrote fig2a.csv, 8 Dec 2026, 20:45).
The physics code is verbatim. Only two things differ from the cell as run:
  * besselmm is imported from this script's folder instead of an absolute path;
  * the output file name is an argument (default fig2a.csv), so a re-run does not
    overwrite the recovered data.

Geometry: silver wire radius 164 nm (eps = -18.30 + 0.48i), silica fibre radius 342 nm
(n = 1.457), vacuum, lambda = 633 nm, radial PML (pipe radius 1.6 um, PML from 1.2 um,
sigma0 = 6), Bessel (J1) basis of N functions.

Two formulations (Sec, argument li):
  li=0  transverse field expanded: H_phi in the basis, E_z from H_phi divided by eps
        (projected inverse permittivity; the submitted form).
  li=1  transverse and longitudinal expanded: E_z also expanded (in J0); the permittivity
        matrix Q is formed and inverted, K = k0^2 <mu> - Gamma Q^-1 Gamma (inverse rule).

Each efficiency is computed twice: incident plasmon as the analytic Sommerfeld mode
(projected coefficients, normalized by its analytic power) and as the mode solved in the
basis (picked by field overlap). Columns written:
  N, original_analytic, original_solved, Ez_analytic, Ez_solved   (efficiency in %)
Run time about 70 s on two cores.
"""
import sys, pathlib
sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, besselmm as bm
from scipy.special import jv

k0=2*np.pi/.633;ea=-18.30+.48j;b1,b2,nsi=.164,.342,1.457; P=bm.PML(1.2,.4,6.)
ns=bm.sommerfeld_neff(b1,ea,1.,k0,1.08+.002j); nf=bm.fiber_tm01_neff(b2,nsi,1.,k0,1.13)
class Sec(bm.PMLSection):
    """li=False: submitted form.  li=True: E_z expanded in J0, K = k0^2 <mu> - Gamma Q^-1 Gamma."""
    def __init__(s,B,radii,eps,pm,li):
        s.b,s.k0,s.pml=B,k0,P; s.radii,s.eps=list(radii),np.asarray(eps,complex); k=B.k
        S1,S0=bm.region_integrals_cached(B,[0.]+s.radii+[P.rp]); Mp,Mup,S0p,Q0p=pm
        s.Mphys=sum(x/e for e,x in zip(s.eps,S1)); s.M=s.Mphys+Mp
        if li: Q=sum(e*x for e,x in zip(s.eps,S0))+Q0p; R=np.diag(np.diag(B.G)*k); st=R@np.linalg.solve(Q,R)
        else: st=sum(x/e for e,x in zip(s.eps,S0))*np.outer(k,k)+S0p
        s.K=k0**2*(sum(S1)+Mup)-st
        l,C=np.linalg.eig(np.linalg.solve(s.M,s.K)); be=np.sqrt(l.astype(complex)); be[(be.real+be.imag)<0]*=-1
        s.beta,s.C,s.neff=be,C,be/k0; s.Nmode=(be/k0)*((C.T@s.M)*C.T).sum(1)
Hs=bm.spp_H(b1,ea,1.,k0,ns); Pin=bm.analytic_power(Hs,lambda x:np.where(x<b1,ea,1.),ns*k0,k0,[0,b1,P.rp])
def one(N):
    B=bm.Basis(1.6,N); r,w=bm.gl_grid([P.rp,1.6],panels=120); sv,rt=P.s(r),P.rt(r); J1,J0=jv(1,np.outer(B.k,r)),jv(0,np.outer(B.k,r)); ez=sv*rt/r
    m=(J1*(w*sv*r/rt))@J1.T; pm=(m,m,(J0*(w/ez))@J0.T*np.outer(B.k,B.k),(J0*(w*ez))@J0.T)
    c=bm.project_closed(B,bm.spp_mode(b1,ea,1.,k0,ns),P.rp,P); o=[N]
    for li in (0,1):
        A=Sec(B,[b1],[ea,1.],pm,li); F=Sec(B,[b2],[nsi**2,1.],pm,li); q=F.pick(nf); p=bm.pick_by_field(A,c)
        t,_=bm.match_input(A,F,c,ns*k0); t2,_,_,_=bm.match(A,F,p)
        o+=[100*abs(t[q])**2*F.power(q)/Pin, 100*abs(t2[q])**2*F.power(q)/A.power(p)]
    return o

if __name__=='__main__':
    out=sys.argv[1] if len(sys.argv)>1 else 'fig2a.csv'
    R=np.array([one(N) for N in list(range(80,401,20))+list(range(440,801,40))],float)
    np.savetxt(out,R,delimiter=',',fmt='%.4f',header='N,original_analytic,original_solved,Ez_analytic,Ez_solved',comments='')
    print('wrote',out)
