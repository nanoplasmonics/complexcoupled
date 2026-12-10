"""Shared global basis = K lowest modes of the empty pipe + radial PML, computed
once on a fine uniform grid. Each section is expanded in them (Galerkin/CCMT,
unconjugated), solved as a K x K problem, and matched in coefficient space."""
import sys, time, json, numpy as np, warnings
from scipy.linalg import eig, solve
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/complexcoupled"); sys.path.insert(0, "/home/claude/conv")
from fdmm import grid, FEBasis, nodal
from besselmm import PML, sommerfeld_neff, fiber_tm01_neff, spp_H, analytic_power

lam = 0.633; k0 = 2*np.pi/lam; eps_ag = -18.30+0.48j; b1, b2, nsi = 0.164, 0.342, 1.457
rp, d = 1.2, 0.4; P = PML(rp, d, 6)
h = float(sys.argv[1]) if len(sys.argv) > 1 else 0.002
r = grid(b1, b2, rp, rp+d, h, h, h, h); B = FEBasis(r, P, k0)
Mr, Kr, _ = B.matrices(lambda x: 0.5*(np.where(x < b1-1e-15, eps_ag, 1.0)+np.where(x < b2-1e-15, nsi**2, 1.0)))   # reference = average of the two sections
t0 = time.time(); lam_r, R = eig(Kr, Mr); t_ref = time.time() - t0
order = np.argsort(-lam_r.real)                       # lowest transverse order first (largest Re beta^2)
lam_r, R = lam_r[order], R[:, order]
nr = np.sqrt((R.T @ Mr * R.T).sum(1)); R = R / nr     # unconjugated normalisation: R^T Mr R = I

Mw, Kw, Mpw = B.matrices(lambda x: np.where(x < b1-1e-15, eps_ag, 1.0))
Mf, Kf, Mpf = B.matrices(lambda x: np.where(x < b2-1e-15, nsi**2, 1.0))
ns = sommerfeld_neff(b1, eps_ag, 1.0, k0, 1.08+0.002j); nf = fiber_tm01_neff(b2, nsi, 1.0, k0, 1.13)
Hs = spp_H(b1, eps_ag, 1.0, k0, ns)
Pin = analytic_power(Hs, lambda x: np.where(x < b1, eps_ag, 1.0), ns*k0, k0, [0, b1, rp])
u_spp = nodal(B, Hs)

class Sec:
    def __init__(s, M, K, Mp, RK):
        s.M = RK.T @ M @ RK; s.K = RK.T @ K @ RK; s.Mp = Mp; s.RK = RK
        lam_, C = eig(s.K, s.M); b = np.sqrt(lam_.astype(complex)); b[(b.real+b.imag) < 0] *= -1
        s.beta, s.C, s.neff = b, C, b/k0
        s.Nm = (b/k0) * ((C.T @ s.M) * C.T).sum(1)
    def power(s, i):
        u = s.RK @ s.C[:, i]
        return 0.5*np.real((s.beta[i]/k0) * (u @ s.Mp @ np.conj(u)))

def eta(K):
    RK = R[:, :K]
    W = Sec(Mw, Kw, Mpw, RK); F = Sec(Mf, Kf, Mpf, RK)
    c_inc = RK.T @ Mr @ u_spp                          # coefficients of the analytic SPP
    O = (W.beta/k0)[:, None] * (W.C.T @ W.M @ F.C)
    A = np.diag(F.Nm) + O.T @ (O / W.Nm[:, None])
    gE = (ns) * (c_inc @ W.M @ F.C); gH = (W.beta/k0) * (W.C.T @ W.M @ c_inc)
    t = solve(A, gE + O.T @ (gH / W.Nm))
    q = int(np.argmin(abs(F.neff - nf))); p = int(np.argmin(abs(W.neff - ns)))
    ea = abs(t[q])**2 * F.power(q) / Pin
    ep = np.zeros(K, complex); ep[p] = 1
    t2 = solve(A, 2 * O.T @ ep); en = abs(t2[q])**2 * F.power(q) / W.power(p)
    return ea, en, W.neff[p], F.neff[q]

if __name__ == "__main__":
    print(f"grid h={h*1e3:g} nm, {len(r)} nodes; reference eigensolve {t_ref:.1f}s", flush=True)
    rows = []
    for K in [int(x) for x in sys.argv[2:]] or list(range(40, 801, 20)):
        if K > R.shape[1]: break
        t0 = time.time(); ea, en, nw, nfq = eta(K)
        rows.append([K, ea, en, nw.real, nw.imag, time.time()-t0])
        print(f"K={K:4d}: eta analytic {100*ea:6.2f}%  solved {100*en:6.2f}% | SPP neff {nw:.5f} err {abs(nw-ns)/abs(ns)*100:7.3f}% | TM01 {nfq.real:.5f} | {time.time()-t0:.2f}s", flush=True)
        json.dump(rows, open(f"refavg_{h}.json", "w"))
    print("exact SPP", ns, "TM01", nf)
