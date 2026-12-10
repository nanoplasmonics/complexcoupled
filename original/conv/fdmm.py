"""Coefficient-space mode matching for the TM0 wire-fibre junction, with the
section modes solved on a shared non-uniform radial grid (linear finite
elements = nodal basis).  Same weak form, PML and matching as besselmm.py;
only the shared basis changes from J1(k_m rho) to nodal hat functions."""
import sys, numpy as np, warnings
from scipy.linalg import eig
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/complexcoupled")
from besselmm import sommerfeld_neff, fiber_tm01_neff, spp_H, fiber_H, analytic_power, PML

def grid(b1, b2, rp, a, h_in, h_out, h_pml, h_if):
    """Nodes: h_in inside the wire, h_if in a thin band around the fibre edge,
    h_out elsewhere in air, h_pml in the PML. Interfaces are exact nodes."""
    def seg(x0, x1, h):
        n = max(1, int(np.ceil((x1 - x0) / h)))
        return np.linspace(x0, x1, n + 1)[:-1]
    w = 3 * h_out
    pts = [seg(0, b1, h_in), seg(b1, b2 - w, h_out), seg(b2 - w, b2 + w, h_if),
           seg(b2 + w, rp, h_out), seg(rp, a, h_pml), [a]]
    return np.concatenate(pts)

class FEBasis:
    """Linear hat functions on the grid; H(0) = 0 (axis), natural BC at a (PEC: (rho H)' = 0)."""
    def __init__(self, r, pml, k0):
        self.r, self.pml, self.k0 = r, pml, k0
        self.n = len(r) - 1            # unknowns: nodes 1..end (node 0 fixed at H=0)
        gx, gw = np.polynomial.legendre.leggauss(4)
        self.el = []
        for e in range(len(r) - 1):
            x0, x1 = r[e], r[e + 1]; h = x1 - x0
            rho = x0 + (gx + 1) / 2 * h; w = gw * h / 2
            N0, N1 = (x1 - rho) / h, (rho - x0) / h       # shape functions
            d0, d1 = -1 / h, 1 / h
            self.el.append((e, rho, w, np.array([N0, N1]), np.array([d0, d1])))

    def matrices(self, eps_of):
        """eps_of(rho) -> permittivity (physical region). Returns M, K, Mphys."""
        n = len(self.r)
        M = np.zeros((n, n), complex); K = np.zeros((n, n), complex); Mp = np.zeros((n, n), complex)
        P = self.pml
        for e, rho, w, Nf, dN in self.el:
            inpml = rho > P.rp + 1e-15
            s, rt = P.s(rho), P.rt(rho)
            eps = np.where(inpml, 1.0, eps_of(rho))
            eps_r = np.where(inpml, (rt / rho) / s, eps)
            eps_z = np.where(inpml, s * rt / rho, eps)
            mu = np.where(inpml, s * rho / rt, 1.0)
            curl = dN[:, None] + Nf / rho                     # (1/rho)(rho N)' = N' + N/rho
            idx = [e, e + 1]
            for i in range(2):
                for j in range(2):
                    M[idx[i], idx[j]] += np.sum(w * rho * Nf[i] * Nf[j] / eps_r)
                    K[idx[i], idx[j]] += np.sum(w * rho * (self.k0**2 * mu * Nf[i] * Nf[j] - curl[i] * curl[j] / eps_z))
                    Mp[idx[i], idx[j]] += np.sum(w * rho * Nf[i] * Nf[j] / eps * (~inpml))
        sl = slice(1, None)                                   # drop axis node (H = 0)
        return M[sl, sl], K[sl, sl], Mp[sl, sl]

class FESection:
    def __init__(self, basis, eps_of):
        self.b, self.k0 = basis, basis.k0
        self.M, self.K, self.Mphys = basis.matrices(eps_of)
        lam, C = eig(self.K, self.M)
        beta = np.sqrt(lam.astype(complex))
        flip = (beta.real + beta.imag) < 0; beta[flip] *= -1
        self.beta, self.C, self.neff = beta, C, beta / self.k0
        self.Nmode = (beta / self.k0) * ((C.T @ self.M) * C.T).sum(1)
    def power(self, i):
        c = self.C[:, i]
        return 0.5 * np.real((self.beta[i] / self.k0) * (c @ self.Mphys @ np.conj(c)))

def overlap(s1, s2):
    return (s1.beta / s1.k0)[:, None] * (s1.C.T @ s1.M @ s2.C)

def match(s1, s2, p):
    O = overlap(s1, s2); N1, N2 = s1.Nmode, s2.Nmode
    ep = np.zeros(len(N1), complex); ep[p] = 1
    A = np.diag(N2) + O.T @ (O / N1[:, None])
    t = np.linalg.solve(A, 2 * O.T @ ep)
    return t

def match_input(s1, s2, c_inc, beta_inc):
    O = overlap(s1, s2)
    gE = (beta_inc / s1.k0) * (c_inc @ s1.M @ s2.C)
    gH = (s1.beta / s1.k0) * (s1.C.T @ s1.M @ c_inc)
    N1, N2 = s1.Nmode, s2.Nmode
    A = np.diag(N2) + O.T @ (O / N1[:, None])
    return np.linalg.solve(A, gE + O.T @ (gH / N1))

def nodal(basis, Hfun):
    """Analytic mode on the nodes, continued into the PML as (rho~/rho) H(rho~)."""
    r = basis.r[1:]; P = basis.pml
    rt = np.where(r > P.rp, P.rt(r), r)
    return np.where(r > P.rp, (rt / r) * Hfun(rt), Hfun(r))

def run(h_in=0.001, h_out=0.020, h_pml=0.005, h_if=0.005, rp=1.2, d=0.4, sig=6, verbose=True):
    lam = 0.633; k0 = 2 * np.pi / lam; eps_ag = -18.30 + 0.48j; b1, b2, nsi = 0.164, 0.342, 1.457
    P = PML(rp, d, sig); r = grid(b1, b2, rp, rp + d, h_in, h_out, h_pml, h_if)
    B = FEBasis(r, P, k0)
    W = FESection(B, lambda x: np.where(x < b1 - 1e-15, eps_ag, 1.0))
    F = FESection(B, lambda x: np.where(x < b2 - 1e-15, nsi**2, 1.0))
    ns = sommerfeld_neff(b1, eps_ag, 1.0, k0, 1.08 + 0.002j)
    nf = fiber_tm01_neff(b2, nsi, 1.0, k0, 1.13)
    p = int(np.argmin(abs(W.neff - ns))); q = int(np.argmin(abs(F.neff - nf)))
    Hs = spp_H(b1, eps_ag, 1.0, k0, ns)
    Pin = analytic_power(Hs, lambda x: np.where(x < b1, eps_ag, 1.0), ns * k0, k0, [0, b1, rp])
    c_spp = nodal(B, Hs)
    t = match_input(W, F, c_spp, ns * k0); ea = abs(t[q])**2 * F.power(q) / Pin
    t2 = match(W, F, p); en = abs(t2[q])**2 * F.power(q) / W.power(p)
    out = dict(nodes=len(r), wire_neff=W.neff[p], fib_neff=F.neff[q], exact_spp=ns, exact_tm01=nf, eta_analytic=ea, eta_solved=en)
    if verbose:
        print(f"nodes={len(r)} h_in={h_in*1e3:g} h_out={h_out*1e3:g} h_pml={h_pml*1e3:g} nm | "
              f"SPP neff {W.neff[p]:.5f} (exact {ns:.5f}, err {abs(W.neff[p]-ns)/abs(ns)*100:.3f}%) | "
              f"TM01 {F.neff[q]:.5f} (exact {nf:.5f}) | eta analytic {100*ea:.2f}%  solved {100*en:.2f}%", flush=True)
    return out

if __name__ == "__main__":
    run()
