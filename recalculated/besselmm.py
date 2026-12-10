"""
Bessel-basis mode matching for axisymmetric (TM0) waveguide junctions.

Idea (DeWolf & Gordon CCMT basis + coefficient-space matching):
  * Every field is expanded in the TM_0m modes of a PEC pipe of radius a:
        H_phi(rho) = sum_m c_m J1(k_m rho),   k_m = j_{0,m} / a
    (E_z = 0 on the wall, so k_m are zeros of J0.)
  * Sections are piecewise-constant in rho, so every overlap integral of
    basis functions is a closed-form Lommel integral -> no spatial grid.
  * Section eigenmodes come from a Galerkin (CCMT-equivalent) eigenproblem
        K c = beta^2 M c
  * Interface overlaps between modes of different sections reduce to
        O = diag(beta1/k0) C1^T M1 C2
    i.e. pure matrix products on coefficient vectors (basis orthogonality).

Units: lengths in micrometres, Z0 = 1, so E_rho = (beta/k0) H_phi / eps_r.
Common factors (2*pi, omega*eps0) cancel in all ratios reported here.
"""
import numpy as np
import warnings
from scipy.special import jv, jn_zeros, iv, kv
from scipy.linalg import eig
from scipy.optimize import fsolve


# ---------------------------------------------------------------- Lommel ---
def lommel(n, alpha, beta, x):
    """Indefinite integral  int_0^x  t J_n(alpha t) J_n(beta t) dt
    for arrays alpha (column) and beta (row), closed form."""
    A, B = np.meshgrid(alpha, beta, indexing="ij")
    out = np.empty(A.shape)
    diag = np.isclose(A, B)
    Ao, Bo = A[~diag], B[~diag]
    out[~diag] = x * (Bo * jv(n, Ao * x) * jv(n - 1, Bo * x)
                      - Ao * jv(n - 1, Ao * x) * jv(n, Bo * x)) / (Ao**2 - Bo**2)
    Ad = A[diag]
    out[diag] = 0.5 * x**2 * (jv(n, Ad * x)**2 - jv(n - 1, Ad * x) * jv(n + 1, Ad * x))
    return out


def region_integrals_cached(basis, edges):
    """Per-shell J1J1 and J0J0 matrices as differences of cached Lommel matrices."""
    S1 = [basis.lommel(1, hi) - basis.lommel(1, lo) for lo, hi in zip(edges[:-1], edges[1:])]
    S0 = [basis.lommel(0, hi) - basis.lommel(0, lo) for lo, hi in zip(edges[:-1], edges[1:])]
    return S1, S0


def region_integrals(k, edges):
    """For radial edges [0, r1, ..., a] return per-region matrices
    S1[r] = int J1 J1 rho drho,  S0[r] = int J0 J0 rho drho."""
    S1, S0 = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        S1.append(lommel(1, k, k, hi) - (lommel(1, k, k, lo) if lo > 0 else 0))
        S0.append(lommel(0, k, k, hi) - (lommel(0, k, k, lo) if lo > 0 else 0))
    return S1, S0


# ---------------------------------------------------------------- basis ----
class Basis:
    def __init__(self, a, N):
        self.a, self.N = a, N
        self.k = jn_zeros(0, N) / a
        # Gram matrix of the basis (diagonal: orthogonal basis)
        self.G = np.diag(0.5 * a**2 * jv(1, self.k * a)**2)
        self._lom = {}

    def lommel(self, n, r):
        """Cached N x N matrix  int_0^r rho J_n(k_i rho) J_n(k_j rho) drho.
        Depends only on the basis and the radius r (not on eps or wavelength),
        so it is computed once per radius and reused across sweeps."""
        key = (n, round(float(r), 12))
        if key not in self._lom:
            self._lom[key] = lommel(n, self.k, self.k, r) if r > 0 else np.zeros((self.N, self.N))
        return self._lom[key]

    def H(self, c, rho):
        return jv(1, np.outer(rho, self.k)) @ c


# ---------------------------------------------------------------- section --
class Section:
    """Uniform section: eps_r piecewise constant on radial shells."""

    def __init__(self, basis, radii, eps, k0):
        self.b, self.k0 = basis, k0
        self.radii, self.eps = list(radii), np.asarray(eps, complex)
        edges = [0.0] + self.radii + [basis.a]
        S1, S0 = region_integrals_cached(basis, edges)
        inv = 1.0 / self.eps
        k = basis.k
        self.M = sum(iv_ * s for iv_, s in zip(inv, S1))           # int (1/eps) H H rho
        Q = sum(e * s for e, s in zip(self.eps, S0))
        R = np.diag(np.diag(basis.G)*k)
        stiff = R @ np.linalg.solve(Q, R)
        self.K = k0**2 * basis.G - stiff                          # weak form
        lam, C = np.linalg.eig(np.linalg.solve(self.M, self.K))   # standard form: ~7x faster than QZ
        beta = np.sqrt(lam.astype(complex))
        # choose branch: forward = decaying (Im>0) or propagating (Re>0)
        flip = (beta.real + beta.imag) < 0   # forward: propagating (Re>0) or decaying (Im>0)
        beta[flip] *= -1
        self.beta, self.C = beta, C
        self.neff = beta / k0
        # modal "self-overlap" N_i = int E x H (unconjugated)
        self.Nmode = (beta / k0) * ((C.T @ self.M) * C.T).sum(1)

    def power(self, i):
        """Time-averaged power of mode i: (1/2) Re int E H* rho drho."""
        c = self.C[:, i]
        return 0.5 * np.real((self.beta[i] / self.k0) * (c @ self.M_conjform() @ np.conj(c)))

    def M_conjform(self):
        # int (1/eps) phi_k phi_l rho  (basis real) -> same matrix
        return self.M

    def eps_at(self, rho):
        e = np.full(rho.shape, self.eps[-1])
        for r, ep in zip(reversed(self.radii), reversed(self.eps[:-1])):
            e[rho < r] = ep
        return e

    def pick(self, neff_guess):
        return int(np.argmin(abs(self.neff - neff_guess)))


# ---------------------------------------------------------------- matching -
def overlap(s1, s2):
    """O_ij = int E1_i x H2_j . z  via coefficients only."""
    return (s1.beta / s1.k0)[:, None] * (s1.C.T @ s1.M @ s2.C)


def match(s1, s2, p, keep1=None, keep2=None):
    """Incident mode p of s1 hits s2. Returns (t, r, idx1, idx2).
    keep1/keep2: index arrays of retained modes (reduced-order matching)."""
    idx1 = np.arange(s1.b.N) if keep1 is None else np.asarray(keep1)
    idx2 = np.arange(s2.b.N) if keep2 is None else np.asarray(keep2)
    O = overlap(s1, s2)[np.ix_(idx1, idx2)]
    N1 = s1.Nmode[idx1]
    N2 = s2.Nmode[idx2]
    ep = (idx1 == p).astype(complex)
    A = np.diag(N2) + O.T @ (O / N1[:, None])
    t = np.linalg.solve(A, 2 * O.T @ ep)
    r = ep - (O @ t) / N1
    return t, r, idx1, idx2


# ---------------------------------------------------------------- analytic -
def sommerfeld_neff(b, eps_m, eps_d, k0, guess):
    def f(x):
        ne = x[0] + 1j * x[1]
        beta = ne * k0
        pm = np.sqrt(beta**2 - k0**2 * eps_m)
        pd = np.sqrt(beta**2 - k0**2 * eps_d)
        v = kv(0, pd * b) * iv(1, pm * b) / (kv(1, pd * b) * iv(0, pm * b)) + eps_d * pm / (eps_m * pd)
        return [v.real, v.imag]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # fsolve hits machine precision before xtol
        x = fsolve(f, [guess.real, guess.imag], xtol=1e-14)
    return x[0] + 1j * x[1]


def fiber_tm01_neff(b, n1, n2, k0, guess):
    from scipy.special import kv as K
    def f(ne):
        u = k0 * np.sqrt(n1**2 - ne**2) * b
        w = k0 * np.sqrt(ne**2 - n2**2) * b
        return n1**2 * jv(1, u) / (u * jv(0, u)) + n2**2 * K(1, w) / (w * K(0, w))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(fsolve(f, guess, xtol=1e-14)[0])


# ------------------------------------------------- analytic modes as input --
def gl_grid(edges, panels=1500, order=16):
    """Composite Gauss-Legendre nodes/weights (with rho Jacobian) per region."""
    x0, w0 = np.polynomial.legendre.leggauss(order)
    R, W = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        e = np.linspace(lo, hi, panels + 1)
        mid, half = 0.5 * (e[1:] + e[:-1]), 0.5 * (e[1:] - e[:-1])
        R.append((mid[:, None] + half[:, None] * x0).ravel())
        W.append((half[:, None] * w0).ravel())
    r, w = np.concatenate(R), np.concatenate(W)
    return r, w * r


def spp_H(b, eps_m, eps_d, k0, neff):
    beta = neff * k0
    pm, pd = np.sqrt(beta**2 - k0**2 * eps_m), np.sqrt(beta**2 - k0**2 * eps_d)
    def H(r):
        return np.where(r < b, iv(1, pm * r) / iv(1, pm * b), kv(1, pd * r) / kv(1, pd * b))
    return H


def fiber_H(b, n1, n2, k0, neff):
    u, w = k0 * np.sqrt(n1**2 - neff**2), k0 * np.sqrt(neff**2 - n2**2)
    def H(r):
        return np.where(r < b, jv(1, u * r) / jv(1, u * b), kv(1, w * r) / kv(1, w * b))
    return H


def project(basis, Hfun, edges, chunk=200):
    """Basis coefficients of an arbitrary H_phi(rho): c = G^-1 <J1(k rho), H>."""
    r, w = gl_grid(edges, panels=200)
    h = Hfun(r) * w
    c = np.empty(basis.N, complex)
    for s in range(0, basis.N, chunk):
        c[s:s + chunk] = jv(1, np.outer(basis.k[s:s + chunk], r)) @ h
    return c / np.diag(basis.G)


def analytic_power(Hfun, eps_fun, beta, k0, edges):
    r, w = gl_grid(edges)
    H = Hfun(r)
    return 0.5 * np.real(np.sum((beta / k0) * H * np.conj(H) / eps_fun(r) * w))


def match_input(s1, s2, c_inc, beta_inc):
    """Mode matching with an arbitrary incident field given only by its
    basis coefficients (e.g. an analytic mode). All overlaps are matrix ops."""
    O = overlap(s1, s2)
    gE = (beta_inc / s1.k0) * (c_inc @ s1.M @ s2.C)           # int E_inc x H2_k
    gH = (s1.beta / s1.k0) * (s1.C.T @ s1.M @ c_inc)          # int E1_k x H_inc
    N1, N2 = s1.Nmode, s2.Nmode
    A = np.diag(N2) + O.T @ (O / N1[:, None])
    t = np.linalg.solve(A, gE + O.T @ (gH / N1))
    r = (gH - O @ t) / N1
    return t, r


# ------------------------------------------------------------- radial PML ---
class PML:
    """Radial complex-coordinate stretch on [rp, a] (outer medium = air).
    s(rho) = 1 + i*sig*((rho-rp)/d)^2,  rho~ = rho + i*sig*d/3*((rho-rp)/d)^3.
    For TM0 the stretch is an anisotropic medium:
        eps_rho = (rho~/rho)/s,  eps_z = s*rho~/rho,  mu_phi = s*rho/rho~."""
    def __init__(self, rp, d, sig):
        self.rp, self.d, self.sig = rp, d, sig

    def s(self, r):
        x = np.clip((r - self.rp) / self.d, 0, None)
        return 1 + 1j * self.sig * x**2

    def rt(self, r):
        x = np.clip((r - self.rp) / self.d, 0, None)
        return r + 1j * self.sig * self.d / 3 * x**3


def pml_matrices(basis, pml, eps_out=1.0, panels=200):
    """Basis integrals over the PML shell (numerical; shared by every section
    whose outer medium is eps_out, so computed once per basis)."""
    r, w = gl_grid([pml.rp, basis.a], panels=panels)
    s, rt = pml.s(r), pml.rt(r)
    eps_r = eps_out * (rt / r) / s
    eps_z = eps_out * s * rt / r
    mu_p = s * r / rt
    J1 = jv(1, np.outer(basis.k, r)); J0 = jv(0, np.outer(basis.k, r))
    M = (J1 * (w / eps_r)) @ J1.T
    Mu = (J1 * (w * mu_p)) @ J1.T
    S0 = (J0 * (w / eps_z)) @ J0.T * np.outer(basis.k, basis.k)
    Q0 = (J0 * (w * eps_z)) @ J0.T
    return M, Mu, S0, Q0


class PMLSection(Section):
    """Uniform section with step-index shells inside rp and a radial PML on [rp, a].
    Lommel closed forms for [0, rp]; PML shell matrices passed in (precomputed)."""

    def __init__(self, basis, radii, eps, k0, pml, pmlmats):
        self.b, self.k0, self.pml = basis, k0, pml
        self.radii, self.eps = list(radii), np.asarray(eps, complex)
        edges = [0.0] + self.radii + [pml.rp]
        S1, S0 = region_integrals_cached(basis, edges)
        inv = 1.0 / self.eps
        k = basis.k
        Mp, Mup, S0p, Q0p = pmlmats
        self.Mphys = sum(iv_ * s for iv_, s in zip(inv, S1))
        self.M = self.Mphys + Mp
        G_in = sum(S1)                                    # int_0^rp J1 J1 rho (mu = 1)
        Q = sum(e * s for e, s in zip(self.eps, S0)) + Q0p
        R = np.diag(np.diag(basis.G)*k)
        stiff = R @ np.linalg.solve(Q, R)
        self.K = k0**2 * (G_in + Mup) - stiff
        lam, C = np.linalg.eig(np.linalg.solve(self.M, self.K))   # standard form: ~7x faster than QZ
        beta = np.sqrt(lam.astype(complex))
        flip = (beta.real + beta.imag) < 0   # forward: propagating (Re>0) or decaying (Im>0)
        beta[flip] *= -1
        self.beta, self.C, self.neff = beta, C, beta / k0
        self.Nmode = (beta / k0) * ((C.T @ self.M) * C.T).sum(1)

    def power(self, i):
        c = self.C[:, i]
        return 0.5 * np.real((self.beta[i] / self.k0) * (c @ self.Mphys @ np.conj(c)))


def project_pml(basis, Hfun, edges_in, pml):
    """Project an analytic mode whose field continues into the PML as
    H'(rho) = (rho~/rho) H(rho~)  (transformation-optics form)."""
    c = np.zeros(basis.N, complex)
    r, w = gl_grid(edges_in, panels=200)
    c += jv(1, np.outer(basis.k, r)) @ (Hfun(r) * w)
    r, w = gl_grid([pml.rp, basis.a], panels=200)
    rt = pml.rt(r)
    c += jv(1, np.outer(basis.k, r)) @ ((rt / r) * Hfun(rt) * w)
    return c / np.diag(basis.G)


def power_phys(Hfun, eps_fun, beta, k0, edges_in):
    return analytic_power(Hfun, eps_fun, beta, k0, edges_in)


def pick_by_field(section, c_ref):
    """Index of the eigenmode whose basis coefficients best match c_ref
    (Gram-weighted correlation) - robust identification of a known mode."""
    g = np.diag(section.b.G)
    num = abs((section.C * g[:, None]).T @ c_ref)
    den = np.sqrt((abs(section.C)**2 * g[:, None]).sum(0) * (abs(c_ref)**2 * g).sum())
    return int(np.argmax(num / den))


# ------------------------------------- closed-form (Lommel) mode projection --
class StepMode:
    """Analytic TM0 mode of a step-index structure: in shell s,
    H_phi = amp_s * Z1(alpha_s * rho), Z in {'J','I','K'}."""

    def __init__(self, edges, shells):
        self.edges = list(edges)          # [0, r1, r2, ...]  (last shell extends outward)
        self.shells = shells              # list of (kind, alpha, amp)

    def _Z(self, kind, n, x):
        return {"J": jv, "I": iv, "K": kv}[kind](n, x)

    def H(self, r):
        r = np.asarray(r); out = np.zeros(r.shape, complex)
        bounds = self.edges[1:] + [np.inf]
        lo = 0.0
        for (kind, al, amp), hi in zip(self.shells, bounds):
            sel = (np.real(r) >= lo) & (np.real(r) < hi)
            out[sel] = amp * self._Z(kind, 1, al * r[sel])
            lo = hi
        return out


def _lommel_mode(kind, al, k, rho):
    """Antiderivative of rho * Z1(al rho) * J1(k rho), for all basis k at once:
       rho [F0 J1(k rho) - k Z1(al rho) J0(k rho)] / (k^2 - al2),
    with F0 = d/drho-part: J: al J0, I: al I0, K: -al K0;  al2 = al^2 (J) or -al^2 (I,K).
    Uses the equal-argument limit where k ~ al (J only)."""
    if rho == 0:
        return np.zeros_like(k, dtype=complex)
    x = al * rho
    if kind == "J":
        Z1, F0, al2 = jv(1, x), al * jv(0, x), al**2
    elif kind == "I":
        Z1, F0, al2 = iv(1, x), al * iv(0, x), -al**2
    else:
        Z1, F0, al2 = kv(1, x), -al * kv(0, x), -al**2
    J1k, J0k = jv(1, k * rho), jv(0, k * rho)
    den = k**2 - al2
    out = np.empty(k.shape, complex)
    near = abs(den) < 1e-9 * k**2
    ok = ~near
    out[ok] = rho * (F0 * J1k[ok] - k[ok] * Z1 * J0k[ok]) / den[ok]
    if near.any():   # equal-argument Lommel limit (J case)
        kk = k[near]
        out[near] = 0.5 * rho**2 * (jv(1, kk * rho)**2 - jv(0, kk * rho) * jv(2, kk * rho))
    return out


def project_closed(basis, mode, r_end, pml=None, panels=200):
    """Basis coefficients of a StepMode with no spatial grid on [0, r_end]:
    every shell contributes Lommel boundary terms. If a PML is given, the thin
    stretched shell [rp, a] is added by quadrature (field there is H(rho~) rho~/rho)."""
    k = basis.k
    c = np.zeros(basis.N, complex)
    bounds = mode.edges[1:] + [np.inf]
    lo = 0.0
    for (kind, al, amp), hi in zip(mode.shells, bounds):
        a_, b_ = lo, min(hi, r_end)
        if b_ > a_:
            c += amp * (_lommel_mode(kind, al, k, b_) - _lommel_mode(kind, al, k, a_))
        lo = hi
        if hi >= r_end:
            break
    if pml is not None:
        key = ("pmlgrid", pml.rp, pml.d, pml.sig, panels)
        if key not in basis._lom:          # J1 on the PML grid: basis + PML only, cached
            r, w = gl_grid([pml.rp, basis.a], panels=panels)
            basis._lom[key] = (r, w, pml.rt(r), jv(1, np.outer(k, r)))
        r, w, rt, J1 = basis._lom[key]
        c += J1 @ ((rt / r) * mode.H(rt) * w)
    return c / np.diag(basis.G)


def spp_mode(b, eps_m, eps_d, k0, neff):
    beta = neff * k0
    pm, pd = np.sqrt(beta**2 - k0**2 * eps_m), np.sqrt(beta**2 - k0**2 * eps_d)
    return StepMode([0, b], [("I", pm, 1 / iv(1, pm * b)), ("K", pd, 1 / kv(1, pd * b))])


def fiber_mode(b, n1, n2, k0, neff):
    u, w = k0 * np.sqrt(n1**2 - neff**2 + 0j), k0 * np.sqrt(neff**2 - n2**2 + 0j)
    return StepMode([0, b], [("J", u, 1 / jv(1, u * b)), ("K", w, 1 / kv(1, w * b))])
