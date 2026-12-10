"""Multi-section (staircase) mode matching with scattering matrices.
All interface overlaps come from basis coefficients (overlap()), so no grids."""
import numpy as np
from besselmm import overlap

def interface_S(A, B):
    """S-matrix of the A|B interface in modal amplitudes:
       [a-; b+] = [[S11,S12],[S21,S22]] [a+; b-]."""
    O = overlap(A, B)
    P = O / A.Nmode[:, None]            # N_A^-1 O
    Q = O.T / B.Nmode[:, None]          # N_B^-1 O^T
    I = np.eye(len(A.beta))
    X = np.linalg.inv(I + P @ Q)
    S11 = X @ (I - P @ Q)
    S12 = 2 * X @ P
    S21 = Q @ (I + S11)
    S22 = Q @ S12 - np.eye(len(B.beta))
    return [S11, S12, S21, S22]

def prop_S(sec, h):
    ph = np.diag(np.exp(1j * sec.beta * h))
    Z = np.zeros_like(ph)
    return [Z, ph, ph, Z]

def star(A, B):
    """Redheffer star product: A on the left, B on the right."""
    A11, A12, A21, A22 = A; B11, B12, B21, B22 = B
    I = np.eye(A22.shape[0])
    D = np.linalg.inv(I - A22 @ B11)
    F = np.linalg.inv(I - B11 @ A22)
    return [A11 + A12 @ B11 @ D @ A21,
            A12 @ F @ B12,
            B21 @ D @ A21,
            B22 + B21 @ A22 @ F @ B12]

def stack_S(sections, thicknesses):
    """S-matrix from the LEFT face of sections[0] (a finite slice, or the
    reference plane if thickness 0) through to the semi-infinite last section."""
    S = prop_S(sections[0], thicknesses[0])
    for i in range(len(sections) - 1):
        S = star(S, interface_S(sections[i], sections[i + 1]))
        if i + 1 < len(sections) - 1:
            S = star(S, prop_S(sections[i + 1], thicknesses[i + 1]))
    return S

def inject(W, S1, SR, c_inc, beta_inc):
    """Analytic incident field (basis coefficients c_inc, propagation constant
    beta_inc) in wire section W, hitting a stack whose first section is S1 and
    whose S-matrix from S1's left face is SR. Returns (a_minus in W, transmitted
    forward amplitudes in the last section)."""
    k0 = W.k0
    O = overlap(W, S1)
    gE = (beta_inc / k0) * (c_inc @ W.M @ S1.C)
    gH = (W.beta / k0) * (W.C.T @ W.M @ c_inc)
    R = SR[0]; I = np.eye(len(S1.beta))
    A = np.diag(S1.Nmode) @ (I + R) + O.T @ (O / W.Nmode[:, None]) @ (I - R)
    bp = np.linalg.solve(A, gE + O.T @ (gH / W.Nmode))
    am = (gH - O @ (I - R) @ bp) / W.Nmode
    return am, SR[2] @ bp


class FastGap:
    """Wire | homogeneous layer | fiber, for many layer thicknesses.
    The homogeneous layer's modes are the basis modes, so its propagator is a
    diagonal phase phi. With S_af fixed, the stack seen from the wire is
        R(g) = phi S11 phi,   T(g) = S21 phi      (no inversions),
    and the injection system reuses precomputed products."""

    def __init__(self, W, A, F, c_inc, beta_inc):
        k0 = W.k0
        self.A, self.S = A, interface_S(A, F)
        O = overlap(W, A)
        self.N1 = A.Nmode
        self.Q = O.T @ (O / W.Nmode[:, None])                         # O^T N0^-1 O
        gE = (beta_inc / k0) * (c_inc @ W.M @ A.C)
        gH = (W.beta / k0) * (W.C.T @ W.M @ c_inc)
        self.rhs = gE + O.T @ (gH / W.Nmode)

    def transmitted(self, g):
        phi = np.exp(1j * self.A.beta * g)
        R = phi[:, None] * self.S[0] * phi[None, :]
        Amat = self.N1[:, None] * R + self.Q @ (-R)
        Amat[np.diag_indices_from(Amat)] += self.N1
        Amat += self.Q
        bp = np.linalg.solve(Amat, self.rhs)
        return self.S[2] @ (phi * bp)
