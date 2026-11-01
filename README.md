# complexcoupled

Coefficient-space mode matching with complex coupled mode theory (CCMT).

This repository contains the code for the paper *"Coefficient-space mode matching: an efficient waveguide-expansion method for non-periodic structures with loss and gain"* (R. Gordon, submitted to Optics Express). It reproduces every figure and the main numbers in the paper.

## What the method does

Every section of a structure that is uniform along z (a metal nanowire, a fiber, an air gap, ...) is expanded in one shared orthogonal basis: the TM0m modes of a perfectly conducting pipe of radius `a`,

    H_phi(rho) = sum_m c_m J1(k_m rho),   k_m = j_{0,m} / a

Because all sections share the basis:

- **Each section is a small eigenproblem** `K c = beta^2 M c` (the CCMT/Galerkin form). For step-index sections every entry of `K` and `M` is a closed-form Lommel integral, so no spatial grid is needed.
- **Interface overlaps are matrix products** on coefficients, `O = diag(beta1/k0) C1^T M1 C2`, with no spatial integration.
- **Analytic modes** (for example the Sommerfeld SPP of a metal wire, or the TM01 mode of a fiber) enter only through their basis coefficients, which are also closed-form (Wronskian/Lommel integrals).
- **Loss, gain and a radial PML** need no change: the matrices stay complex symmetric, so the unconjugated orthogonality used in the matching holds.
- **Multilayer structures** are cascaded with scattering matrices (Redheffer star product). A homogeneous layer needs no eigensolve, because its modes are the basis modes themselves.

The worked example is a silver nanowire (radius 164 nm) butt-coupled to a silica nanofiber (radius 342 nm) at 633 nm, following Chen, Sandoghdar and Agio, Nano Lett. 9, 3756 (2009).

## Requirements

Python 3.9 or newer, with NumPy, SciPy and Matplotlib:

```bash
pip install -r requirements.txt
```

## Quick start

Reproduce all figures (about 15–20 minutes on two CPU cores):

```bash
./run_all.sh
```

Or compute a single junction in a few seconds:

```python
import numpy as np
from besselmm import *

lam = 0.633                      # wavelength (um); all lengths in micrometres
k0 = 2 * np.pi / lam
eps_ag = -18.30 + 0.48j          # silver, Johnson & Christy at 633 nm
b1, b2, n_si = 0.164, 0.342, 1.457

# shared basis with a radial PML from 1.2 um to 1.6 um
B = Basis(1.6, 320)
P = PML(1.2, 0.4, 6)
pm = pml_matrices(B, P)          # computed once, shared by all sections

wire  = PMLSection(B, [b1], [eps_ag, 1.0], k0, P, pm)
fiber = PMLSection(B, [b2], [n_si**2, 1.0], k0, P, pm)

# analytic modes, entered through their basis coefficients (closed form)
ns = sommerfeld_neff(b1, eps_ag, 1.0, k0, 1.08 + 0.002j)
nf = fiber_tm01_neff(b2, n_si, 1.0, k0, 1.13)
c_spp = project_closed(B, spp_mode(b1, eps_ag, 1.0, k0, ns), 1.2, P)
c_tm  = project_closed(B, fiber_mode(b2, n_si, 1.0, k0, nf), 1.2, P)

# match at the interface and read off the efficiency into TM01
t, r = match_input(wire, fiber, c_spp, ns * k0)
q = pick_by_field(fiber, c_tm)
P_in = analytic_power(spp_H(b1, eps_ag, 1.0, k0, ns),
                      lambda x: np.where(x < b1, eps_ag, 1.0), ns * k0, k0, [0, b1, 1.2])
print("eta =", abs(t[q])**2 * fiber.power(q) / P_in)    # about 0.959
```

## Files

### Library

| File | Contents |
| --- | --- |
| `besselmm.py` | Basis, cached Lommel integrals, section eigenproblems (closed pipe `Section`, PML `PMLSection`), analytic SPP and fiber modes, closed-form projection (`project_closed`), single-interface matching (`match`, `match_input`), mode identification (`pick_by_field`) |
| `smatrix.py` | Interface S-matrices, propagation, Redheffer star product, injection of an analytic field into a cascade (`inject`), and the fast path for a homogeneous layer of variable thickness (`FastGap`) |

### Figures and numbers in the paper

| Paper item | Compute | Plot | Output |
| --- | --- | --- | --- |
| Fig. 1, geometry | — | `figgeom2.py` | `geometry2.png` |
| Fig. 2, convergence and radius sweep (PML) | `pmlfig2.py` | `figpml2.py` | `fig2_pml.png` |
| Fig. 3, modal picture (closed pipe, PML in panel f) | `modes.py`, `modes_pml.py` | `figmodes.py` | `modes_figure.png` |
| Fig. 4, closed pipe versus PML | `compare2.py` | `figpml.py` | `pml_vs_pec.png` |
| Fig. 5, three-layer air-gap sweep | `gap.py`, then `gapfast.py` | `figgap.py` | `gap_sweep.png` |
| Sec. 4.1, silver-model bracket | `matcheck.py` | — | printed |
| Table 1, timings | `testclosed.py`, `testcache.py`, `gapfast.py` | — | printed |
| Sec. 5.3, eigen-decomposition conditioning | `diageig.py` | — | printed |

Compute scripts write `.json` files that the plot scripts read, so run them in the order shown (as `run_all.sh` does). Timings depend on hardware; the paper's were measured on two CPU cores.

## Conventions and notes

- **Units and convention:** lengths in micrometres, time dependence exp(−iωt), propagation exp(iβz), free-space impedance set to 1.
- **Forward branch:** β is chosen with Re β + Im β > 0, which covers propagating, lossy and evanescent modes. In gain media a forward mode can grow (Im β < 0), so the branch should then be chosen by power flow or continuity from the lossless limit.
- **Sharp metal corners** converge slowly in any global basis; for the butt coupler, η is quoted as 96 ± 1%.
- **PML and exceptional points:** PML sections can contain nearly coalescing mode pairs. Single-mode quantities (η, reflection) and the total H_phi are reliable; per-mode powers summed over PML modes are not. Use a large closed pipe (`Section`) for modal power bookkeeping.
- **Stored section data:** each section stores its eigenvectors as columns of `C` (basis coefficients of H_phi), the propagation constants `beta`, and the unconjugated norms `Nmode`.

## Citation

If this code is useful in your work, please consider citing the paper above and the CCMT mode solver it builds on:

T. DeWolf and R. Gordon, "Complex coupled mode theory electromagnetic mode solver," Opt. Express 25, 28337–28351 (2017).

## Acknowledgment

The code was written and run with the help of Claude (Anthropic), an AI assistant, and reviewed by the author.

## License

Released into the public domain under [the Unlicense](https://unlicense.org) (see `LICENSE`). You may use, modify and redistribute it for any purpose without restriction. Citing the paper is appreciated but not required.
