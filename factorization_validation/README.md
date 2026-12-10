# Fig. 2(a): convergence of the silver-wire to silica-fibre coupling efficiency

Coupling efficiency η from the surface plasmon of a silver nanowire (radius 164 nm,
ε = −18.30 + 0.48i) to the TM01 mode of a silica nanofibre (radius 342 nm, n = 1.457) in vacuum
at λ = 633 nm, against the number N of Bessel basis functions, with a radial PML
(pipe radius 1.6 µm, PML from 1.2 µm, σ0 = 6).

Two formulations:

- **Transverse field expanded** (submitted form): H_φ is expanded in the basis and E_z is found
  from H_φ by dividing by the permittivity, which projects 1/ε.
- **Transverse and longitudinal expanded** (inverse rule): E_z is also expanded, in J0
  functions. The permittivity matrix Q is formed and inverted,
  K = k0²⟨μ⟩ − Γ Q⁻¹ Γ.

Each formulation is evaluated twice: once with the incident plasmon injected as the analytic
Sommerfeld mode, and once with it injected as the mode solved in the basis.

## What is recovered and what is new

| File | Status |
|---|---|
| `recovered/fig2a.csv` | **Recovered.** The convergence data as written on 8 Dec 2026, 20:45. These are the only data the published figure uses. The values are rounded to 4 decimals, as saved, and are not interpolated or smoothed. |
| `recovered/fig2a.png` | **Recovered.** The final figure as drawn on 8 Dec 2026, 20:55. |
| `recovered/li_test.json` | **Recovered.** An earlier run (20:09) of the same calculation at N = 80, 120, 160, 200, 240, 320, 400, 480, 560, 640, 720 and 800, at full precision. It also records the plasmon n_eff, the fibre n_eff error and a count of spurious modes. Its efficiencies agree with the CSV at the shared values of N. |
| `fig2a_compute.py` | **Recovered code.** The physics is verbatim from the cell that wrote the CSV. Only the import path and the output file name were changed. |
| `fig2a_plot.py` | **Recovered code, adapted.** Its plotting lines are verbatim from the cell that drew the final figure. The session's private style helpers were replaced with equivalent plain matplotlib settings. |
| `besselmm.py` | **Unchanged.** Byte-identical to `scripts/besselmm.py` in the handoff archive. |
| `rerun_check.csv` | **New calculation (10 Dec 2026).** `fig2a_compute.py` re-run, written only as a reproduction check. |
| `fig2a.png` | **New drawing (10 Dec 2026)** of the recovered CSV with `fig2a_plot.py`. |

## Reproduce

```
python fig2a_compute.py fig2a.csv              # about 70 s
python fig2a_plot.py fig2a.csv fig2a.png
```

Requirements: Python 3 with NumPy, SciPy and Matplotlib. The check run used Python 3, NumPy 2.5.3,
SciPy 1.18.1 and Matplotlib 3.11.2.
