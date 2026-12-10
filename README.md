# Coefficient-space mode matching

Research code and numerical data accompanying Reuven Gordon's manuscript, *Coefficient-space mode matching: an efficient waveguide-expansion method for non-periodic structures with loss and gain*.

## Reproduce the manuscript figures

Create a Python environment, install the dependencies and run:

```sh
python -m pip install -r requirements.txt
python reproduce_figures.py
```

CairoSVG also requires a system Cairo library. The scripts write PDF, SVG and PNG files in `figures_standard/`. All three regenerated PNGs were compared pixel-for-pixel with the approved figures on 10 December 2026 and matched exactly. This test reproduces the plots from saved data, not the underlying electromagnetic simulations.

| Result | Scripts and data |
|---|---|
| Fig. 1: junction and convergence | `figures_standard/plot_figure1_aligned.py`, `recalculated/stable_conv.jsonl`, `recalculated/low_basis_extended.jsonl`, `fig1_blue_silica_final.svg` |
| Fig. 2: radiation and PML | `figures_standard/plot_figure2_legend_center.py`, `recalculated/radiation_stable.jsonl` |
| Fig. 3: grating | `figures_standard/plot_figure3_aligned.py`, `files/ccmt_reflection_complete.csv`; three benchmark pairs embedded in plotting script |
| Inverse-factorization validation | `factorization_validation/` (see its README) |
| Nanowire laser | `laser/`, with archived logs in `laser/logs/` |
| Additional calculations | `original/`, `recalculated/` |

## Numerical calculations

The archived scripts are research prototypes. Run the radial calculations from `recalculated/`, using the local `besselmm.py` and `stable_helpers.py`. For example, `python stable_conv.py` and `python low_basis_extended.py` print JSON records; redirect to new files to avoid overwriting the archived data. `python radiation_stable.py` resumes the local JSONL file; use a separate working copy for a fresh run. `position_scan.py`, `position_scan_fine.py` and `stable_scan.py` contain PML sensitivity tests. The laser scripts use the earlier solver in `original/complexcoupled/`; `python laser/nanowire_reverse.py 320 9` runs the full round-trip threshold test with PML strength 9. Earlier laser logs include unsuccessful or incomplete attempts; they are not final results. No solver reruns were performed in preparing this package.

## Silicon grating reproducibility

The complete full-vector solver handover is included in `silicon_grating/`. See its README for solver, sweep and benchmark commands, and AUDIT.md for provenance and limitations. The archived spectrum matches the manuscript plotting dataset exactly. The measured two-period speedup is approximately 10.8; long-grating speedups are projections. Mesh/domain convergence and a converged truncated conventional comparator have not been established. The uniform reflectance plot uses shape-preserving interpolation between saved samples. The original solver scripts have not been rerun during integration.

## Release status

Staging package, not yet published. Historical scripts may retain environment-specific paths and have not all been execution-tested. No new license has been selected; retain the repository's existing license or obtain author approval before adding one. Do not replace existing repository files blindly. No publisher PDFs or manuscript submission files are included.
