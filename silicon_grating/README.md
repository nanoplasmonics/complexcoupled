# Silicon Bragg grating — full-vector CCMT validation

Companion numerical archive for `nanoplasmonics/complexcoupled`. Original scripts, numerical data and logs are preserved byte-for-byte from the updated handover. No solver was executed in preparing this archive. See `HANDOVER_UPDATED.md` for the original research summary and `AUDIT.md` for packaging checks and limitations.

## Model and scope

220 nm silicon thickness, 500 nm reference width, 540/464 nm peak widths, 328 nm pitch, assumed 50% duty cycle, silicon/silica indices 3.476/1.444, 1.2 µm square transverse domain, 20 nm mesh, PEC boundaries, symmetry reduction, no PML. The reduced basis has 20 modes; the complete symmetry-reduced basis has 1770. The Gaussian grating has 2000 periods and the envelope is exp(-(j-999.5)^2/200000). The uniform comparator uses the same peak widths, not the equal-corrugation geometry of the published uniform device. Material indices are constant. The calculated stopband is near 1577 nm, not the published nominal 1550 nm; no wavelength shift was applied.

## Environment

Run from this directory on a Unix-like system (the staged benchmark imports `resource`). Python 3 with NumPy, SciPy and Matplotlib is required. Exact historical package versions, Python version and BLAS build were not recorded in the supplied files; requirements are intentionally unpinned. Use a separate working copy to preserve original logs. Dense full-basis operations need substantial RAM and staged checkpoints need several GB of free disk space.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

The scripts use `exec` of source fragments; keep all Python files together. `pec_reselect.npz` contains the original reference eigenvalue and ranking data, not the full eigenvectors. The scripts regenerate the reference eigenvectors. To regenerate the ranking cache itself, optionally run `python -u pec_reselect.py 1.2` in a separate working copy. Eigenmode ordering can depend on the numerical library; check selected indices against the logs.

## Independent Bloch validation

```sh
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python -u retry_1550.py > retry_1550.reproduced.log
python -u retry_target.py > retry_target.reproduced.log 2>&1
python -u cell20.py > cell20.reproduced.log
```

`retry_target.py` is the original script: its 1578 nm result precedes a known variable-name collision on the subsequent 1550 nm iteration. A nonzero exit is expected; use the separate 1550 nm script for that wavelength. Do not interpret the traceback as invalidating the preceding recorded result. The reduced Bloch script depends on `fastscan20.py`; both depend on `pec_reselect.py`, `validate_12.py`, `fdccmt.py` and the ranking cache as applicable.

## 2000-period spectra

```sh
python -u sweep.py > sweep.reproduced.log
```

The script emits RESULT rows: wavelength (nm), R_apodized, T_apodized, R_uniform, T_uniform. The uniform calculation uses binary powering of one period. The original complete CSV and figures are supplied. The original sweep log has a NUL-filled gap; `recover.py`, `recover_remaining.py`, and `recover_final.py` and their logs preserve the recovery batches. They can be run separately if needed. The existing CSV covers 1540–1610 nm in 0.5 nm steps; all 141 rows match recorded RESULT lines to floating-point precision. No interpolation of missing wavelengths was used. The original plotting/CSV assembly script was not recovered; the supplied figures and CSV are unchanged.

## Efficiency benchmarks

Long-grating CCMT timing (two BLAS threads):

```sh
python -u timing_ccmt.py > timing_ccmt.reproduced.log
```

Small-grating CCMT and conventional benchmark (one BLAS thread):

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -u bench_ccmt_small.py > bench_ccmt_small.reproduced.log
# Run each stage independently; append to a new log.
for i in 0 1 2; do python -u bench_staged.py 1.2 2 mode "$i" >> staged.reproduced.log 2>&1 || break; done
for i in 0 1 2 3 4; do python -u bench_staged.py 1.2 2 interface "$i" >> staged.reproduced.log 2>&1 || break; done
cp checkpoint_interface_0.npz checkpoint_0.npz
for i in 1 2 3 4; do python -u bench_staged.py 1.2 2 cascade "$i" >> staged.reproduced.log 2>&1 || break; done
```

Check successful completion of each loop before starting the next. The two-period envelope has three distinct widths including the port; indices 0, 1, 2 generate them. Checkpoint files are intentionally excluded. `staged.log` preserves successful stage timings and the intervening failed attempts for provenance. Four- and eight-period conventional results were not completed.

### Measured versus projected

| Quantity | Status | Time |
|---|---|---:|
| Two-period full-basis conventional, successful stages including I/O | Measured | 113.51 s |
| Two-period CCMT including setup | Measured | 10.47 s |
| Two-period end-to-end ratio | Derived from measured times | 10.8× |
| Two-period post-setup component ratio | Derived, not end-to-end | ~3540× |
| 2000-period CCMT apodized at 1550 / 1578 nm, excluding setup | Measured | 1.903 / 1.784 s |
| 2000-period CCMT uniform at 1550 / 1578 nm, excluding setup | Measured | 0.0132 / 0.0199 s |
| 141-point CCMT sweep | Projected from two timings | ~4.5 min |
| 141-point full-basis conventional sweep | Projected from staged unit costs | ~127 days |
| Long-grating ratio | Projected, not controlled benchmark | ~40,000× |
| CCMT with reference basis rebuilt at every wavelength | Projected, not simulated | ~29 min |
| Dispersive-case ratio under that assumption | Projected | ~6300× |

The long-grating conventional estimate assumes 2000 distinct grating widths, approximately 2000 independent interface matchings and 4000 cascades per wavelength. It assumes reuse of reversed interfaces and fixed matrix dimensions; caching, equivalent mesh geometries, truncation and better cascading may reduce cost. Thread settings differ between the small conventional and long CCMT timing runs. The uniform conventional single-period assembly time (22.44 s at 1550 nm) excludes finite-grating powering and port interfaces. Material dispersion may require a new reference basis per wavelength; the common cross-section basis and reduced matching/cascading advantages remain. A fixed basis with dispersive perturbations is unvalidated. The 29-minute projection uses ~10.4 s setup per wavelength and ~1.84 s propagation/matching; it is not a dispersive simulation.

## Limitations and reference

The benchmark establishes agreement on the same discretization, not mesh/domain convergence or quantitative agreement with experiment. A converged truncated conventional comparator and full conventional spectrum remain outstanding. See the original handover for further caveats.

Reference: *Sidelobe-Suppressed Silicon Waveguide Gratings Through Asymmetrically-Apodized Corrugations*. The supplied publisher PDF is omitted from this public-facing package because redistribution rights were not established. No license is assigned to the research code by this packaging step; the repository owner should apply the appropriate repository license.
