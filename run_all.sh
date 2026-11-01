#!/usr/bin/env bash
# Reproduce every figure and the main numbers of the paper (about 15-20 minutes on two CPU cores).
set -e
cd "$(dirname "$0")"
echo "Fig. 1  (geometry schematic)";            python3 figgeom2.py
echo "Fig. 2  (convergence + radius sweep, PML)"; python3 pmlfig2.py && python3 figpml2.py
echo "Fig. 3  (modal picture, closed pipe + PML)"; python3 modes.py && python3 modes_pml.py && python3 figmodes.py
echo "Fig. 4  (closed pipe vs PML)";            python3 compare2.py && python3 figpml.py
echo "Fig. 5  (three-layer air-gap sweep)";     python3 gap.py && python3 gapfast.py && python3 figgap.py
echo "Silver-model bracket (Sec. 4.1)";         python3 matcheck.py
echo "Done. Figures: geometry2.png fig2_pml.png modes_figure.png pml_vs_pec.png gap_sweep.png"
