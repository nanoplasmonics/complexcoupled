from pathlib import Path
import subprocess, sys
p = Path(__file__).resolve().parent / "figures_standard"
for name in ("figure1_aligned", "figure2_legend_center", "figure3_aligned"):
    subprocess.run([sys.executable, str(p / f"plot_{name}.py")], check=True)
