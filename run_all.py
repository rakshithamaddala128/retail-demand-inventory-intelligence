"""Run the whole pipeline with one command:   python run_all.py

Steps run in order; the pipeline stops at the first failure.
Optional: python run_all.py --from 4   (start from step 04, reusing earlier outputs)
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    "src/00_unzip_data.py",
    "src/01_load_reshape.py",
    "src/02_demand_patterns.py",
    "src/03_abc_xyz.py",
    "src/04_forecast.py",
    "src/05_inventory_policy.py",
    "src/06_stockouts.py",
    "src/07_powerbi_export.py",
    "src/08_run_notebook.py",
    "src/09_dashboard_preview.py",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="start", type=int, default=0, help="first step number to run")
    args = parser.parse_args()

    t_all = time.time()
    for step in STEPS:
        number = int(Path(step).name[:2])
        if number < args.start:
            continue
        print(f"\n=== {step} ===", flush=True)
        t0 = time.time()
        result = subprocess.run([sys.executable, str(ROOT / step)], cwd=ROOT)
        if result.returncode != 0:
            sys.exit(f"\nFAILED at {step} (exit code {result.returncode}). Fix it and rerun with --from {number}.")
        print(f"--- {step} finished in {time.time() - t0:,.0f}s", flush=True)
    print(f"\nAll steps done in {(time.time() - t_all) / 60:,.1f} minutes.")


if __name__ == "__main__":
    main()
