"""End-to-end smoke test: run the whole pipeline on a tiny SYNTHETIC dataset in a temp folder.

Checks that every step runs and writes its outputs. It does not check business numbers
(the data is fake). Takes about a minute.
"""

import os
import subprocess
import sys
from pathlib import Path

from synthetic_m5 import write_synthetic_m5

ROOT = Path(__file__).resolve().parents[1]


def test_pipeline_runs_end_to_end(tmp_path):
    data_dir, reports_dir = tmp_path / "data", tmp_path / "reports"
    write_synthetic_m5(data_dir / "raw")
    real_notebook = ROOT / "notebooks" / "analysis.ipynb"
    notebook_before = real_notebook.read_bytes()
    env = os.environ | {"RDI_DATA_DIR": str(data_dir), "RDI_REPORTS_DIR": str(reports_dir),
                        "RDI_DUCKDB_MEMORY": "1GB"}
    result = subprocess.run([sys.executable, str(ROOT / "run_all.py")], cwd=ROOT, env=env,
                            capture_output=True, text=True, timeout=900)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]

    for name in ("dim_item", "dim_store", "dim_date", "fact_sales_weekly", "fact_forecast",
                 "fact_stockout_flags"):
        assert (data_dir / "powerbi" / f"{name}.csv").stat().st_size > 0
    for n in range(1, 7):
        assert list((reports_dir / "results").glob(f"phase{n}_*")), f"no results for phase {n}"
    assert len(list((reports_dir / "figures").glob("*.png"))) >= 8
    # The notebook ran on the synthetic results into the temp folder; the real one is untouched.
    assert (reports_dir / "analysis.ipynb").exists()
    assert real_notebook.read_bytes() == notebook_before
