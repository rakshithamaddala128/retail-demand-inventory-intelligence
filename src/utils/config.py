"""Project-wide settings: folder paths and the business assumptions in one place.

Every assumption used in the analysis lives here, so it is easy to find, explain and change.
"""

import os
from pathlib import Path

# Project root = two folders up from this file (src/utils/config.py -> project root).
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# The data and report folders can be redirected with environment variables. This is only used
# by the automated smoke test (it runs the pipeline on a tiny synthetic dataset in a temp folder
# so the real outputs are never overwritten). Normal runs use the defaults below.
DATA_DIR = Path(os.environ.get("RDI_DATA_DIR", PROJECT_ROOT / "data"))
REPORTS_DIR = Path(os.environ.get("RDI_REPORTS_DIR", PROJECT_ROOT / "reports"))

RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
POWERBI_DIR = DATA_DIR / "powerbi"
FIGURES_DIR = REPORTS_DIR / "figures"
RESULTS_DIR = REPORTS_DIR / "results"  # small JSON/CSV files with the key numbers per phase
SQL_DIR = PROJECT_ROOT / "sql"

SALES_FILE = RAW_DIR / "sales_train_evaluation.csv"
CALENDAR_FILE = RAW_DIR / "calendar.csv"
PRICES_FILE = RAW_DIR / "sell_prices.csv"

# Main processed table (59M rows): item x store x day with units, price and revenue.
SALES_LONG_FILE = PROCESSED_DIR / "sales_long.parquet"

# DuckDB settings to stay friendly to a laptop. DuckDB spills to disk above this limit.
DUCKDB_MEMORY_LIMIT = os.environ.get("RDI_DUCKDB_MEMORY", "4GB")

# ---------------------------------------------------------------------------------------------
# Business assumptions (ASSUMED, not in the data - state them whenever results are shown)
# ---------------------------------------------------------------------------------------------
ANALYSIS_WEEKS = 52          # ABC-XYZ uses the most recent 52 weeks (current relevance)
ABC_A_CUTOFF = 0.80          # A = items making up the first 80% of revenue
ABC_B_CUTOFF = 0.95          # B = next 15% (80-95%); C = last 5%
XYZ_X_MAX_CV = 0.5           # X = steady weekly demand (CV <= 0.5)
XYZ_Y_MAX_CV = 1.0           # Y = variable (0.5 < CV <= 1.0); Z = erratic (CV > 1.0)
SBC_ADI_CUTOFF = 1.32        # Syntetos-Boylan: average demand interval above this = intermittent
SBC_CV2_CUTOFF = 0.49        # Syntetos-Boylan: CV^2 of non-zero demand sizes above this = lumpy/erratic

FORECAST_HORIZON = 28        # days held out and forecast
LEAD_TIME_DAYS = 7           # ASSUMED supplier lead time
SERVICE_LEVEL_Z = 1.65       # z for a 95% cycle service level
ORDER_COVER_DAYS = 14        # ASSUMED order quantity = 14 days of average demand
SIM_DAYS = 182               # simulate the last ~6 months
PARAM_DAYS = 182             # demand stats for the simulation come from the 6 months BEFORE it

STOCKOUT_MIN_AVG_UNITS = 2.0  # only check items that usually sell >= 2 units/day
STOCKOUT_LOOKBACK_DAYS = 28   # "recent demand" = average of the 28 days before a zero streak
STOCKOUT_MAX_PROB = 0.01      # flag a zero streak if P(streak | Poisson) < 1%
STOCKOUT_MAX_STREAK = 28      # longer zero runs are more likely delisting/range change -> reported separately
STOCKOUT_WINDOW_DAYS = 364    # look for stock-outs in the most recent year


def ensure_dirs() -> None:
    """Create output folders if they don't exist yet."""
    for folder in (PROCESSED_DIR, POWERBI_DIR, FIGURES_DIR, RESULTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def check_raw_files() -> None:
    """Fail fast with a clear message if the raw M5 files are missing."""
    missing = [p.name for p in (SALES_FILE, CALENDAR_FILE, PRICES_FILE) if not p.exists()]
    if missing:
        raise SystemExit(
            f"Missing raw data file(s) in {RAW_DIR}: {', '.join(missing)}.\n"
            "Download m5-forecasting-accuracy.zip from Kaggle and run: python src/00_unzip_data.py"
        )
