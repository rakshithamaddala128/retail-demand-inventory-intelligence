"""Step 0: unzip the M5 files you downloaded from Kaggle into data/raw/.

Usage:
    python src/00_unzip_data.py                      # looks for ~/Downloads/m5-forecasting-accuracy.zip
    python src/00_unzip_data.py path/to/the.zip      # or give the path

Only the three files the project needs are extracted, by exact name (this also protects against
"zip slip", where a malicious zip tries to write files outside the target folder).
Raw files are never edited after this step.
"""

import sys
import zipfile
from pathlib import Path

from utils import config

NEEDED = ("sales_train_evaluation.csv", "calendar.csv", "sell_prices.csv")
DEFAULT_ZIP = Path.home() / "Downloads" / "m5-forecasting-accuracy.zip"


def main() -> None:
    if all((config.RAW_DIR / name).exists() for name in NEEDED):
        print(f"Raw files already in {config.RAW_DIR} - nothing to do.")
        return

    zip_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ZIP
    if not zip_path.exists():
        raise SystemExit(
            f"Could not find {zip_path}.\nDownload it from "
            "https://www.kaggle.com/competitions/m5-forecasting-accuracy/data "
            "(accept the competition rules first) and pass its path to this script."
        )

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        # Map each member's plain file name to its full name inside the zip.
        members = {Path(m).name: m for m in zf.namelist() if not m.endswith("/")}
        missing = [n for n in NEEDED if n not in members]
        if missing:
            raise SystemExit(f"The zip does not contain: {', '.join(missing)}")
        for name in NEEDED:
            target = config.RAW_DIR / name
            with zf.open(members[name]) as src, open(target, "wb") as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
            print(f"Extracted {name} ({target.stat().st_size / 1e6:,.1f} MB)")


if __name__ == "__main__":
    main()
