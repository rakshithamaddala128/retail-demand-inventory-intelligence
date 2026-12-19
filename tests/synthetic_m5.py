"""Tiny SYNTHETIC dataset in the exact M5 file format - for the pipeline smoke test only.

It lets us check that every script runs end-to-end without the real (large) Kaggle files.
No number from this fake data is ever used in the analysis or the write-ups.
"""

from pathlib import Path

import numpy as np
import pandas as pd

N_DAYS_SALES = 1941
N_DAYS_CAL = 1969
STORES = [("CA_1", "CA"), ("TX_1", "TX"), ("WI_1", "WI")]
DEPTS = ["FOODS_1", "FOODS_2", "HOBBIES_1", "HOUSEHOLD_1"]
ITEMS_PER_DEPT = 8


def write_synthetic_m5(raw_dir: Path, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    raw_dir.mkdir(parents=True, exist_ok=True)

    # ---- calendar ----
    dates = pd.date_range("2011-01-29", periods=N_DAYS_CAL, freq="D")
    week_idx = np.arange(N_DAYS_CAL) // 7
    cal = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": 11101 + week_idx,
            "weekday": dates.day_name(),
            "wday": (np.arange(N_DAYS_CAL) % 7) + 1,
            "month": dates.month,
            "year": dates.year,
            "d": [f"d_{i}" for i in range(1, N_DAYS_CAL + 1)],
            "event_name_1": None,
            "event_type_1": None,
            "event_name_2": None,
            "event_type_2": None,
        }
    )
    is_xmas = (dates.month == 12) & (dates.day == 25)
    is_sb = (dates.month == 2) & (dates.day == 7)
    cal.loc[is_xmas, ["event_name_1", "event_type_1"]] = ["Christmas", "National"]
    cal.loc[is_sb, ["event_name_1", "event_type_1"]] = ["SuperBowl", "Sporting"]
    for st, offset in (("CA", 0), ("TX", 2), ("WI", 4)):
        cal[f"snap_{st}"] = ((dates.day > offset) & (dates.day <= offset + 10)).astype(int)
    cal.to_csv(raw_dir / "calendar.csv", index=False)

    # ---- items, prices, sales ----
    dow_factor = np.where(np.isin(np.arange(N_DAYS_SALES) % 7, [0, 1]), 1.3, 0.9)
    trend = np.linspace(0.8, 1.2, N_DAYS_SALES)
    sales_rows, price_rows = [], []
    for dept in DEPTS:
        cat = dept.rsplit("_", 1)[0]
        for k in range(1, ITEMS_PER_DEPT + 1):
            item = f"{dept}_{k:03d}"
            base_rate = rng.choice([0.3, 1.0, 3.0, 8.0])
            launch_week = int(rng.choice([0, 0, 0, 40, 120]))
            base_price = round(float(rng.uniform(1, 15)), 2)
            for store, state in STORES:
                weeks = np.arange(launch_week, week_idx.max() + 1)
                # occasional promotions: 15% price cut for a week
                promo = rng.random(len(weeks)) < 0.1
                prices = np.round(base_price * np.where(promo, 0.85, 1.0), 2)
                for w, p in zip(weeks, prices, strict=True):
                    price_rows.append((store, item, 11101 + int(w), float(p)))
                price_by_week = dict(zip(weeks, prices, strict=True))
                day_price = np.array(
                    [price_by_week.get(week_idx[d], np.nan) for d in range(N_DAYS_SALES)]
                )
                snap = cal[f"snap_{state}"].to_numpy()[:N_DAYS_SALES]
                lam = base_rate * dow_factor * trend * (day_price / base_price) ** -1.5
                if cat == "FOODS":
                    lam = lam * np.where(snap == 1, 1.15, 1.0)
                lam = np.nan_to_num(lam, nan=0.0)
                units = rng.poisson(lam)
                units[np.isnan(day_price)] = 0  # not launched yet
                units[is_xmas[:N_DAYS_SALES]] = 0  # stores closed
                if base_rate >= 3:  # inject two stock-outs in the last year
                    for start in rng.integers(1600, 1930, size=2):
                        units[start : start + 5] = 0
                sales_rows.append([f"{item}_{store}_evaluation", item, dept, cat, store, state, *units])

    cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"] + [
        f"d_{i}" for i in range(1, N_DAYS_SALES + 1)
    ]
    pd.DataFrame(sales_rows, columns=cols).to_csv(raw_dir / "sales_train_evaluation.csv", index=False)
    pd.DataFrame(price_rows, columns=["store_id", "item_id", "wm_yr_wk", "sell_price"]).to_csv(
        raw_dir / "sell_prices.csv", index=False
    )


if __name__ == "__main__":
    import sys

    write_synthetic_m5(Path(sys.argv[1]))
