"""Phase 6: likely stock-outs and estimated lost sales - an INFERENCE, not observed stock data.

Rule: for an item-store that recently sold lambda >= 2 units/day (average of the 28 days before),
a run of k zero-sales days has probability e^(-lambda*k) under a Poisson model. If that is < 1%,
the run is flagged as a likely stock-out (or another availability problem, e.g. shelf gap).
Estimated lost sales = k x lambda units, x the item's price that week.

Excluded: days the item had no price (not on sale) and store-days where the WHOLE store sold
almost nothing (closures such as Christmas). Runs longer than 28 days are reported separately as
possible delisting / range changes and are not counted as lost sales.
"""

import json
import math

import numpy as np
import pandas as pd

from utils import config, db, plotting
from utils.stockouts import detect_stockouts

LOOKBACK = config.STOCKOUT_LOOKBACK_DAYS


def load_window(first_d: int):
    con = db.connect()
    params = db.default_params() | {"first_d": first_d}
    skus = con.execute(
        """SELECT DISTINCT item_id, store_id, dept_id, cat_id, state_id
           FROM read_parquet('{sales_long}') ORDER BY item_id, store_id""".format(**params)
    ).df()
    skus["code"] = np.arange(len(skus))
    con.register("skus", skus[["item_id", "store_id", "code"]])
    long = con.execute(
        """SELECT k.code, s.d_num, s.store_id, s.units, s.sell_price, s.is_launched
           FROM read_parquet('{sales_long}') AS s JOIN skus AS k USING (item_id, store_id)
           WHERE s.d_num >= {first_d}
           ORDER BY k.code, s.d_num""".format(**params)
    ).df()
    days = np.sort(long["d_num"].unique())
    n, t = len(skus), len(days)
    if len(long) != n * t:
        raise ValueError("Expected a complete item-store x day grid in the long table")
    # The long table has every SKU for every day, so sorting by (SKU, day) lets us reshape directly.
    units = long["units"].to_numpy().reshape(n, t)
    prices = long["sell_price"].to_numpy(dtype=float).reshape(n, t)
    launched = long["is_launched"].to_numpy().reshape(n, t)
    return skus, days, units, prices, launched


def closed_store_days(skus: pd.DataFrame, units: np.ndarray) -> np.ndarray:
    """Matrix (SKU x day) that is True where the whole store sold < 10% of its median day."""
    closed = np.zeros_like(units, dtype=bool)
    for idx in skus.groupby("store_id").indices.values():
        total = units[idx].sum(axis=0)
        closed[idx] = total < 0.1 * np.median(total)
    return closed


def main() -> None:
    config.ensure_dirs()
    plotting.setup_style()
    max_d = int(db.connect().execute(
        "SELECT MAX(d_num) FROM read_parquet('{sales_long}')".format(**db.default_params())).fetchone()[0])
    window_start = max_d - config.STOCKOUT_WINDOW_DAYS + 1
    skus, days, units, prices, launched = load_window(window_start - LOOKBACK)
    closed = closed_store_days(skus, units)
    valid = launched & ~closed
    first_idx = LOOKBACK  # streaks must start inside the analysis window

    # Quick pre-filter: only SKUs whose 28-day average ever reaches the threshold can be flagged.
    u = np.where(valid, units, 0).astype(float)
    csum = np.cumsum(np.pad(u, ((0, 0), (1, 0))), axis=1)
    roll = (csum[:, LOOKBACK:] - csum[:, :-LOOKBACK]) / LOOKBACK
    candidates = np.flatnonzero(roll.max(axis=1) >= config.STOCKOUT_MIN_AVG_UNITS)

    rows = []
    for i in candidates:
        for f in detect_stockouts(units[i], prices[i], valid[i], LOOKBACK,
                                  config.STOCKOUT_MIN_AVG_UNITS, config.STOCKOUT_MAX_PROB, first_idx):
            rows.append({"code": i, **f})
    flags = pd.DataFrame(rows, columns=["code", "start", "length", "lambda", "probability",
                                        "empirical_probability", "confirmed", "price",
                                        "lost_units", "lost_revenue"])
    cal = pd.read_parquet(config.PROCESSED_DIR / "calendar.parquet")[["d_num", "date"]]
    d2date = dict(zip(cal["d_num"], pd.to_datetime(cal["date"]), strict=True))
    flags = flags.merge(skus, on="code")
    flags["start_date"] = flags["start"].map(lambda s: d2date[int(days[s])])
    flags["end_date"] = flags["start_date"] + pd.to_timedelta(flags["length"] - 1, unit="D")
    flags["ongoing_at_data_end"] = (flags["start"] + flags["length"]) >= len(days)
    short = flags["length"] <= config.STOCKOUT_MAX_STREAK
    # Headline estimate: short streaks that BOTH the Poisson and the empirical check call unlikely.
    flags["counted_as_lost_sales"] = short & flags["confirmed"].astype(bool)
    flags["poisson_only_short"] = short
    flags["item_store_id"] = flags["item_id"] + "_" + flags["store_id"]
    flags = flags.rename(columns={"length": "streak_days", "lambda": "recent_avg_daily_units",
                                  "probability": "poisson_probability", "lost_units": "est_lost_units",
                                  "lost_revenue": "est_lost_revenue"})
    classes = pd.read_parquet(config.PROCESSED_DIR / "item_store_classes.parquet")[
        ["item_store_id", "abc", "xyz", "abc_xyz"]]
    flags = flags.merge(classes, on="item_store_id", how="left")
    keep = ["item_store_id", "item_id", "dept_id", "cat_id", "store_id", "state_id", "abc", "xyz",
            "abc_xyz", "start_date", "end_date", "streak_days", "recent_avg_daily_units",
            "poisson_probability", "empirical_probability", "price", "est_lost_units",
            "est_lost_revenue", "ongoing_at_data_end", "poisson_only_short", "counted_as_lost_sales"]
    flags = flags[keep].sort_values("est_lost_revenue", ascending=False)
    flags.to_parquet(config.PROCESSED_DIR / "stockout_flags.parquet", index=False)

    counted = flags[flags["counted_as_lost_sales"]]
    by_store = counted.groupby("store_id")["est_lost_revenue"].sum().sort_values(ascending=False)
    by_dept = counted.groupby("dept_id")["est_lost_revenue"].sum().sort_values(ascending=False)
    by_store_dept = (counted.groupby(["store_id", "dept_id"])["est_lost_revenue"].sum()
                     .sort_values(ascending=False))
    by_abc = counted.groupby("abc")["est_lost_revenue"].sum()
    window_revenue = float(np.nansum(np.where(valid[:, first_idx:], units[:, first_idx:] * prices[:, first_idx:], 0)))
    eligible = int(len(candidates))

    poisson_only = flags[flags["poisson_only_short"]]

    # How "lumpy" is demand? variance / mean of daily units (Poisson would give exactly 1).
    w_units = np.where(valid[candidates, first_idx:], units[candidates, first_idx:], np.nan)
    dispersion = np.nanvar(w_units, axis=1) / np.nanmean(w_units, axis=1)

    # Alert rule for the recommendation: for an item with at most 1 zero day in the last 4 weeks,
    # the shortest zero-run that BOTH checks call < 1% likely, by its average daily sales.
    alert_rule = {lam: max(2, math.ceil(math.log(1 / config.STOCKOUT_MAX_PROB) / lam))
                  for lam in (2, 3, 5, 10, 20)}

    summary = {
        "window_d_num": [window_start, max_d],
        "window_dates": [str(d2date[window_start].date()), str(d2date[max_d].date())],
        "store_days_excluded_as_closed": int(closed[:, first_idx:].any(axis=0).sum()),
        "skus_eligible_(ever>=2_units_per_day)": eligible,
        "flagged_streaks_total": len(flags),
        "flagged_streaks_counted": len(counted),
        "long_streaks_over_28_days_not_counted": int((~flags["poisson_only_short"]).sum()),
        "short_streaks_not_confirmed_by_empirical_check": int(
            (flags["poisson_only_short"] & ~flags["counted_as_lost_sales"]).sum()),
        "skus_with_flag": int(counted["item_store_id"].nunique()),
        "share_eligible_skus_with_flag": counted["item_store_id"].nunique() / max(eligible, 1),
        "est_lost_revenue_usd": float(counted["est_lost_revenue"].sum()),
        "est_lost_units": float(counted["est_lost_units"].sum()),
        "window_revenue_usd": window_revenue,
        "lost_as_share_of_window_revenue": float(counted["est_lost_revenue"].sum() / window_revenue),
        "median_streak_days": float(counted["streak_days"].median()),
        "poisson_only_streaks": len(poisson_only),
        "poisson_only_skus": int(poisson_only["item_store_id"].nunique()),
        "poisson_only_est_lost_revenue_usd": float(poisson_only["est_lost_revenue"].sum()),
        "median_variance_to_mean_ratio_eligible_skus": float(np.nanmedian(dispersion)),
        "share_eligible_skus_overdispersed_(ratio>1.5)": float(np.nanmean(dispersion > 1.5)),
        "lost_revenue_by_store": by_store.round(0).to_dict(),
        "lost_revenue_by_dept": by_dept.round(0).to_dict(),
        "top5_store_dept": {f"{s} / {d}": round(v) for (s, d), v in by_store_dept.head(5).items()},
        "lost_revenue_share_by_abc": (by_abc / by_abc.sum()).round(4).to_dict(),
        "alert_rule_min_zero_days_by_avg_units": alert_rule,
    }
    (config.RESULTS_DIR / "phase6_summary.json").write_text(json.dumps(summary, indent=2, default=str),
                                                           encoding="utf-8")

    # ---- charts ----
    fig, axes = plotting.plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, series, title, xlabel in (
        (axes[0], by_store, "By store", "Estimated lost sales (US$ thousands)"),
        (axes[1], by_dept, "By department", "Estimated lost sales (US$ thousands)"),
    ):
        s = series.sort_values()
        bars = ax.barh(s.index, s.values / 1e3, color=plotting.SERIES_COLORS[0], height=0.65)
        ax.bar_label(bars, fmt="%.0f", fontsize=8, color=plotting.TEXT_SECONDARY, padding=3)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"INFERRED lost sales from likely stock-outs, {summary['window_dates'][0]} to "
                 f"{summary['window_dates'][1]} (not observed stock data)",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    plotting.save(fig, "p6_lost_sales_store_dept")

    print("Phase 6: likely stock-outs (INFERRED)")
    print(f"  Window {summary['window_dates']}, eligible SKUs {eligible:,}")
    print(f"  Flagged streaks counted: {len(counted):,} on {summary['skus_with_flag']:,} SKUs "
          f"({summary['share_eligible_skus_with_flag']:.1%} of eligible); long gaps not counted: "
          f"{summary['long_streaks_over_28_days_not_counted']}")
    print(f"  Estimated lost sales: ${summary['est_lost_revenue_usd']:,.0f} "
          f"({summary['lost_as_share_of_window_revenue']:.2%} of window revenue)")
    print(f"  Poisson-only (as briefed): {summary['poisson_only_streaks']:,} streaks, "
          f"${summary['poisson_only_est_lost_revenue_usd']:,.0f}")
    print(f"  Median variance/mean of daily demand: "
          f"{summary['median_variance_to_mean_ratio_eligible_skus']:.2f} (Poisson = 1)")
    print("  By store:", {k: f"${v:,.0f}" for k, v in list(summary["lost_revenue_by_store"].items())[:5]})
    print("  By dept:", {k: f"${v:,.0f}" for k, v in summary["lost_revenue_by_dept"].items()})
    print("  Top store/dept:", summary["top5_store_dept"])


if __name__ == "__main__":
    main()
