"""Phase 3: ABC-XYZ classification of every item x store (SKU), plus Syntetos-Boylan.

ABC = how much revenue the SKU brings (value). XYZ = how predictable its weekly demand is.
Window: the most recent 52 weeks, so the classes describe the business as it is now.
Outputs: data/processed/item_store_classes.parquet, charts, reports/results/phase3_*.
"""

import json

import numpy as np
import pandas as pd

from utils import config, db, plotting
from utils.classification import abc_class, adi_from_counts, is_intermittent, sbc_class, xyz_class

POLICY = {
    "AX": "High value, steady: automatic replenishment, high service target (98-99%), small frequent orders, lean safety stock.",
    "AY": "High value, variable: forecast-driven orders with safety stock at a high service target (97-98%); review weekly and plan for promotions/events.",
    "AZ": "High value, erratic: manage by exception - planner review, demand sensing, supplier agreements for fast top-ups; hold safety stock only where margin justifies it.",
    "BX": "Medium value, steady: automatic reorder point, 95% service target.",
    "BY": "Medium value, variable: periodic review (weekly) with safety stock, 95% service target.",
    "BZ": "Medium value, erratic: periodic review, moderate buffer; use intermittent-demand forecasting (Croston/SBA) where flagged.",
    "CX": "Low value, steady: order in larger, less frequent batches (min-max) to cut handling cost; 90% service target.",
    "CY": "Low value, variable: periodic review, low safety stock, 90% service target.",
    "CZ": "Low value, erratic: minimal stock or order on demand; review the range for delisting candidates.",
}


def compute_stats() -> pd.DataFrame:
    max_d = db.connect().execute(
        "SELECT MAX(d_num) FROM read_parquet('{sales_long}')".format(**db.default_params())
    ).fetchone()[0]
    window = config.ANALYSIS_WEEKS * 7
    start_d = int(max_d) - window + 1
    db.run_sql_file(db.connect(), "04_item_store_stats.sql", start_d=start_d, window_days=window)
    stats = pd.read_parquet(config.PROCESSED_DIR / "item_store_stats.parquet")
    stats.attrs["start_d"], stats.attrs["end_d"] = start_d, int(max_d)
    return stats


def classify(stats: pd.DataFrame) -> pd.DataFrame:
    df = stats[stats["launched_days"] > 0].copy()  # SKUs not on sale in the window are excluded
    df["abc"] = abc_class(df["revenue"])
    # Coefficient of variation of WEEKLY demand. Needs >= 8 full weeks on sale to be meaningful;
    # newer SKUs are put in Z (unpredictable) because we can't yet show they are predictable.
    cv = df["sd_weekly_units"] / df["mean_weekly_units"]
    cv = cv.where(df["mean_weekly_units"] > 0, np.inf)
    df["cv_weekly"] = cv.where(df["full_weeks"] >= 8, np.nan)
    df["xyz"] = xyz_class(df["cv_weekly"])
    df["abc_xyz"] = df["abc"] + df["xyz"]
    # Syntetos-Boylan on DAILY data: ADI = launched days / days with a sale.
    df["adi"] = adi_from_counts(df["launched_days"], df["selling_days"])
    df["cv2_sale_size"] = (df["sd_sale_size"] / df["mean_sale_size"]) ** 2
    df["intermittent"] = is_intermittent(df["adi"].to_numpy())
    df["sbc_class"] = sbc_class(df["adi"], df["cv2_sale_size"])
    # Same rule on WEEKLY buckets (weeks on sale / weeks with a sale). With weekly replenishment
    # this is the bucket that matters for stocking; daily ADI flags almost everything.
    df["adi_weekly"] = adi_from_counts(df["full_weeks"], df["selling_weeks"])
    df["intermittent_weekly"] = is_intermittent(df["adi_weekly"].to_numpy()) & (df["full_weeks"] > 0)
    df["policy"] = df["abc_xyz"].map(POLICY)
    df["item_store_id"] = df["item_id"] + "_" + df["store_id"]
    return df


def summarise(df: pd.DataFrame, n_excluded: int) -> dict:
    n = len(df)
    total_rev = df["revenue"].sum()
    a = df[df["abc"] == "A"]
    matrix = (
        df.groupby(["abc", "xyz"])
        .agg(skus=("item_id", "size"), revenue=("revenue", "sum"),
             intermittent_share=("intermittent", "mean"))
        .reindex(pd.MultiIndex.from_product([list("ABC"), list("XYZ")], names=["abc", "xyz"]))
        .fillna({"skus": 0, "revenue": 0})
        .reset_index()
    )
    matrix["sku_share"] = matrix["skus"] / n
    matrix["revenue_share"] = matrix["revenue"] / total_rev
    matrix["policy"] = (matrix["abc"] + matrix["xyz"]).map(POLICY)
    matrix.to_csv(config.RESULTS_DIR / "phase3_abc_xyz_matrix.csv", index=False)

    return {
        "window_d_num": [df.attrs.get("start_d"), df.attrs.get("end_d")],
        "active_skus": n,
        "skus_not_on_sale_in_window": n_excluded,
        "total_revenue_window": float(total_rev),
        "share_skus_class_A": len(a) / n,
        "revenue_share_class_A": float(a["revenue"].sum() / total_rev),
        "share_skus_class_B": float((df["abc"] == "B").mean()),
        "share_skus_class_C": float((df["abc"] == "C").mean()),
        "xyz_share": df["xyz"].value_counts(normalize=True).sort_index().to_dict(),
        "cv_weekly_quantiles": df["cv_weekly"].replace(np.inf, np.nan)
            .quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(3).to_dict(),
        "skus_too_new_for_cv": int(df["cv_weekly"].isna().sum()),
        "share_intermittent": float(df["intermittent"].mean()),
        "share_intermittent_in_A": float(a["intermittent"].mean()),
        "revenue_share_intermittent": float(df.loc[df["intermittent"], "revenue"].sum() / total_rev),
        "sbc_class_share": df["sbc_class"].value_counts(normalize=True).to_dict(),
        "median_adi": float(df["adi"].replace(np.inf, np.nan).median()),
        "share_intermittent_weekly": float(df["intermittent_weekly"].mean()),
        "share_intermittent_weekly_in_A": float(a["intermittent_weekly"].mean()),
        "revenue_share_intermittent_weekly": float(
            df.loc[df["intermittent_weekly"], "revenue"].sum() / total_rev),
        "share_skus_selling_less_than_half_the_days": float((df["adi"] > 2).mean()),
    }


def charts(df: pd.DataFrame) -> None:
    # 1) Pareto curve
    rev = np.sort(df["revenue"].to_numpy())[::-1]
    cum = rev.cumsum() / rev.sum() * 100
    x = np.arange(1, len(rev) + 1) / len(rev) * 100
    share_a = (df["abc"] == "A").mean() * 100
    fig, ax = plotting.plt.subplots(figsize=(8, 5))
    ax.plot(x, cum, color=plotting.SERIES_COLORS[0])
    ax.axhline(80, color=plotting.NEUTRAL, linestyle="--", linewidth=1)
    ax.axvline(share_a, color=plotting.NEUTRAL, linestyle="--", linewidth=1)
    ax.annotate(f"{share_a:.0f}% of SKUs = 80% of revenue", (share_a, 80), xytext=(10, -25),
                textcoords="offset points", color=plotting.TEXT)
    ax.set_title("Revenue concentration (Pareto curve), last 52 weeks")
    ax.set_xlabel("Share of item-store SKUs, highest revenue first (%)")
    ax.set_ylabel("Cumulative share of revenue (%)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 101)
    plotting.save(fig, "p3_pareto")

    # 2) CV distribution with the X/Y/Z thresholds
    cv = df["cv_weekly"].replace(np.inf, np.nan).dropna().clip(upper=3)
    fig, ax = plotting.plt.subplots(figsize=(9, 4.5))
    ax.hist(cv, bins=60, color=plotting.SERIES_COLORS[0], edgecolor="white", linewidth=0.5)
    for thr, label in ((config.XYZ_X_MAX_CV, "X | Y"), (config.XYZ_Y_MAX_CV, "Y | Z")):
        ax.axvline(thr, color=plotting.TEXT, linestyle="--", linewidth=1)
        ax.annotate(label, (thr, ax.get_ylim()[1] * 0.95), xytext=(4, 0),
                    textcoords="offset points", color=plotting.TEXT)
    ax.set_title("How predictable is weekly demand? CV per SKU (values above 3 shown at 3)")
    ax.set_xlabel("Coefficient of variation of weekly units (std / mean)")
    ax.set_ylabel("Number of SKUs")
    plotting.save(fig, "p3_cv_distribution")

    # 3) 3x3 matrix heatmap: share of revenue, with SKU share in the label
    total_rev, n = df["revenue"].sum(), len(df)
    fig, ax = plotting.plt.subplots(figsize=(7, 5))
    grid = np.zeros((3, 3))
    for i, a in enumerate("ABC"):
        for j, x_ in enumerate("XYZ"):
            cell = df[(df["abc"] == a) & (df["xyz"] == x_)]
            grid[i, j] = cell["revenue"].sum() / total_rev * 100
            txt_color = "white" if grid[i, j] > 20 else plotting.TEXT
            ax.text(j, i, f"{grid[i, j]:.1f}% revenue\n{len(cell) / n * 100:.1f}% of SKUs",
                    ha="center", va="center", color=txt_color, fontsize=10)
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=max(grid.max(), 1))
    ax.set_xticks(range(3), ["X (steady)", "Y (variable)", "Z (erratic)"])
    ax.set_yticks(range(3), ["A (top 80% rev.)", "B (next 15%)", "C (last 5%)"])
    ax.grid(False)
    ax.set_title("ABC-XYZ matrix: share of revenue and of SKUs")
    plotting.save(fig, "p3_abc_xyz_matrix")


def main() -> None:
    config.ensure_dirs()
    plotting.setup_style()
    stats = compute_stats()
    df = classify(stats)
    df.attrs = stats.attrs
    out_cols = ["item_store_id", "item_id", "dept_id", "cat_id", "store_id", "revenue", "units",
                "avg_price", "launched_days", "selling_days", "mean_weekly_units", "sd_weekly_units",
                "full_weeks", "cv_weekly", "adi", "adi_weekly", "cv2_sale_size", "abc", "xyz", "abc_xyz",
                "intermittent", "intermittent_weekly", "sbc_class", "policy"]
    df[out_cols].to_parquet(config.PROCESSED_DIR / "item_store_classes.parquet", index=False)
    summary = summarise(df, n_excluded=len(stats) - len(df))
    charts(df)
    (config.RESULTS_DIR / "phase3_summary.json").write_text(json.dumps(summary, indent=2, default=str),
                                                           encoding="utf-8")
    print("Phase 3: ABC-XYZ")
    print(f"  Active SKUs (item x store): {summary['active_skus']:,} "
          f"(+{summary['skus_not_on_sale_in_window']} not on sale in window)")
    print(f"  {summary['share_skus_class_A']:.1%} of SKUs (class A) = "
          f"{summary['revenue_share_class_A']:.1%} of revenue")
    print(f"  XYZ split: { {k: f'{v:.1%}' for k, v in summary['xyz_share'].items()} }")
    print(f"  CV quantiles: {summary['cv_weekly_quantiles']}")
    print(f"  Intermittent (ADI > 1.32): {summary['share_intermittent']:.1%} of SKUs, "
          f"{summary['revenue_share_intermittent']:.1%} of revenue; "
          f"{summary['share_intermittent_in_A']:.1%} of A-class SKUs")
    print(pd.read_csv(config.RESULTS_DIR / "phase3_abc_xyz_matrix.csv")[
        ["abc", "xyz", "skus", "sku_share", "revenue_share", "intermittent_share"]].to_string(index=False))


if __name__ == "__main__":
    main()
