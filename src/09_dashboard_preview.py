"""Step 9: a static PREVIEW of the 3-page Power BI dashboard, drawn with matplotlib.

It reads the same CSVs Power BI imports (data/powerbi/) and computes every card exactly as the
DAX measures in POWERBI_GUIDE.md define them. It also checks that those measures reproduce the
pipeline's own numbers, so the guide's DAX is validated too.
Outputs: reports/dashboard/page{1,2,3}_*.png and reports/results/dashboard_measures.json.
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import config, plotting
from utils.metrics import wape
from utils.plotting import CATEGORY_COLORS

OUT = config.REPORTS_DIR / "dashboard"
CATS = ["FOODS", "HOUSEHOLD", "HOBBIES"]
BLUE, ORANGE = plotting.SERIES_COLORS[0], plotting.SERIES_COLORS[1]


def load():
    pb = config.POWERBI_DIR
    item = pd.read_csv(pb / "dim_item.csv")
    store = pd.read_csv(pb / "dim_store.csv")
    weekly = pd.read_csv(pb / "fact_sales_weekly.csv", parse_dates=["week_start"],
                         dtype={"units": "int32", "revenue": "float32"})
    fc = pd.read_csv(pb / "fact_forecast.csv", parse_dates=["date"])
    flags = pd.read_csv(pb / "fact_stockout_flags.csv")
    return item, store, weekly, fc, flags


def measures(item, weekly, fc, flags) -> dict:
    """The DAX measures from POWERBI_GUIDE.md, written in pandas."""
    test = fc[fc["is_test"]]
    counted = flags[flags["counted_as_lost_sales"]]
    sim = item.dropna(subset=["sim_units_demanded"])
    return {
        "Revenue": float(weekly["revenue"].sum()),
        "Units": int(weekly["units"].sum()),
        "Avg Price": float(weekly["revenue"].sum() / weekly["units"].sum()),
        "Active SKUs": int(weekly["item_store_id"].nunique()),
        "Intermittent SKU %": float(item["intermittent_weekly"].mean()),
        "WAPE LightGBM": wape(test["actual_units"], test["forecast_lightgbm"]),
        "WAPE Seasonal Naive": wape(test["actual_units"], test["forecast_seasonal_naive"]),
        "WAPE Naive": wape(test["actual_units"], test["forecast_naive"]),
        "Est. Lost Sales $": float(counted["est_lost_revenue"].sum()),
        "SKUs with Stock-out": int(counted["item_store_id"].nunique()),
        "Sim Fill Rate (with SS)": float(sim["sim_units_served_with_ss"].sum() / sim["sim_units_demanded"].sum()),
        "Sim Fill Rate (no SS)": float(sim["sim_units_served_no_ss"].sum() / sim["sim_units_demanded"].sum()),
        "Sim Days of Cover (with SS)": float(sim["sim_avg_on_hand_with_ss"].sum()
                                             / (sim["sim_units_demanded"].sum() / config.SIM_DAYS)),
        "Sim Days of Cover (no SS)": float(sim["sim_avg_on_hand_no_ss"].sum()
                                           / (sim["sim_units_demanded"].sum() / config.SIM_DAYS)),
    }


def check_against_pipeline(m: dict) -> dict:
    """Do the DAX-style measures reproduce the numbers the pipeline reported?"""
    r = lambda n: json.loads((config.RESULTS_DIR / n).read_text(encoding="utf-8"))  # noqa: E731
    p3, p4, p5, p6 = r("phase3_summary.json"), r("phase4_summary.json"), r("phase5_summary.json"), r("phase6_summary.json")
    pairs = {
        "WAPE LightGBM": p4["overall"]["lightgbm"]["wape"],
        "WAPE Seasonal Naive": p4["overall"]["seasonal_naive"]["wape"],
        "WAPE Naive": p4["overall"]["naive"]["wape"],
        "Est. Lost Sales $": p6["est_lost_revenue_usd"],
        "SKUs with Stock-out": p6["skus_with_flag"],
        "Sim Fill Rate (with SS)": p5["overall"]["fill_rate_ss"],
        "Sim Fill Rate (no SS)": p5["overall"]["fill_rate_no_ss"],
        "Intermittent SKU %": p3["share_intermittent_weekly"],
    }
    return {k: {"dashboard": m[k], "pipeline": v, "match": bool(np.isclose(m[k], v, rtol=1e-4))}
            for k, v in pairs.items()}


# ---------------------------------------------------------------------------------------------
# drawing helpers
# ---------------------------------------------------------------------------------------------
def page(title: str, label: str | None):
    fig = plt.figure(figsize=(16, 9))
    fig.text(0.015, 0.965, title, fontsize=18, fontweight="bold", color=plotting.TEXT, va="top")
    fig.text(0.015, 0.925, "Retail Demand & Inventory Intelligence  |  M5 Walmart data, 10 stores (CA, TX, WI)",
             fontsize=10, color=plotting.TEXT_SECONDARY, va="top")
    if label:
        fig.text(0.985, 0.965, label, fontsize=10.5, fontweight="bold", color="#8a5a00", ha="right", va="top",
                 bbox={"boxstyle": "round,pad=0.4", "facecolor": "#fff4d6", "edgecolor": "#f2a600"})
    return fig


def cards(fig, items: list[tuple[str, str]], top=0.885, height=0.1):
    n = len(items)
    width = (0.97 - 0.01 * (n - 1)) / n
    for i, (name, value) in enumerate(items):
        ax = fig.add_axes((0.015 + i * (width + 0.01), top - height, width, height))
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True), s.set_color("#dddddd")
        ax.set_facecolor("#fafafa")
        ax.text(0.5, 0.60, value, ha="center", va="center", fontsize=20, fontweight="bold", color=plotting.TEXT)
        ax.text(0.5, 0.22, name, ha="center", va="center", fontsize=9.5, color=plotting.TEXT_SECONDARY)


def hbar(ax, s: pd.Series, title: str, xlabel: str, fmt="{:,.0f}", color=BLUE):
    s = s.sort_values()
    bars = ax.barh(s.index.astype(str), s.values, color=color, height=0.65)
    ax.bar_label(bars, labels=[fmt.format(v) for v in s.values], fontsize=8, color=plotting.TEXT_SECONDARY, padding=3)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, s.max() * 1.18)


# ---------------------------------------------------------------------------------------------
# pages
# ---------------------------------------------------------------------------------------------
def page1(item, store, weekly, m):
    fig = page("Demand overview (last 52 weeks)", None)
    cards(fig, [("Revenue", f"${m['Revenue'] / 1e6:,.1f}M"), ("Units", f"{m['Units'] / 1e6:,.1f}M"),
                ("Avg price", f"${m['Avg Price']:,.2f}"), ("Active SKUs", f"{m['Active SKUs']:,}")])
    w = weekly.merge(item[["item_store_id", "cat_id", "dept_id", "store_id"]], on="item_store_id")
    w = w.merge(store, on="store_id")
    gs = fig.add_gridspec(2, 3, left=0.05, right=0.985, top=0.73, bottom=0.07, hspace=0.45, wspace=0.32)

    ax = fig.add_subplot(gs[0, :])
    full = w.groupby("week_start")["days_on_sale"].max()
    keep = full[full == 7].index  # drop a partial last week so the line doesn't dip
    for cat in CATS:
        s = w[(w["cat_id"] == cat) & w["week_start"].isin(keep)].groupby("week_start")["revenue"].sum() / 1e6
        ax.plot(s.index, s.values, color=CATEGORY_COLORS[cat], label=cat.title())
        ax.annotate(cat.title(), (s.index[-1], s.values[-1]), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=9, color=plotting.TEXT)
    ax.set_title("Weekly revenue by category", fontsize=11)
    ax.set_ylabel("Revenue (US$ M)")
    ax.legend(loc="upper left", ncol=3)

    hbar(fig.add_subplot(gs[1, 0]), w.groupby("store_id")["revenue"].sum() / 1e6, "Revenue by store",
         "US$ M", "{:,.1f}")
    hbar(fig.add_subplot(gs[1, 1]), w.groupby("dept_id")["revenue"].sum() / 1e6, "Revenue by department",
         "US$ M", "{:,.1f}")
    ax = fig.add_subplot(gs[1, 2])
    st = w.groupby("state_name")["revenue"].sum().sort_values(ascending=False) / 1e6
    bars = ax.bar(st.index, st.values, color=BLUE, width=0.6)
    ax.bar_label(bars, fmt="%.1f", fontsize=8, color=plotting.TEXT_SECONDARY, padding=2)
    ax.set_title("Revenue by state", fontsize=11)
    ax.set_ylabel("US$ M")
    ax.grid(axis="x", visible=False)
    fig.savefig(OUT / "page1_demand_overview.png")
    plt.close(fig)


def page2(item, m):
    fig = page("ABC-XYZ and inventory policy", "SIMULATED inventory KPIs  |  lead time 7 days (assumed)")
    cards(fig, [("Sim fill rate, with safety stock", f"{m['Sim Fill Rate (with SS)']:.1%}"),
                ("Sim fill rate, no safety stock", f"{m['Sim Fill Rate (no SS)']:.1%}"),
                ("Sim days of cover, with SS", f"{m['Sim Days of Cover (with SS)']:.1f}"),
                ("Intermittent SKUs (weekly)", f"{m['Intermittent SKU %']:.1%}")])
    gs = fig.add_gridspec(2, 2, left=0.05, right=0.985, top=0.73, bottom=0.05, hspace=0.42, wspace=0.22,
                          height_ratios=[1.15, 1])

    # matrix
    ax = fig.add_subplot(gs[0, 0])
    total, n = item["revenue_52w"].sum(), len(item)
    grid = np.zeros((3, 3))
    for i, a in enumerate("ABC"):
        for j, x in enumerate("XYZ"):
            cell = item[(item["abc"] == a) & (item["xyz"] == x)]
            grid[i, j] = cell["revenue_52w"].sum() / total * 100
            ax.text(j, i, f"{grid[i, j]:.1f}% rev.\n{len(cell) / n * 100:.1f}% SKUs", ha="center", va="center",
                    fontsize=9.5, color="white" if grid[i, j] > 20 else plotting.TEXT)
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=grid.max(), aspect="auto")
    ax.set_xticks(range(3), ["X steady", "Y variable", "Z erratic"])
    ax.set_yticks(range(3), ["A", "B", "C"])
    ax.grid(False)
    ax.set_title("ABC-XYZ matrix: revenue share and SKU share", fontsize=11)

    # stock-out days by XYZ
    ax = fig.add_subplot(gs[0, 1])
    sim = item.dropna(subset=["sim_units_demanded"])
    g = sim.groupby("xyz")[["sim_stockout_days_no_ss", "sim_stockout_days_with_ss"]].mean()
    x = np.arange(len(g))
    for k, (col, lab, colr) in enumerate((("sim_stockout_days_no_ss", "No safety stock", ORANGE),
                                          ("sim_stockout_days_with_ss", "With safety stock", BLUE))):
        bars = ax.bar(x + (k - 0.5) * 0.38, g[col], 0.34, color=colr, label=lab)
        ax.bar_label(bars, fmt="%.1f", fontsize=8, color=plotting.TEXT_SECONDARY, padding=2)
    ax.set_xticks(x, [f"{c} ({len(sim[sim.xyz == c]):,} SKUs)" for c in g.index])
    ax.set_ylabel("Stock-out days per SKU (182 days)")
    ax.set_title("Simulated stock-out days, A and B SKUs", fontsize=11)
    ax.legend()
    ax.grid(axis="x", visible=False)

    # SKU lookup table
    ax = fig.add_subplot(gs[1, :])
    ax.axis("off")
    top = item.sort_values("revenue_52w", ascending=False).head(8)
    rows = [[r.item_store_id, r.abc_xyz, f"${r.revenue_52w:,.0f}", f"{r.avg_daily_units_last182d:,.1f}",
             f"{r.safety_stock_units:,.1f}", f"{r.reorder_point_units:,.1f}", f"{r.order_qty_units:,.0f}"]
            for r in top.itertuples()]
    tbl = ax.table(cellText=rows, colLabels=["SKU (item_store)", "Class", "Revenue 52w", "Avg units/day",
                                             "Safety stock", "Reorder point", "Order qty"],
                   loc="upper center", cellLoc="center", colLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1, 1.45)
    for (r, _c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#e3e3e3")
        if r == 0:
            cell.set_facecolor("#eef4fc")
            cell.set_text_props(fontweight="bold", color=plotting.TEXT)
    ax.set_title("Reorder-point lookup: top SKUs by revenue (units; z = 1.65, lead time 7 days)", fontsize=11,
                 loc="left")
    fig.savefig(OUT / "page2_abc_xyz_inventory_policy.png")
    plt.close(fig)


def page3(item, store, fc, flags, m):
    fig = page("Forecast accuracy and stock-out risk", "Lost sales are INFERRED from sales patterns, not observed")
    cards(fig, [("WAPE LightGBM", f"{m['WAPE LightGBM']:.1%}"),
                ("WAPE seasonal naive", f"{m['WAPE Seasonal Naive']:.1%}"),
                ("WAPE naive", f"{m['WAPE Naive']:.1%}"),
                ("Est. lost sales (12 months)", f"${m['Est. Lost Sales $'] / 1e3:,.0f}K"),
                ("SKUs with a likely stock-out", f"{m['SKUs with Stock-out']:,}")])
    gs = fig.add_gridspec(2, 2, left=0.05, right=0.985, top=0.73, bottom=0.07, hspace=0.45, wspace=0.25)

    ax = fig.add_subplot(gs[0, 0])
    daily = fc.groupby("date")[["actual_units", "forecast_lightgbm", "forecast_seasonal_naive"]].sum(min_count=1)
    daily = daily[daily.index >= daily.index.max() - pd.Timedelta(days=55)]
    ax.plot(daily.index, daily["actual_units"] / 1e3, color=plotting.TEXT, linewidth=1.5, label="Actual")
    ax.plot(daily.index, daily["forecast_lightgbm"] / 1e3, color=BLUE, label="LightGBM")
    ax.plot(daily.index, daily["forecast_seasonal_naive"] / 1e3, color=ORANGE, linestyle="--", label="Seasonal naive")
    ax.axvline(fc.loc[fc["is_test"], "date"].min(), color=plotting.NEUTRAL, linewidth=1)
    ax.set_title("Units per day, all stores: actual vs 28-day forecast", fontsize=11)
    ax.set_ylabel("Units (thousands)")
    ax.legend(loc="upper left", ncol=3, fontsize=8.5)
    ax.tick_params(axis="x", labelsize=8)

    ax = fig.add_subplot(gs[0, 1])
    test = fc[fc["is_test"]]
    wc = pd.DataFrame({c: {"LightGBM": wape(g["actual_units"], g["forecast_lightgbm"]),
                           "Seasonal naive": wape(g["actual_units"], g["forecast_seasonal_naive"])}
                       for c, g in test.groupby("cat_id")}).T.loc[CATS] * 100
    y = np.arange(len(wc))
    for k, (col, colr) in enumerate((("Seasonal naive", ORANGE), ("LightGBM", BLUE))):
        bars = ax.barh(y + (k - 0.5) * 0.38, wc[col], 0.34, color=colr, label=col)
        ax.bar_label(bars, fmt="%.1f%%", fontsize=8, color=plotting.TEXT_SECONDARY, padding=3)
    ax.set_yticks(y, [c.title() for c in wc.index])
    ax.invert_yaxis()
    ax.set_xlabel("WAPE (%), lower is better")
    ax.set_title("Forecast error by category (store level)", fontsize=11)
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, wc.values.max() * 1.25)

    counted = flags[flags["counted_as_lost_sales"]].merge(item[["item_store_id", "dept_id"]], on="item_store_id")
    hbar(fig.add_subplot(gs[1, 0]), counted.groupby("store_id")["est_lost_revenue"].sum() / 1e3,
         "Estimated lost sales by store", "US$ thousands")
    hbar(fig.add_subplot(gs[1, 1]), counted.groupby("dept_id")["est_lost_revenue"].sum() / 1e3,
         "Estimated lost sales by department", "US$ thousands")
    fig.savefig(OUT / "page3_forecast_stockout_risk.png")
    plt.close(fig)


def main() -> None:
    plotting.setup_style()
    plt.rcParams["savefig.bbox"] = "standard"  # keep the exact 16:9 page size
    OUT.mkdir(parents=True, exist_ok=True)
    item, store, weekly, fc, flags = load()
    m = measures(item, weekly, fc, flags)
    checks = check_against_pipeline(m)
    (config.RESULTS_DIR / "dashboard_measures.json").write_text(
        json.dumps({"measures": m, "checks_vs_pipeline": checks}, indent=2), encoding="utf-8")
    page1(item, store, weekly, m)
    page2(item, m)
    page3(item, store, fc, flags, m)
    bad = [k for k, v in checks.items() if not v["match"]]
    print(f"Dashboard preview: 3 pages in {OUT}")
    print(f"  DAX-style measures match the pipeline: {len(checks) - len(bad)}/{len(checks)}"
          + (f"  MISMATCH: {bad}" if bad else ""))
    if bad:
        raise SystemExit("Dashboard measures disagree with the pipeline results")


if __name__ == "__main__":
    main()
