"""Phase 5: safety stock, reorder points and a SIMULATED reorder-point policy for A and B SKUs.

ASSUMPTIONS (not in the data): lead time 7 days, 95% service level (z = 1.65), order quantity
= 14 days of average demand, lost sales when out of stock (no backorders).

Back-test design (no look-ahead):
  - Parameter window: the 182 days BEFORE the simulation -> mean and std of daily demand.
  - Simulation window: the last 182 days of real (observed) demand.
Recommended go-forward values (for Power BI) use the most recent 182 days instead.
Every KPI from the simulation is SIMULATED - M5 has no stock levels.
"""

import json

import numpy as np
import pandas as pd

from utils import config, db, plotting
from utils.inventory import reorder_point, safety_stock, simulate_reorder_policy

L = config.LEAD_TIME_DAYS
Z = config.SERVICE_LEVEL_Z


def load_demand(skus: pd.DataFrame, first_d: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily units and launched-flag matrices (rows = SKU, columns = day) from first_d onward."""
    con = db.connect()
    con.register("skus", skus[["item_id", "store_id"]])
    long = con.execute(
        """SELECT s.item_id || '_' || s.store_id AS item_store_id, s.d_num, s.units, s.is_launched
           FROM read_parquet('{sales_long}') AS s
           JOIN skus USING (item_id, store_id)
           WHERE s.d_num >= {first_d}""".format(first_d=first_d, **db.default_params())
    ).df()
    units = long.pivot(index="item_store_id", columns="d_num", values="units").astype("float32")
    launched = long.pivot(index="item_store_id", columns="d_num", values="is_launched").astype(bool)
    return units.reindex(skus["item_store_id"]), launched.reindex(skus["item_store_id"])


def demand_stats(units: pd.DataFrame, launched: pd.DataFrame, cols) -> pd.DataFrame:
    """Mean and std of daily demand over the given days, launched days only."""
    u = units[cols].where(launched[cols])
    return pd.DataFrame({"mean_daily": u.mean(axis=1), "sd_daily": u.std(axis=1, ddof=1),
                         "days_used": u.notna().sum(axis=1)})


def policy_params(stats: pd.DataFrame) -> pd.DataFrame:
    p = stats.copy()
    p["safety_stock"] = safety_stock(Z, p["sd_daily"].fillna(0), L)
    p["reorder_point"] = reorder_point(p["mean_daily"], L, p["safety_stock"])
    p["rop_no_ss"] = reorder_point(p["mean_daily"], L, 0)
    p["order_qty"] = np.maximum(np.ceil(p["mean_daily"] * config.ORDER_COVER_DAYS), 1)
    return p


def summarise(df: pd.DataFrame, group: str | None) -> pd.DataFrame:
    groups = [("ALL", df)] if group is None else list(df.groupby(group))
    rows = []
    for key, g in groups:
        row = {"group": key, "skus": len(g)}
        for pol in ("ss", "no_ss"):
            row[f"fill_rate_{pol}"] = g[f"served_{pol}"].sum() / g["sim_demand"].sum()
            row[f"avg_stockout_days_{pol}"] = g[f"stockout_days_{pol}"].mean()
            row[f"share_skus_with_stockout_{pol}"] = (g[f"stockout_days_{pol}"] > 0).mean()
            row[f"median_days_cover_{pol}"] = g[f"days_cover_{pol}"].median()
            row[f"avg_inventory_value_{pol}"] = (g[f"avg_on_hand_{pol}"] * g["avg_price"]).sum()
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    config.ensure_dirs()
    plotting.setup_style()
    classes = pd.read_parquet(config.PROCESSED_DIR / "item_store_classes.parquet")
    skus = classes[classes["abc"].isin(["A", "B"])].reset_index(drop=True)

    max_d = int(db.connect().execute(
        "SELECT MAX(d_num) FROM read_parquet('{sales_long}')".format(**db.default_params())).fetchone()[0])
    sim_start = max_d - config.SIM_DAYS + 1
    param_start = sim_start - config.PARAM_DAYS
    units, launched = load_demand(skus, param_start)
    param_cols = list(range(param_start, sim_start))
    sim_cols = list(range(sim_start, max_d + 1))

    # ---------- back-test simulation ----------
    p = policy_params(demand_stats(units, launched, param_cols))
    p = p.join(skus.set_index("item_store_id")[["abc", "xyz", "abc_xyz", "intermittent", "avg_price",
                                                  "cat_id", "dept_id", "store_id"]])
    ok = (p["days_used"] >= 28) & (p["mean_daily"] > 0)   # need enough history to set a policy
    p_ok = p[ok].copy()
    demand = units.loc[p_ok.index, sim_cols].fillna(0).to_numpy()
    p_ok["sim_demand"] = demand.sum(axis=1)
    sim_mean = demand.mean(axis=1)

    for pol, rop_col in (("ss", "reorder_point"), ("no_ss", "rop_no_ss")):
        rop = p_ok[rop_col].to_numpy()
        qty = p_ok["order_qty"].to_numpy()
        res = simulate_reorder_policy(demand, rop, qty, L, initial_stock=rop + qty)
        p_ok[f"fill_rate_{pol}"] = res["fill_rate"]
        p_ok[f"served_{pol}"] = res["units_demanded"] - res["units_lost"]
        p_ok[f"stockout_days_{pol}"] = res["stockout_days"]
        p_ok[f"avg_on_hand_{pol}"] = res["avg_on_hand"]
        with np.errstate(divide="ignore", invalid="ignore"):
            p_ok[f"days_cover_{pol}"] = np.where(sim_mean > 0, res["avg_on_hand"] / sim_mean, np.nan)

    overall = summarise(p_ok, None)
    by_abc = summarise(p_ok, "abc")
    by_xyz = summarise(p_ok, "xyz")
    by_int = summarise(p_ok.assign(demand_type=np.where(p_ok["intermittent"], "intermittent", "regular")),
                       "demand_type")
    pd.concat([overall.assign(level="overall"), by_abc.assign(level="abc"),
               by_xyz.assign(level="xyz"), by_int.assign(level="demand_type")]).to_csv(
        config.RESULTS_DIR / "phase5_simulation_summary.csv", index=False)

    # ---------- recommended go-forward policy (most recent 182 days) ----------
    rec = policy_params(demand_stats(units, launched, sim_cols))
    rec = rec.rename(columns={"mean_daily": "rec_mean_daily", "sd_daily": "rec_sd_daily",
                              "safety_stock": "rec_safety_stock", "reorder_point": "rec_reorder_point",
                              "order_qty": "rec_order_qty"}).drop(columns=["rop_no_ss", "days_used"])
    sim_cols_keep = [c for c in p_ok.columns if c.endswith(("_ss", "_no_ss")) or c == "sim_demand"]
    out = rec.join(p_ok[sim_cols_keep]).reset_index().rename(columns={"index": "item_store_id"})
    out.to_parquet(config.PROCESSED_DIR / "inventory_policy.parquet", index=False)

    # ---------- chart ----------
    fig, axes = plotting.plt.subplots(1, 2, figsize=(12, 4.5))
    grp = pd.concat([overall, by_xyz])
    x = np.arange(len(grp))
    w = 0.38
    xlabels = [f"{'All A+B' if g == 'ALL' else g}\nfill rate {r.fill_rate_no_ss:.1%} -> {r.fill_rate_ss:.1%}"
               for g, r in zip(grp["group"], grp.itertuples(), strict=True)]
    for ax, metric, ylabel, title in (
        (axes[0], "avg_stockout_days", "Stock-out days per SKU (avg, 182 days)", "Days with lost sales"),
        (axes[1], "median_days_cover", "Median days of cover (days)", "Stock held (days of demand)"),
    ):
        for i, (pol, label, color) in enumerate((("no_ss", "No safety stock", plotting.SERIES_COLORS[1]),
                                                 ("ss", "With safety stock (z=1.65)", plotting.SERIES_COLORS[0]))):
            bars = ax.bar(x + (i - 0.5) * w, grp[f"{metric}_{pol}"], w - 0.04, color=color, label=label)
            ax.bar_label(bars, fmt="%.1f", fontsize=8, color=plotting.TEXT_SECONDARY, padding=2)
        ax.set_xticks(x, xlabels, fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncol=2, bbox_to_anchor=(0.01, 0.95))
    fig.suptitle("SIMULATED reorder-point policy, last 6 months (lead time 7 days - assumed)",
                 x=0.01, y=1.02, ha="left", fontweight="bold", fontsize=13)
    fig.subplots_adjust(top=0.80)
    plotting.save(fig, "p5_simulation_fill_rate_cover")

    o = overall.iloc[0]
    summary = {
        "sim_window_d_num": [sim_start, max_d],
        "param_window_d_num": [param_start, sim_start - 1],
        "skus_A_B": len(skus),
        "skus_simulated": int(ok.sum()),
        "skus_skipped_too_little_history": int((~ok).sum()),
        "assumptions": {"lead_time_days": L, "z": Z, "order_cover_days": config.ORDER_COVER_DAYS},
        "overall": o.drop("group").to_dict(),
        "by_abc": by_abc.set_index("group").to_dict(orient="index"),
        "by_xyz": by_xyz.set_index("group").to_dict(orient="index"),
        "by_demand_type": by_int.set_index("group").to_dict(orient="index"),
        "extra_inventory_value_for_safety_stock": float(o["avg_inventory_value_ss"] - o["avg_inventory_value_no_ss"]),
        "median_recommended_safety_stock_units": float(rec["rec_safety_stock"].median()),
    }
    (config.RESULTS_DIR / "phase5_summary.json").write_text(json.dumps(summary, indent=2, default=str),
                                                           encoding="utf-8")
    print("Phase 5: safety stock & SIMULATED reorder-point policy")
    print(f"  SKUs simulated: {summary['skus_simulated']:,} of {len(skus):,} A+B SKUs")
    for pol, name in (("ss", "with SS"), ("no_ss", "no SS  ")):
        print(f"  {name}: fill rate {o[f'fill_rate_{pol}']:.1%}, avg stock-out days/SKU "
              f"{o[f'avg_stockout_days_{pol}']:.1f}, SKUs with any stock-out "
              f"{o[f'share_skus_with_stockout_{pol}']:.1%}, median cover {o[f'median_days_cover_{pol}']:.1f} d, "
              f"avg inventory ${o[f'avg_inventory_value_{pol}']:,.0f}")
    print(by_xyz[["group", "fill_rate_ss", "fill_rate_no_ss", "avg_stockout_days_ss",
                  "avg_stockout_days_no_ss"]].to_string(index=False))


if __name__ == "__main__":
    main()
