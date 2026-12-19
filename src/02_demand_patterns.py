"""Phase 2: demand patterns - trend, seasonality, events/SNAP and price sensitivity.

Outputs: charts in reports/figures/, numbers in reports/results/phase2_*.{json,csv}.
"""

import json

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from utils import config, db, plotting
from utils.plotting import CATEGORY_COLORS

CATS = ["FOODS", "HOUSEHOLD", "HOBBIES"]


def load_daily() -> pd.DataFrame:
    df = pd.read_parquet(config.PROCESSED_DIR / "daily_store_cat.parquet")
    df["date"] = pd.to_datetime(df["date"])
    return df


# ---------------------------------------------------------------------------------------------
# 1) Trend
# ---------------------------------------------------------------------------------------------
def trend(daily: pd.DataFrame) -> dict:
    monthly = (
        daily.groupby([pd.Grouper(key="date", freq="MS"), "cat_id"])[["units", "revenue"]]
        .sum()
        .reset_index()
    )
    # Drop incomplete first/last months (data runs 2011-01-29 to 2016-05-22) so lines don't dip.
    days_per_month = daily.groupby(pd.Grouper(key="date", freq="MS"))["date"].nunique()
    full_months = days_per_month[days_per_month == days_per_month.index.days_in_month].index
    monthly = monthly[monthly["date"].isin(full_months)]

    fig, ax = plotting.plt.subplots()
    for cat in CATS:
        part = monthly[monthly["cat_id"] == cat]
        ax.plot(part["date"], part["revenue"] / 1e6, color=CATEGORY_COLORS[cat], label=cat.title())
        ax.annotate(cat.title(), (part["date"].iloc[-1], part["revenue"].iloc[-1] / 1e6),
                    xytext=(5, 0), textcoords="offset points", va="center", color=plotting.TEXT)
    ax.set_title("Monthly revenue by category (10 stores)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue (US$ millions)")
    ax.legend(loc="upper left")
    plotting.save(fig, "p2_monthly_revenue_by_category")

    yearly = daily.assign(year=daily["date"].dt.year).groupby(["year", "cat_id"])[
        ["units", "revenue"]].sum()
    full_years = [y for y in yearly.index.get_level_values(0).unique()
                  if daily[daily["date"].dt.year == y]["date"].nunique() >= 365]
    first, last = min(full_years), max(full_years)
    out = {"full_years": [int(first), int(last)], "category_revenue_share": {}, "revenue_cagr": {}}
    total_rev = daily["revenue"].sum()
    for cat in CATS:
        out["category_revenue_share"][cat] = float(daily.loc[daily.cat_id == cat, "revenue"].sum() / total_rev)
        r0, r1 = yearly.loc[(first, cat), "revenue"], yearly.loc[(last, cat), "revenue"]
        out["revenue_cagr"][cat] = float((r1 / r0) ** (1 / (last - first)) - 1)
    tot = yearly.groupby(level=0)["revenue"].sum()
    out["revenue_cagr"]["TOTAL"] = float((tot[last] / tot[first]) ** (1 / (last - first)) - 1)
    out["revenue_by_year"] = {int(y): float(v) for y, v in tot.items()}
    return out


# ---------------------------------------------------------------------------------------------
# 2) Day-of-week and monthly seasonality (index: 100 = the category's average day)
# ---------------------------------------------------------------------------------------------
def seasonality(daily: pd.DataFrame) -> dict:
    # Christmas closures would distort averages; drop store-category-days with (almost) no sales.
    cat_day = daily.groupby(["date", "cat_id"])["units"].sum().reset_index()
    cat_day = cat_day[cat_day["units"] > 0.1 * cat_day.groupby("cat_id")["units"].transform("median")]
    cat_day["weekday"] = cat_day["date"].dt.day_name()
    cat_day["month"] = cat_day["date"].dt.month
    # Detrend with a centred 365-day rolling mean so growth over the years doesn't leak into
    # the monthly pattern.
    cat_day = cat_day.sort_values("date")
    cat_day["level"] = cat_day.groupby("cat_id")["units"].transform(
        lambda s: s.rolling(365, center=True, min_periods=180).mean())
    cat_day["ratio"] = cat_day["units"] / cat_day["level"]

    days = ["Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    dow = cat_day.groupby(["cat_id", "weekday"])["ratio"].mean().unstack(0).reindex(days) * 100
    month = cat_day.groupby(["cat_id", "month"])["ratio"].mean().unstack(0) * 100

    fig, axes = plotting.plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for cat in CATS:
        axes[0].plot(range(7), dow[cat], marker="o", color=CATEGORY_COLORS[cat], label=cat.title())
        axes[1].plot(month.index, month[cat], marker="o", color=CATEGORY_COLORS[cat], label=cat.title())
    for ax in axes:
        ax.axhline(100, color=plotting.NEUTRAL, linewidth=1, linestyle="--")
    axes[0].set_xticks(range(7), [d[:3] for d in days])
    axes[0].set_title("Day-of-week pattern")
    axes[0].set_xlabel("Weekday (Walmart weeks start on Saturday)")
    axes[0].set_ylabel("Units sold, index (100 = average day)")
    axes[1].set_xticks(range(1, 13), ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    axes[1].set_title("Month-of-year pattern (trend removed)")
    axes[1].set_xlabel("Month")
    axes[0].legend()
    plotting.save(fig, "p2_seasonality")

    return {
        "dow_index": {c: {d: round(float(v), 1) for d, v in dow[c].items()} for c in CATS},
        "month_index": {c: {int(m): round(float(v), 1) for m, v in month[c].items()} for c in CATS},
        "weekend_vs_midweek_uplift": {
            c: float((dow.loc[["Saturday", "Sunday"], c].mean()
                      / dow.loc[["Tuesday", "Wednesday", "Thursday"], c].mean()) - 1)
            for c in CATS
        },
    }


# ---------------------------------------------------------------------------------------------
# 3) Events and SNAP days on FOODS (regression with controls)
# ---------------------------------------------------------------------------------------------
def events_snap(daily: pd.DataFrame) -> dict:
    """log(daily Foods units in a state) ~ state x month fixed effects + state x weekday
    + SNAP (one effect per state) + one dummy per named event.

    exp(coefficient) - 1 = the % difference vs a normal day of the same weekday and month.
    """
    foods = daily[daily["cat_id"] == "FOODS"]
    st = (
        foods.groupby(["state_id", "date"])
        .agg(units=("units", "sum"), snap=("snap", "first"), event=("event_name_1", "first"))
        .reset_index()
    )
    st["event"] = st["event"].fillna("none")
    st["ym"] = st["date"].dt.strftime("%Y-%m")
    st["wday"] = st["date"].dt.day_of_week
    st["snap"] = st["snap"].astype(int)
    st["log_units"] = np.log1p(st["units"])  # log1p: a closed store (0 units) doesn't break log

    model = smf.ols(
        "log_units ~ C(state_id):C(ym) + C(state_id):C(wday) + C(state_id):snap"
        " + C(event, Treatment('none'))",
        data=st,
    ).fit(cov_type="HC1")
    ci = model.conf_int()

    def effect(name: str) -> dict:
        b, lo, hi = model.params[name], ci.loc[name, 0], ci.loc[name, 1]
        return {"effect_pct": float(np.expm1(b)), "ci_low": float(np.expm1(lo)),
                "ci_high": float(np.expm1(hi)), "p_value": float(model.pvalues[name])}

    snap = {s: effect(f"C(state_id)[{s}]:snap") for s in sorted(st["state_id"].unique())
            if f"C(state_id)[{s}]:snap" in model.params}

    ev_rows = []
    for name in model.params.index:
        if name.startswith("C(event"):
            ev = name.split("[T.")[1].rstrip("]")
            ev_rows.append({"event": ev, **effect(name),
                            "n_days": int((st["event"] == ev).sum() // st["state_id"].nunique())})
    events = pd.DataFrame(ev_rows).sort_values("effect_pct")
    events.to_csv(config.RESULTS_DIR / "phase2_event_effects_foods.csv", index=False)

    fig, ax = plotting.plt.subplots(figsize=(9, max(4, 0.28 * len(events))))
    y = np.arange(len(events))
    ax.errorbar(events["effect_pct"] * 100, y,
                xerr=[(events["effect_pct"] - events["ci_low"]) * 100,
                      (events["ci_high"] - events["effect_pct"]) * 100],
                fmt="o", color=plotting.SERIES_COLORS[0], ecolor="#9dc8f7", markersize=6, capsize=0)
    ax.axvline(0, color=plotting.NEUTRAL, linewidth=1)
    if "Christmas" in set(events["event"]):
        yi = int(np.flatnonzero(events["event"].to_numpy() == "Christmas")[0])
        ax.annotate("stores closed", (events["effect_pct"].iloc[yi] * 100, yi), xytext=(10, 0),
                    textcoords="offset points", va="center", color=plotting.TEXT_SECONDARY, fontsize=9)
    ax.set_yticks(y, events["event"])
    ax.set_title("Foods sales on event days vs a normal day (95% CI)")
    ax.set_xlabel("Difference in daily Foods units (%) - same state, month and weekday")
    plotting.save(fig, "p2_event_effects_foods")

    return {"snap_effect_foods": snap, "n_events": len(events),
            "events_biggest_drop": events.head(3).to_dict(orient="records"),
            "events_biggest_lift": events.tail(3).iloc[::-1].to_dict(orient="records"),
            "model_r2": float(model.rsquared)}


# ---------------------------------------------------------------------------------------------
# 4) Price elasticity per department (log-log, within item-store)
# ---------------------------------------------------------------------------------------------
ELASTICITY_SQL = """
WITH w AS (   -- full weeks on sale with at least one unit sold (log needs units > 0)
    SELECT dept_id, item_id, store_id, wm_yr_wk, ln(units) AS y, ln(sell_price) AS x
    FROM read_parquet('{processed}/weekly_item_store.parquet')
    WHERE days_on_sale = 7 AND units > 0 AND sell_price > 0
),
d1 AS (       -- compare each week to the SAME item-store's usual level (item fixed effect)
    SELECT *, y - AVG(y) OVER (PARTITION BY item_id, store_id) AS y1,
              x - AVG(x) OVER (PARTITION BY item_id, store_id) AS x1
    FROM w
),
d2 AS (       -- remove what the whole department did in that store that week (season, traffic)
    SELECT dept_id, item_id,
           y1 - AVG(y1) OVER (PARTITION BY dept_id, store_id, wm_yr_wk) AS y2,
           x1 - AVG(x1) OVER (PARTITION BY dept_id, store_id, wm_yr_wk) AS x2
    FROM d1
)
SELECT dept_id, DENSE_RANK() OVER (ORDER BY item_id) AS item_code,
       CAST(y2 AS FLOAT) AS y2, CAST(x2 AS FLOAT) AS x2
FROM d2
WHERE abs(x2) > 1e-9
"""


def elasticity() -> dict:
    con = db.connect()
    con.execute("CREATE TEMP TABLE el AS " + ELASTICITY_SQL.format(**db.default_params()))
    depts = [r[0] for r in con.execute("SELECT DISTINCT dept_id FROM el ORDER BY 1").fetchall()]
    rows = []
    for dept in depts:
        part = con.execute("SELECT item_code, y2, x2 FROM el WHERE dept_id = ?", [dept]).df()
        # OLS through the origin; standard errors clustered by item (weeks of one item aren't independent).
        fit = smf.ols("y2 ~ x2 - 1", data=part).fit(
            cov_type="cluster", cov_kwds={"groups": part["item_code"]})
        lo, hi = fit.conf_int().loc["x2"]
        e = float(fit.params["x2"])
        rows.append({"dept_id": dept, "elasticity": e, "ci_low": float(lo), "ci_high": float(hi),
                     "n_obs": len(part), "n_items": int(part["item_code"].nunique()),
                     # % change in units for a +10% price change: 1.10^e - 1
                     "units_change_for_10pct_price_rise": float(1.10 ** e - 1)})
    res = pd.DataFrame(rows).sort_values("elasticity")
    res.to_csv(config.RESULTS_DIR / "phase2_price_elasticity.csv", index=False)

    fig, ax = plotting.plt.subplots(figsize=(9, 4.5))
    y = np.arange(len(res))
    ax.errorbar(res["elasticity"], y, xerr=[res["elasticity"] - res["ci_low"], res["ci_high"] - res["elasticity"]],
                fmt="o", color=plotting.SERIES_COLORS[0], ecolor="#9dc8f7", markersize=7, capsize=0)
    for yi, (_, r) in zip(y, res.iterrows(), strict=True):
        ax.annotate(f"{r['units_change_for_10pct_price_rise']:+.0%} units per +10% price",
                    (r["ci_high"], yi), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=9, color=plotting.TEXT_SECONDARY)
    ax.axvline(0, color=plotting.NEUTRAL, linewidth=1)
    ax.set_yticks(y, res["dept_id"])
    ax.set_title("Price elasticity of weekly units by department (95% CI)")
    ax.set_xlabel("Elasticity (% change in units for a 1% price change)")
    ax.set_xlim(right=max(0.5, res["ci_high"].max() + 1.2))
    plotting.save(fig, "p2_price_elasticity")
    return {"elasticity_by_dept": res.to_dict(orient="records")}


def main() -> None:
    config.ensure_dirs()
    plotting.setup_style()
    daily = load_daily()
    results = {"trend": trend(daily), "seasonality": seasonality(daily),
               "events_snap": events_snap(daily)}
    results.update(elasticity())
    (config.RESULTS_DIR / "phase2_patterns.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8")

    t, s, e = results["trend"], results["seasonality"], results["events_snap"]
    print("Phase 2: demand patterns")
    print("  Revenue share:", {k: f"{v:.1%}" for k, v in t["category_revenue_share"].items()})
    print(f"  Revenue CAGR {t['full_years'][0]}-{t['full_years'][1]}:",
          {k: f"{v:+.1%}" for k, v in t["revenue_cagr"].items()})
    print("  Weekend vs midweek uplift:", {k: f"{v:+.1%}" for k, v in s["weekend_vs_midweek_uplift"].items()})
    print("  SNAP effect on Foods:", {k: f"{v['effect_pct']:+.1%}" for k, v in e["snap_effect_foods"].items()})
    print("  Biggest event drops:", [(r["event"], f"{r['effect_pct']:+.0%}") for r in e["events_biggest_drop"]])
    print("  Biggest event lifts:", [(r["event"], f"{r['effect_pct']:+.0%}") for r in e["events_biggest_lift"]])
    for r in results["elasticity_by_dept"]:
        print(f"  {r['dept_id']}: elasticity {r['elasticity']:.2f} "
              f"[{r['ci_low']:.2f}, {r['ci_high']:.2f}] -> +10% price = "
              f"{r['units_change_for_10pct_price_rise']:+.1%} units")


if __name__ == "__main__":
    main()
