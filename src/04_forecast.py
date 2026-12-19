"""Phase 4: forecast daily units per store x category, 28 days ahead.

Approach: DIRECT forecasting with a single LightGBM model for all 30 series.
To avoid DATA LEAKAGE every sales-based feature is lagged by at least 28 days: when we forecast
day T+28 we only use sales up to day T, which is exactly what we would know in real life.
Prices, the event calendar and SNAP dates are published in advance, so they are used as-is.

Baselines: naive (repeat the last day) and seasonal naive (repeat last week, weekday by weekday).
Metric: WAPE (main) and MAPE (safe here: aggregated series have no zero days in the test window).
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from utils import config, plotting
from utils.metrics import mape, wape
from utils.plotting import CATEGORY_COLORS

H = config.FORECAST_HORIZON
SALES_LAGS = [28, 35, 42, 49, 56, 364]
FEATURES = (
    ["store_id", "cat_id", "dow", "dom", "month", "weekofyear", "year", "t",
     "is_event", "event_type", "snap", "avg_price", "price_ratio", "items_on_sale"]
    + [f"lag_{k}" for k in SALES_LAGS]
    + ["rmean7_lag28", "rmean28_lag28", "rmean91_lag28", "rstd28_lag28"]
)
PARAMS = {
    "objective": "tweedie",   # suits non-negative counts; predictions can't go below zero
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_data_in_leaf": 40,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "seed": 42,
    "deterministic": True,    # same result on every run (with force_row_wise)
    "force_row_wise": True,
    "num_threads": 4,
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["store_id", "cat_id", "d_num"]).copy()
    df["date"] = pd.to_datetime(df["date"])
    g = df.groupby(["store_id", "cat_id"], observed=True)["units"]
    for k in SALES_LAGS:
        df[f"lag_{k}"] = g.shift(k)
    lag28 = g.shift(28)
    grp = [df["store_id"], df["cat_id"]]
    df["rmean7_lag28"] = lag28.groupby(grp).transform(lambda s: s.rolling(7).mean())
    df["rmean28_lag28"] = lag28.groupby(grp).transform(lambda s: s.rolling(28).mean())
    df["rmean91_lag28"] = lag28.groupby(grp).transform(lambda s: s.rolling(91).mean())
    df["rstd28_lag28"] = lag28.groupby(grp).transform(lambda s: s.rolling(28).std())
    # Price relative to its level 4-8 weeks earlier (captures price cuts / rises)
    p = df.groupby(["store_id", "cat_id"], observed=True)["avg_price"]
    df["price_ratio"] = df["avg_price"] / p.transform(lambda s: s.shift(28).rolling(28).mean())

    df["dow"] = df["date"].dt.day_of_week
    df["dom"] = df["date"].dt.day
    df["month"] = df["date"].dt.month
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)
    df["year"] = df["date"].dt.year
    df["t"] = df["d_num"]
    df["is_event"] = df["event_name_1"].notna().astype(int)
    df["event_type"] = df["event_type_1"].fillna("none").astype("category")
    df["snap"] = df["snap"].astype(int)
    df["store_id"] = df["store_id"].astype("category")
    df["cat_id"] = df["cat_id"].astype("category")
    return df


def fit(train: pd.DataFrame, num_rounds: int, valid: pd.DataFrame | None = None):
    dtrain = lgb.Dataset(train[FEATURES], train["units"])
    if valid is None:
        return lgb.train(PARAMS, dtrain, num_boost_round=num_rounds)
    dvalid = lgb.Dataset(valid[FEATURES], valid["units"], reference=dtrain)
    return lgb.train(PARAMS, dtrain, num_boost_round=num_rounds, valid_sets=[dvalid],
                     callbacks=[lgb.early_stopping(100, verbose=False)])


def baselines(df: pd.DataFrame, last_train_d: int) -> pd.DataFrame:
    """Naive = last observed day; seasonal naive = same weekday in the last observed week."""
    out = []
    for (store, cat), s in df.groupby(["store_id", "cat_id"], observed=True):
        s = s.set_index("d_num")["units"]
        for h in range(1, H + 1):
            out.append({
                "store_id": store, "cat_id": cat, "d_num": last_train_d + h,
                "naive": s[last_train_d],
                "seasonal_naive": s[last_train_d - 7 + ((h - 1) % 7) + 1],
            })
    return pd.DataFrame(out)


def score(df: pd.DataFrame, methods: list[str], by: str | None) -> pd.DataFrame:
    groups = [("ALL", df)] if by is None else list(df.groupby(by, observed=True))
    rows = []
    for key, part in groups:
        for m in methods:
            rows.append({"group": key, "method": m, "wape": wape(part["units"], part[m]),
                         "mape": mape(part["units"], part[m])})
    return pd.DataFrame(rows)


def main() -> None:
    config.ensure_dirs()
    plotting.setup_style()
    raw = pd.read_parquet(config.PROCESSED_DIR / "daily_store_cat.parquet")
    df = build_features(raw)
    max_d = int(df["d_num"].max())
    test_start = max_d - H + 1          # last 28 days = hold-out test
    valid_start = test_start - H        # 28 days before that = validation (to pick #trees)
    first_train_d = 365 + 91            # need lag_364 and a 91-day rolling mean first

    train_v = df[(df["d_num"] >= first_train_d) & (df["d_num"] < valid_start)]
    valid = df[(df["d_num"] >= valid_start) & (df["d_num"] < test_start)]
    model_v = fit(train_v, 3000, valid)
    best_rounds = max(model_v.best_iteration, 50)

    # Refit on everything before the test window with the chosen number of trees.
    train = df[(df["d_num"] >= first_train_d) & (df["d_num"] < test_start)]
    model = fit(train, best_rounds)
    test = df[df["d_num"] >= test_start].copy()
    test["lightgbm"] = model.predict(test[FEATURES])

    test = test.merge(baselines(df, test_start - 1), on=["store_id", "cat_id", "d_num"])
    methods = ["naive", "seasonal_naive", "lightgbm"]
    overall = score(test, methods, None)
    by_cat = score(test, methods, "cat_id")
    by_store = score(test, methods, "store_id")
    pd.concat([overall.assign(level="overall"), by_cat.assign(level="category"),
               by_store.assign(level="store")]).to_csv(
        config.RESULTS_DIR / "phase4_accuracy.csv", index=False)

    # Save forecasts with some history for the Power BI chart.
    hist = df[(df["d_num"] >= test_start - 90) & (df["d_num"] < test_start)]
    fc = pd.concat([hist[["store_id", "cat_id", "state_id", "d_num", "date", "units"]],
                    test[["store_id", "cat_id", "state_id", "d_num", "date", "units", *methods]]])
    fc["is_test"] = fc["d_num"] >= test_start
    fc.to_parquet(config.PROCESSED_DIR / "forecast_store_cat.parquet", index=False)

    imp = pd.Series(model.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)
    imp = (imp / imp.sum()).round(4)

    # ---- charts ----
    cat_daily = fc.groupby(["cat_id", "date", "is_test"], observed=True)[["units", *methods]].sum(
        min_count=1).reset_index()
    fig, axes = plotting.plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    for ax, cat in zip(axes, ["FOODS", "HOUSEHOLD", "HOBBIES"], strict=True):
        part = cat_daily[cat_daily["cat_id"] == cat]
        tst = part[part["is_test"]]
        ax.plot(part["date"], part["units"], color=plotting.TEXT, linewidth=1.5, label="Actual")
        ax.plot(tst["date"], tst["lightgbm"], color=CATEGORY_COLORS["FOODS"], label="LightGBM")
        ax.plot(tst["date"], tst["seasonal_naive"], color=CATEGORY_COLORS["HOUSEHOLD"],
                linestyle="--", label="Seasonal naive")
        ax.axvline(tst["date"].min(), color=plotting.NEUTRAL, linewidth=1)
        w = by_cat[(by_cat["group"] == cat) & (by_cat["method"] == "lightgbm")]["wape"].iloc[0]
        ws = by_cat[(by_cat["group"] == cat) & (by_cat["method"] == "seasonal_naive")]["wape"].iloc[0]
        ax.set_title(f"{cat.title()} - store-level WAPE: LightGBM {w:.1%} vs seasonal naive {ws:.1%}",
                     fontsize=11)
        ax.set_ylabel("Units per day")
    axes[0].legend(loc="upper left", ncol=3)
    axes[-1].set_xlabel("Date (vertical line = start of hold-out)")
    fig.suptitle("Actual vs forecast on the 28-day hold-out (lines show all 10 stores added up)", x=0.01, ha="left",
                 fontweight="bold", fontsize=13)
    plotting.save(fig, "p4_actual_vs_forecast")

    fig, ax = plotting.plt.subplots(figsize=(9, 4.5))
    cats = ["ALL", "FOODS", "HOUSEHOLD", "HOBBIES"]
    acc = pd.concat([overall, by_cat])
    width = 0.26
    labels = {"naive": "Naive", "seasonal_naive": "Seasonal naive", "lightgbm": "LightGBM"}
    for i, m in enumerate(methods):
        vals = [acc[(acc["group"] == c) & (acc["method"] == m)]["wape"].iloc[0] * 100 for c in cats]
        bars = ax.bar(np.arange(4) + (i - 1) * width, vals, width - 0.03,
                      color=plotting.SERIES_COLORS[[3, 1, 0][i]], label=labels[m])
        ax.bar_label(bars, fmt="%.1f", fontsize=8, color=plotting.TEXT_SECONDARY, padding=2)
    ax.set_xticks(range(4), ["All series", "Foods", "Household", "Hobbies"])
    ax.set_ylabel("WAPE (%) - lower is better")
    ax.set_title("Forecast error on the 28-day hold-out, by category")
    ax.legend()
    plotting.save(fig, "p4_wape_by_category")

    summary = {
        "test_window_d_num": [test_start, max_d],
        "test_dates": [str(test["date"].min().date()), str(test["date"].max().date())],
        "best_num_trees": int(best_rounds),
        "overall": overall.set_index("method")[["wape", "mape"]].to_dict(orient="index"),
        "by_category": {c: g.set_index("method")[["wape", "mape"]].to_dict(orient="index")
                        for c, g in by_cat.groupby("group")},
        "zero_actual_days_in_test": int((test["units"] == 0).sum()),
        "feature_importance_gain_share_top10": imp.head(10).to_dict(),
    }
    (config.RESULTS_DIR / "phase4_summary.json").write_text(json.dumps(summary, indent=2, default=str),
                                                           encoding="utf-8")
    print("Phase 4: forecasting (store x category, 28 days)")
    print(f"  Test window {summary['test_dates']}, trees: {best_rounds}")
    print(pd.concat([overall, by_cat]).pivot(index="group", columns="method", values="wape")
          .map(lambda v: f"{v:.1%}").to_string())
    print("  MAPE overall:", {m: f"{v['mape']:.1%}" for m, v in summary["overall"].items()})
    print("  Top features:", list(imp.head(6).index))


if __name__ == "__main__":
    main()
