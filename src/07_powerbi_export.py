"""Phase 7: export a small star schema as CSV files for Power BI (data/powerbi/).

Facts  : fact_sales_weekly (item x store x week, last 52 weeks), fact_forecast (store x category
         x day), fact_stockout_flags (one row per inferred stock-out streak)
Dims   : dim_item (one row per item x store SKU, with ABC-XYZ, safety stock, reorder point),
         dim_store, dim_date
The weekly fact is limited to the last 52 weeks to keep the file small; full history stays in
the Parquet files.
"""

import pandas as pd

from utils import config, db

STATE_NAMES = {"CA": "California", "TX": "Texas", "WI": "Wisconsin"}


def main() -> None:
    config.ensure_dirs()
    out = config.POWERBI_DIR
    con = db.connect()
    p = db.default_params()

    # ---- dim_date (every calendar day in the sales data) ----
    cal = pd.read_parquet(config.PROCESSED_DIR / "calendar.parquet")
    max_d = int(con.execute("SELECT MAX(d_num) FROM read_parquet('{sales_long}')".format(**p)).fetchone()[0])
    cal = cal[cal["d_num"] <= max_d]
    cal["date"] = pd.to_datetime(cal["date"])
    week_start = cal.groupby("wm_yr_wk")["date"].transform("min")
    dim_date = pd.DataFrame({
        "date": cal["date"].dt.date, "d_num": cal["d_num"], "wm_yr_wk": cal["wm_yr_wk"],
        "week_start": week_start.dt.date, "year": cal["year"], "month": cal["month"],
        "month_name": cal["date"].dt.strftime("%b"), "weekday": cal["weekday"],
        "weekday_num": cal["date"].dt.day_of_week + 1, "event_name": cal["event_name_1"],
        "event_type": cal["event_type_1"], "snap_CA": cal["snap_CA"], "snap_TX": cal["snap_TX"],
        "snap_WI": cal["snap_WI"],
    })
    dim_date.to_csv(out / "dim_date.csv", index=False)

    # ---- dim_store ----
    stores = con.execute(
        "SELECT DISTINCT store_id, state_id FROM read_parquet('{sales_long}') ORDER BY 1".format(**p)).df()
    stores["state_name"] = stores["state_id"].map(STATE_NAMES)
    stores.to_csv(out / "dim_store.csv", index=False)

    # ---- dim_item (item x store SKU) ----
    classes = pd.read_parquet(config.PROCESSED_DIR / "item_store_classes.parquet")
    policy = pd.read_parquet(config.PROCESSED_DIR / "inventory_policy.parquet")
    pol_cols = {
        "rec_mean_daily": "avg_daily_units_last182d", "rec_sd_daily": "sd_daily_units_last182d",
        "rec_safety_stock": "safety_stock_units", "rec_reorder_point": "reorder_point_units",
        "rec_order_qty": "order_qty_units", "fill_rate_ss": "sim_fill_rate_with_ss",
        "fill_rate_no_ss": "sim_fill_rate_no_ss", "stockout_days_ss": "sim_stockout_days_with_ss",
        "stockout_days_no_ss": "sim_stockout_days_no_ss", "days_cover_ss": "sim_days_cover_with_ss",
        "days_cover_no_ss": "sim_days_cover_no_ss", "avg_on_hand_ss": "sim_avg_on_hand_with_ss",
        "avg_on_hand_no_ss": "sim_avg_on_hand_no_ss", "sim_demand": "sim_units_demanded",
        "served_ss": "sim_units_served_with_ss", "served_no_ss": "sim_units_served_no_ss",
    }
    policy = policy[["item_store_id", *pol_cols]].rename(columns=pol_cols)
    dim_item = classes.merge(policy, on="item_store_id", how="left").rename(
        columns={"revenue": "revenue_52w", "units": "units_52w"})
    dim_item = dim_item[["item_store_id", "item_id", "dept_id", "cat_id", "store_id", "revenue_52w",
                         "units_52w", "avg_price", "abc", "xyz", "abc_xyz", "cv_weekly", "adi", "adi_weekly",
                         "intermittent", "intermittent_weekly", "sbc_class", "policy", *pol_cols.values()]]
    dim_item.to_csv(out / "dim_item.csv", index=False, float_format="%.4f")

    # ---- fact_sales_weekly (last 52 Walmart weeks, SKUs on sale) ----
    weekly = con.execute(
        """WITH w AS (SELECT * FROM read_parquet('{processed}/weekly_item_store.parquet')),
                last_weeks AS (SELECT DISTINCT wm_yr_wk FROM w ORDER BY wm_yr_wk DESC LIMIT 52)
           SELECT item_id || '_' || store_id AS item_store_id, wm_yr_wk,
                  CAST(week_start AS DATE) AS week_start, units, ROUND(revenue, 2) AS revenue,
                  sell_price, days_on_sale
           FROM w WHERE wm_yr_wk IN (SELECT wm_yr_wk FROM last_weeks)
           ORDER BY wm_yr_wk, item_store_id""".format(**p)).df()
    weekly.to_csv(out / "fact_sales_weekly.csv", index=False)

    # ---- fact_forecast ----
    fc = pd.read_parquet(config.PROCESSED_DIR / "forecast_store_cat.parquet")
    fc["date"] = pd.to_datetime(fc["date"]).dt.date
    fc = fc.rename(columns={"units": "actual_units", "lightgbm": "forecast_lightgbm",
                            "naive": "forecast_naive", "seasonal_naive": "forecast_seasonal_naive"})
    fc[["date", "store_id", "cat_id", "actual_units", "forecast_lightgbm", "forecast_naive",
        "forecast_seasonal_naive", "is_test"]].to_csv(out / "fact_forecast.csv", index=False,
                                                     float_format="%.2f")

    # ---- fact_stockout_flags ----
    flags = pd.read_parquet(config.PROCESSED_DIR / "stockout_flags.parquet")
    flags["start_date"] = pd.to_datetime(flags["start_date"]).dt.date
    flags["end_date"] = pd.to_datetime(flags["end_date"]).dt.date
    flags.drop(columns=["item_id", "dept_id", "cat_id", "abc", "xyz", "abc_xyz", "state_id"]).to_csv(
        out / "fact_stockout_flags.csv", index=False, float_format="%.6g")

    print("Phase 7: Power BI files")
    for f in sorted(out.glob("*.csv")):
        rows = sum(1 for _ in open(f, encoding="utf-8")) - 1
        print(f"  {f.name:28s} {rows:>10,} rows  {f.stat().st_size / 1e6:6.1f} MB")


if __name__ == "__main__":
    main()
