"""Phase 1: load and reshape the M5 data with DuckDB, then run data-quality checks.

Creates data/processed/*.parquet and reports/results/phase1_quality.json.
"""

import json
import time

from utils import config, db


def run_reshape(con) -> None:
    """Run the three SQL files: unpivot + joins, revenue summary, smaller aggregates."""
    for sql_file in ("01_unpivot_sales.sql", "02_revenue.sql", "03_aggregates.sql"):
        t0 = time.time()
        db.run_sql_file(con, sql_file)
        print(f"  {sql_file} done in {time.time() - t0:,.0f}s")


def quality_checks(con) -> dict:
    """Data-quality checks on the long table. Every number here is computed, never typed in."""
    q = lambda sql: con.execute(sql.format(**db.default_params())).fetchone()  # noqa: E731

    rows, items, item_stores, stores, depts, cats, states = q(
        """SELECT COUNT(*), COUNT(DISTINCT item_id), COUNT(DISTINCT (item_id, store_id)),
                  COUNT(DISTINCT store_id), COUNT(DISTINCT dept_id), COUNT(DISTINCT cat_id),
                  COUNT(DISTINCT state_id)
           FROM read_parquet('{sales_long}')"""
    )
    first_date, last_date, n_days, min_d, max_d = q(
        """SELECT MIN(date), MAX(date), COUNT(DISTINCT date), MIN(d_num), MAX(d_num)
           FROM read_parquet('{sales_long}')"""
    )
    duplicate_keys = q(
        """SELECT COUNT(*) - COUNT(DISTINCT (item_id, store_id, d_num))
           FROM read_parquet('{sales_long}')"""
    )[0]
    (missing_price_rows, sales_without_price, negative_units, null_units,
     zero_all, zero_launched, launched_rows, total_units, total_revenue) = q(
        """SELECT COUNT(*) FILTER (WHERE NOT is_launched),
                  COUNT(*) FILTER (WHERE NOT is_launched AND units > 0),
                  COUNT(*) FILTER (WHERE units < 0),
                  COUNT(*) FILTER (WHERE units IS NULL),
                  COUNT(*) FILTER (WHERE units = 0),
                  COUNT(*) FILTER (WHERE units = 0 AND is_launched),
                  COUNT(*) FILTER (WHERE is_launched),
                  SUM(units),
                  SUM(CAST(ROUND(revenue * 100) AS BIGINT)) / 100.0
           FROM read_parquet('{sales_long}')"""
    )
    # When did each item-store get its first price ("launch")? Share already on sale on day 1.
    launched_day1, median_launch_d = q(
        """WITH first_sale AS (
               SELECT item_id, store_id, MIN(d_num) FILTER (WHERE is_launched) AS first_d
               FROM read_parquet('{sales_long}') GROUP BY item_id, store_id)
           SELECT AVG(CASE WHEN first_d = 1 THEN 1.0 ELSE 0.0 END), MEDIAN(first_d)
           FROM first_sale"""
    )
    # Price gaps after launch (no price in a week between first and last priced week).
    priced_gaps = q(
        """WITH s AS (
               SELECT item_id, store_id, d_num, is_launched,
                      MIN(d_num) FILTER (WHERE is_launched) OVER (PARTITION BY item_id, store_id) AS first_d
               FROM read_parquet('{sales_long}'))
           SELECT COUNT(*) FILTER (WHERE d_num > first_d AND NOT is_launched) FROM s"""
    )[0]
    # Days on which a whole store sold (almost) nothing, e.g. Christmas closures.
    closed_store_days = con.execute(
        """WITH d AS (SELECT store_id, d_num, date, SUM(units) AS u
                      FROM read_parquet('{sales_long}') GROUP BY ALL),
                m AS (SELECT store_id, MEDIAN(u) AS med FROM d GROUP BY store_id)
           SELECT d.store_id, CAST(d.date AS VARCHAR) AS date, d.u
           FROM d JOIN m USING (store_id) WHERE d.u < 0.1 * m.med ORDER BY d.date, d.store_id""".format(
            **db.default_params()
        )
    ).df()

    return {
        "rows_long_table": int(rows),
        "expected_rows": int(item_stores) * int(n_days),
        "items": int(items),
        "item_store_series": int(item_stores),
        "stores": int(stores),
        "departments": int(depts),
        "categories": int(cats),
        "states": int(states),
        "first_date": str(first_date),
        "last_date": str(last_date),
        "days": int(n_days),
        "d_num_range": [int(min_d), int(max_d)],
        "date_gaps": int(max_d) - int(min_d) + 1 - int(n_days),
        "duplicate_keys": int(duplicate_keys),
        "rows_without_price_not_launched": int(missing_price_rows),
        "share_rows_without_price": missing_price_rows / rows,
        "rows_with_sales_but_no_price": int(sales_without_price),
        "price_gaps_after_launch_rows": int(priced_gaps),
        "negative_units_rows": int(negative_units),
        "null_units_rows": int(null_units),
        "share_zero_sales_all_rows": zero_all / rows,
        "share_zero_sales_launched_rows": zero_launched / launched_rows,
        "share_item_stores_on_sale_from_day1": float(launched_day1),
        "median_launch_day_number": float(median_launch_d),
        "total_units": int(total_units),
        "total_revenue_usd": float(total_revenue),
        "store_days_near_zero_sales": closed_store_days.to_dict(orient="records"),
    }


def main() -> None:
    config.check_raw_files()
    config.ensure_dirs()
    con = db.connect()
    t0 = time.time()
    print("Phase 1: reshaping with DuckDB ...")
    run_reshape(con)
    print("Running data-quality checks ...")
    results = quality_checks(con)
    results["runtime_seconds"] = round(time.time() - t0, 1)
    out = config.RESULTS_DIR / "phase1_quality.json"
    out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")

    r = results
    print(f"\nLong table: {r['rows_long_table']:,} rows (expected {r['expected_rows']:,})")
    print(f"{r['items']:,} items, {r['stores']} stores, {r['states']} states, "
          f"{r['first_date']} to {r['last_date']} ({r['days']:,} days, {r['date_gaps']} gaps)")
    print(f"Duplicate keys: {r['duplicate_keys']}, negative units: {r['negative_units_rows']}, "
          f"null units: {r['null_units_rows']}")
    print(f"Rows with no price (not yet launched): {r['share_rows_without_price']:.1%}; "
          f"of those, rows with sales anyway: {r['rows_with_sales_but_no_price']:,}")
    print(f"Zero-sales share: {r['share_zero_sales_all_rows']:.1%} of all rows, "
          f"{r['share_zero_sales_launched_rows']:.1%} of launched rows")
    print(f"Store-days with near-zero sales: {len(r['store_days_near_zero_sales'])}")
    print(f"Total revenue: ${r['total_revenue_usd']:,.0f}  |  saved {out}")


if __name__ == "__main__":
    main()
