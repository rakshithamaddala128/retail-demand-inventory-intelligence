-- 02_revenue.sql
-- Revenue summaries (revenue = units x weekly sell price, computed in 01_unpivot_sales.sql).
-- Only "launched" rows count: before its first price an item was not on sale.

-- Revenue and units by year x state x store x category.
COPY (
    SELECT year(date) AS year, state_id, store_id, cat_id,
           SUM(units)   AS units,
           SUM(CAST(ROUND(revenue * 100) AS BIGINT)) / 100.0 AS revenue,
           COUNT(DISTINCT date) AS days_covered
    FROM read_parquet('{sales_long}')
    WHERE is_launched
    GROUP BY ALL
    ORDER BY ALL
) TO '{processed}/revenue_by_year_store_cat.parquet' (FORMAT parquet);
