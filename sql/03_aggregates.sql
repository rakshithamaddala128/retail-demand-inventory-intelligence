-- 03_aggregates.sql
-- Smaller tables used by the analysis phases, so Python never has to load all 59M rows.
-- Money is summed in whole CENTS (integers): integer sums are exact, so every run gives
-- bit-for-bit identical results (floating-point sums done in parallel can differ in the last digit).

-- A) Daily units / revenue / average price per store x category (30 series; used for trends,
--    seasonality and the 28-day forecast). avg_price = average shelf price of the items on sale.
COPY (
    SELECT s.store_id, s.state_id, s.cat_id, s.d_num, s.date,
           SUM(s.units)                     AS units,
           SUM(CAST(ROUND(s.revenue * 100) AS BIGINT)) / 100.0 AS revenue,
           SUM(CAST(ROUND(s.sell_price * 100) AS BIGINT)) / COUNT(s.sell_price) / 100.0 AS avg_price,
           COUNT(*) FILTER (WHERE s.is_launched) AS items_on_sale,
           ANY_VALUE(s.snap)                AS snap,
           ANY_VALUE(s.event_name_1)        AS event_name_1,
           ANY_VALUE(s.event_type_1)        AS event_type_1
    FROM read_parquet('{sales_long}') AS s
    GROUP BY s.store_id, s.state_id, s.cat_id, s.d_num, s.date
    ORDER BY s.store_id, s.cat_id, s.d_num
) TO '{processed}/daily_store_cat.parquet' (FORMAT parquet);

-- B) Weekly units / revenue / price per item x store (Walmart week). Used for price elasticity
--    and the Power BI weekly fact table. days_on_sale = launched days in that week.
COPY (
    SELECT item_id, dept_id, cat_id, store_id, state_id, wm_yr_wk,
           MIN(date)                             AS week_start,
           SUM(units)                            AS units,
           SUM(CAST(ROUND(revenue * 100) AS BIGINT)) / 100.0 AS revenue,
           MAX(sell_price)                       AS sell_price,
           COUNT(*) FILTER (WHERE is_launched)   AS days_on_sale
    FROM read_parquet('{sales_long}')
    WHERE is_launched
    GROUP BY ALL
) TO '{processed}/weekly_item_store.parquet' (FORMAT parquet, COMPRESSION zstd);
