-- 04_item_store_stats.sql
-- One row per item x store with the statistics needed for ABC-XYZ and Syntetos-Boylan,
-- over the most recent {window_days} days (d_num >= {start_d}). Only launched days count.
COPY (
    WITH base AS (
        SELECT item_id, dept_id, cat_id, store_id, d_num, units, revenue, sell_price, is_launched,
               -- 7-day buckets counted back from the last day, so every bucket is a full week
               (d_num - {start_d}) // 7 AS wk
        FROM read_parquet('{sales_long}')
        WHERE d_num >= {start_d}
    ),
    weekly AS (
        SELECT item_id, store_id, wk,
               SUM(units)                          AS week_units,
               COUNT(*) FILTER (WHERE is_launched) AS days_launched
        FROM base
        GROUP BY ALL
    ),
    week_stats AS (            -- weekly demand mean & standard deviation, full weeks on sale only
        -- std computed from exact integer sums: sqrt(n*sum(u^2) - sum(u)^2) / n  (same as STDDEV_POP,
        -- but identical on every run because integer sums have no rounding)
        SELECT item_id, store_id,
               SUM(week_units) / COUNT(*)                                            AS mean_weekly_units,
               sqrt(COUNT(*) * SUM(week_units * week_units) - SUM(week_units) * SUM(week_units)) / COUNT(*)
                                                                                     AS sd_weekly_units,
               COUNT(*)               AS full_weeks,
               COUNT(*) FILTER (WHERE week_units > 0) AS selling_weeks
        FROM weekly
        WHERE days_launched = 7
        GROUP BY ALL
    ),
    day_stats AS (
        SELECT item_id, store_id,
               ANY_VALUE(dept_id) AS dept_id,
               ANY_VALUE(cat_id)  AS cat_id,
               COALESCE(SUM(CAST(ROUND(revenue * 100) AS BIGINT)) / 100.0, 0) AS revenue,
               SUM(units)                                            AS units,
               COUNT(*) FILTER (WHERE is_launched)                   AS launched_days,
               COUNT(*) FILTER (WHERE is_launched AND units > 0)     AS selling_days,
               SUM(units) FILTER (WHERE units > 0)
                   / COUNT(*) FILTER (WHERE units > 0)               AS mean_sale_size,
               sqrt(COUNT(*) FILTER (WHERE units > 0) * SUM(CAST(units AS BIGINT) * units) FILTER (WHERE units > 0)
                    - SUM(units) FILTER (WHERE units > 0) * SUM(units) FILTER (WHERE units > 0))
                   / COUNT(*) FILTER (WHERE units > 0)               AS sd_sale_size,
               SUM(CAST(ROUND(sell_price * 100) AS BIGINT)) / COUNT(sell_price) / 100.0 AS avg_price
        FROM base
        GROUP BY item_id, store_id
    )
    SELECT d.*, w.mean_weekly_units, w.sd_weekly_units, COALESCE(w.full_weeks, 0) AS full_weeks,
           COALESCE(w.selling_weeks, 0) AS selling_weeks
    FROM day_stats AS d
    LEFT JOIN week_stats AS w USING (item_id, store_id)
) TO '{processed}/item_store_stats.parquet' (FORMAT parquet);
