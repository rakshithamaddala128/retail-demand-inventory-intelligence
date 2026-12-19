-- 01_unpivot_sales.sql
-- Turn the WIDE sales file (one row per item-store, one column per day d_1 ... d_1941)
-- into a LONG table (one row per item-store-day), then attach the calendar and prices.
-- Output: data/processed/sales_long.parquet (~59 million rows) and calendar.parquet.

-- 1) Calendar: one row per day. d_num is the day number (d_1 -> 1) for easy joins and filters.
CREATE OR REPLACE TABLE calendar AS
SELECT
    CAST(date AS DATE)                        AS date,
    d,
    CAST(substr(d, 3) AS SMALLINT)            AS d_num,
    wm_yr_wk,
    weekday,
    wday,
    month,
    year,
    event_name_1, event_type_1, event_name_2, event_type_2,
    CAST(snap_CA AS BOOLEAN) AS snap_CA,
    CAST(snap_TX AS BOOLEAN) AS snap_TX,
    CAST(snap_WI AS BOOLEAN) AS snap_WI
FROM read_csv('{calendar_file}', header = true);

COPY calendar TO '{processed}/calendar.parquet' (FORMAT parquet);

-- 2) Weekly prices: one row per store + item + Walmart week (wm_yr_wk).
CREATE OR REPLACE TABLE prices AS
SELECT store_id, item_id, wm_yr_wk, CAST(sell_price AS DOUBLE) AS sell_price
FROM read_csv('{prices_file}', header = true);

-- 3) Unpivot + joins, streamed straight to Parquet (the 59M rows never sit in memory at once).
COPY (
    WITH wide AS (
        SELECT * FROM read_csv('{sales_file}', header = true)
    ),
    long AS (
        -- UNPIVOT: every column whose name starts with "d_" becomes a row.
        -- The column name goes into "d", the cell value into "units".
        UNPIVOT wide ON COLUMNS('^d_') INTO NAME d VALUE units
    )
    SELECT
        l.item_id, l.dept_id, l.cat_id, l.store_id, l.state_id,
        c.d_num, c.date, c.wm_yr_wk,
        CAST(l.units AS SMALLINT)                        AS units,
        p.sell_price,
        -- No price that week = the product was not on sale yet ("not launched"), NOT zero demand.
        p.sell_price IS NOT NULL                         AS is_launched,
        l.units * p.sell_price                           AS revenue,
        c.event_name_1, c.event_type_1,
        -- SNAP (food-stamp) days differ by state, so pick the flag for this row's state.
        CASE l.state_id WHEN 'CA' THEN c.snap_CA WHEN 'TX' THEN c.snap_TX ELSE c.snap_WI END AS snap
    FROM long AS l
    JOIN calendar AS c USING (d)
    LEFT JOIN prices AS p
           ON p.store_id = l.store_id AND p.item_id = l.item_id AND p.wm_yr_wk = c.wm_yr_wk
) TO '{sales_long}' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 1000000);
