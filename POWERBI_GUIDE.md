# Power BI guide: Retail Demand & Inventory Intelligence

This guide explains how to build the 3-page dashboard in **Power BI Desktop** from the CSV files that
`python run_all.py` writes to `data/powerbi/`.

> **Two labels must be visible on the dashboard:**
> - **Inventory KPIs (fill rate, days of cover, stock-out days) are SIMULATED.** M5 has no stock levels.
> - **Lost sales from stock-outs are INFERRED** from improbable runs of zero-sales days, not observed.

---

## 1. The files (star schema)

| File | Grain (one row per…) | Key columns | Notes |
|---|---|---|---|
| `fact_sales_weekly.csv` | SKU (item × store) × Walmart week | `item_store_id`, `week_start` | Last 52 weeks only, to keep the file small |
| `fact_forecast.csv` | store × category × day | `store_id`, `cat_id`, `date` | 90 days of history plus the 28-day hold-out (`is_test = True`) with 3 forecasts |
| `fact_stockout_flags.csv` | zero-sales streak that the Poisson test flags | `item_store_id`, `start_date` | **Use only `counted_as_lost_sales = True` for $.** Those rows also pass the empirical check and are 28 days or shorter. `poisson_only_short = True` gives the looser Poisson-only figure. |
| `dim_item.csv` | SKU (item × store) | `item_store_id` | ABC, XYZ, intermittent flag, policy, safety stock, reorder point, simulated KPIs |
| `dim_store.csv` | store | `store_id` | State and state name |
| `dim_date.csv` | day | `date` | Week, month, weekday, events, SNAP days |

## 2. Import

1. **Home → Get data → Text/CSV**, then load each of the 6 files. Click **Load** for each one; you
   don't need Transform.
2. In **Table view**, check the column types:
   - `date`, `week_start`, `start_date`, `end_date`: **Date**
   - `is_test`, `intermittent`, `counted_as_lost_sales`, `ongoing_at_data_end`, `snap_*`: **True/False**
   - IDs (`item_store_id`, `store_id`, …): **Text**. Money columns: **Fixed decimal number**.
   - `intermittent_weekly`: **True/False**
3. Add a small category table so one slicer filters both facts. Go to **Modeling → New table**:
   ```DAX
   dim_category = DISTINCT ( dim_item[cat_id] )
   ```

## 3. Relationships (Model view)

Create these relationships. All are **one-to-many, single direction**, from the dimension (1) to the fact (*):

| From (1) | To (*) |
|---|---|
| `dim_item[item_store_id]` | `fact_sales_weekly[item_store_id]` |
| `dim_item[item_store_id]` | `fact_stockout_flags[item_store_id]` |
| `dim_store[store_id]` | `dim_item[store_id]` |
| `dim_store[store_id]` | `fact_forecast[store_id]` |
| `dim_category[cat_id]` | `dim_item[cat_id]` |
| `dim_category[cat_id]` | `fact_forecast[cat_id]` |
| `dim_date[date]` | `fact_sales_weekly[week_start]` |
| `dim_date[date]` | `fact_forecast[date]` |
| `dim_date[date]` | `fact_stockout_flags[start_date]` |

Why it is built this way: a store or category slicer reaches the SKU-level facts *through*
`dim_item`, and reaches the forecast fact directly. Each fact can be reached by only one path, so
Power BI never meets an ambiguous relationship. Don't relate `fact_stockout_flags[store_id]` to
`dim_store`, because it already gets the store through `dim_item`.

Mark `dim_date` as the date table: **Table tools → Mark as date table → `date`**.

## 4. DAX measures

Create a blank table called `_Measures` (**Home → Enter data → Load**), then add these measures to it.

```DAX
-- ---------- Sales ----------
Revenue = SUM ( fact_sales_weekly[revenue] )
Units = SUM ( fact_sales_weekly[units] )
Avg Price = DIVIDE ( [Revenue], [Units] )
Active SKUs = DISTINCTCOUNT ( fact_sales_weekly[item_store_id] )

-- ---------- ABC-XYZ (from dim_item, last 52 weeks) ----------
SKU Count = COUNTROWS ( dim_item )
Revenue 52w = SUM ( dim_item[revenue_52w] )
Revenue Share =
    DIVIDE ( [Revenue 52w], CALCULATE ( [Revenue 52w], REMOVEFILTERS ( dim_item[abc], dim_item[xyz] ) ) )
SKU Share =
    DIVIDE ( [SKU Count], CALCULATE ( [SKU Count], REMOVEFILTERS ( dim_item[abc], dim_item[xyz] ) ) )
-- Weekly Syntetos-Boylan flag (ADI > 1.32 on weekly buckets); dim_item[intermittent] is the daily flag
Intermittent SKU % = DIVIDE ( CALCULATE ( [SKU Count], dim_item[intermittent_weekly] = TRUE () ), [SKU Count] )

-- ---------- Forecast accuracy (hold-out days only) ----------
Actual Units (Test) = CALCULATE ( SUM ( fact_forecast[actual_units] ), fact_forecast[is_test] = TRUE () )
WAPE LightGBM =
    DIVIDE (
        SUMX ( FILTER ( fact_forecast, fact_forecast[is_test] ),
               ABS ( fact_forecast[actual_units] - fact_forecast[forecast_lightgbm] ) ),
        [Actual Units (Test)] )
WAPE Seasonal Naive =
    DIVIDE (
        SUMX ( FILTER ( fact_forecast, fact_forecast[is_test] ),
               ABS ( fact_forecast[actual_units] - fact_forecast[forecast_seasonal_naive] ) ),
        [Actual Units (Test)] )
WAPE Naive =
    DIVIDE (
        SUMX ( FILTER ( fact_forecast, fact_forecast[is_test] ),
               ABS ( fact_forecast[actual_units] - fact_forecast[forecast_naive] ) ),
        [Actual Units (Test)] )
WAPE Improvement vs Seasonal Naive = [WAPE Seasonal Naive] - [WAPE LightGBM]

-- ---------- Inferred stock-outs ----------
Est. Lost Sales $ =
    CALCULATE ( SUM ( fact_stockout_flags[est_lost_revenue] ),
                fact_stockout_flags[counted_as_lost_sales] = TRUE () )
Est. Lost Units =
    CALCULATE ( SUM ( fact_stockout_flags[est_lost_units] ),
                fact_stockout_flags[counted_as_lost_sales] = TRUE () )
Stock-out Streaks =
    CALCULATE ( COUNTROWS ( fact_stockout_flags ), fact_stockout_flags[counted_as_lost_sales] = TRUE () )
SKUs with Stock-out =
    CALCULATE ( DISTINCTCOUNT ( fact_stockout_flags[item_store_id] ),
                fact_stockout_flags[counted_as_lost_sales] = TRUE () )

-- ---------- Simulated inventory policy (A and B SKUs, last 182 days) ----------
Sim Fill Rate (with SS) =
    DIVIDE ( SUM ( dim_item[sim_units_served_with_ss] ), SUM ( dim_item[sim_units_demanded] ) )
Sim Fill Rate (no SS) =
    DIVIDE ( SUM ( dim_item[sim_units_served_no_ss] ), SUM ( dim_item[sim_units_demanded] ) )
Sim Days of Cover (with SS) =
    DIVIDE ( SUM ( dim_item[sim_avg_on_hand_with_ss] ), DIVIDE ( SUM ( dim_item[sim_units_demanded] ), 182 ) )
Sim Days of Cover (no SS) =
    DIVIDE ( SUM ( dim_item[sim_avg_on_hand_no_ss] ), DIVIDE ( SUM ( dim_item[sim_units_demanded] ), 182 ) )
Sim Stock-out Days per SKU (with SS) = AVERAGE ( dim_item[sim_stockout_days_with_ss] )
Sim Stock-out Days per SKU (no SS) = AVERAGE ( dim_item[sim_stockout_days_no_ss] )
Total Safety Stock Units = SUM ( dim_item[safety_stock_units] )
```

Format the measures: percentages for WAPE, shares and fill rates; currency for `$` measures;
1 decimal place for days.

## 5. Report layout (3 pages)

Put the same **slicer row** at the top of every page: `dim_store[state_name]`, `dim_store[store_id]`,
`dim_category[cat_id]`. To make them stay in sync across pages, use **View → Sync slicers**.
Give the categories the same colours as the Python charts: Foods `#257DE0`,
Household `#F47230`, Hobbies `#00B894`.

### Page 1: Demand overview
| Visual | Fields | Why this visual |
|---|---|---|
| 4 × **Card** | Revenue, Units, Avg Price, Active SKUs | Headline numbers first |
| **Line chart** | X: `dim_date[date]` (switch off the date hierarchy, so it plots one point per week start); Y: Revenue; Legend: `dim_item[cat_id]` | Trend and seasonality over the year |
| **Clustered bar chart** | Y: `dim_store[store_id]`; X: Revenue | Compare stores; bars sort easily |
| **Bar chart** | Y: `dim_item[dept_id]`; X: Revenue | Which departments matter |
| **Column chart** | X: `dim_store[state_name]`; Y: Revenue | Compare states. (The weekday pattern can't be shown here, because the sales fact is weekly; see the notebook for it.) |

### Page 2: ABC-XYZ and inventory policy
| Visual | Fields | Why this visual |
|---|---|---|
| **Matrix** | Rows: `dim_item[abc]`; Columns: `dim_item[xyz]`; Values: Revenue Share, SKU Share | The 9-cell ABC-XYZ grid; add **background colour** conditional formatting on Revenue Share (one blue scale) |
| 4 × **Card** | Sim Fill Rate (with SS), Sim Fill Rate (no SS), Sim Days of Cover (with SS), Intermittent SKU % | Policy trade-off at a glance (add a "SIMULATED" text box) |
| **Clustered column chart** | X: `dim_item[xyz]`; Y: Sim Stock-out Days per SKU (with SS) and (no SS) | Shows where safety stock helps most |
| **Table** | `item_store_id`, `abc_xyz`, `sbc_class`, `avg_daily_units_last182d`, `safety_stock_units`, `reorder_point_units`, `order_qty_units`, `policy` | Store teams can look up a SKU's reorder point |
| **Slicer** | `dim_item[abc_xyz]` | Drill into one cell |

### Page 3: Forecast accuracy and stock-out risk
| Visual | Fields | Why this visual |
|---|---|---|
| **Line chart** | X: `fact_forecast[date]`; Y: `actual_units`, `forecast_lightgbm`, `forecast_seasonal_naive` (Sum) | Actual vs forecast; a dashed line for the baseline |
| 3 × **Card** | WAPE LightGBM, WAPE Seasonal Naive, WAPE Naive | Model vs baselines |
| **Clustered bar chart** | Y: `dim_category[cat_id]`; X: WAPE LightGBM, WAPE Seasonal Naive | Accuracy by category |
| 2 × **Card** | Est. Lost Sales $, SKUs with Stock-out | Size of the problem (add an "INFERRED, not observed" text box) |
| **Bar chart** | Y: `dim_store[store_id]`; X: Est. Lost Sales $ (sorted descending) | Where to act first |
| **Bar chart** | Y: `dim_item[dept_id]`; X: Est. Lost Sales $ | Which departments to act on |
| **Table** | `fact_stockout_flags`: `item_store_id`, `start_date`, `streak_days`, `recent_avg_daily_units`, `est_lost_revenue` | The worst individual streaks to investigate |

## 6. Checks before you publish

- Compare the cards against the Python results in `reports/results/`. The numbers should match:
  - WAPE matches `phase4_accuracy.csv`
  - lost sales $ matches `phase6_summary.json`
  - fill rate matches `phase5_simulation_summary.csv`
- Every page that shows simulated or inferred numbers has a visible text box that says so.
- Don't publish the `.pbix` with the data inside. The M5 competition rules don't allow
  redistributing the data. Share screenshots instead, or keep the file private.
