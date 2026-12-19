# Resume bullets, with where every number comes from

All numbers come from `python run_all.py` on the real M5 data. Each one can be traced to a file in
`reports/results/`.

## Bullet 1: concentration and intermittency (holds)

> **Analysed 59M rows of Walmart sales (30,490 product-store SKUs) with DuckDB and found 37.9% of SKUs drove 80% of revenue, while 36.9% had intermittent weekly demand needing a separate stocking policy.**

| Number | Source |
|---|---|
| 59M rows (59,181,090) | `phase1_quality.json` → `rows_long_table` |
| 30,490 SKUs | `phase1_quality.json` → `item_store_series` |
| 37.9% of SKUs | `phase3_summary.json` → `share_skus_class_A` = 0.3787 |
| 80% of revenue | `phase3_summary.json` → `revenue_share_class_A` = 0.8000 (last 52 weeks) |
| 36.9% intermittent | `phase3_summary.json` → `share_intermittent_weekly` = 0.3690 (Syntetos-Boylan ADI > 1.32 on weekly buckets) |

*Honesty notes:*
- **37.9% is not the "20% of SKUs" people expect.** Say it as it is. It's a finding in itself:
  revenue is spread widely.
- **Weekly vs daily intermittency.** On **daily** buckets, 88.0% of SKUs are intermittent
  (`share_intermittent`). Quote the weekly figure and mention the daily one only if asked. The daily
  rule flags almost everything, so it isn't useful for setting policy.

## Bullet 2: forecasting (holds)

> **Forecast 28-day demand for 10 stores × 3 categories with LightGBM (WAPE 7.8% vs 11.4% for a seasonal-naive and 22.2% for a naive baseline), using leakage-safe direct forecasting with lags ≥ 28 days.**

| Number | Source |
|---|---|
| WAPE 7.8% | `phase4_summary.json` → `overall.lightgbm.wape` = 0.0775 |
| 11.4% seasonal naive | `phase4_summary.json` → `overall.seasonal_naive.wape` = 0.1138 |
| 22.2% naive | `phase4_summary.json` → `overall.naive.wape` = 0.2219 |
| Test window | `phase4_summary.json` → `test_dates` = 2016-04-25 to 2016-05-22 |

*Honesty note:* the template asked only for the naive comparison (7.8% vs 22.2%). **Include the
seasonal-naive baseline too.** Naive is a weak baseline, and interviewers respect beating the
stronger one: a 32% error reduction (1 − 7.75/11.38). It's one 28-day test window; say so if asked.

## Bullet 3: stock-outs (holds, reworded to show it is an estimate)

> **Inferred likely stock-outs from improbable zero-sales runs (Poisson plus an item-level check), estimating ~$830K in lost sales a year (1.8% of revenue, 94% on top-revenue SKUs); recommended a daily zero-sales alert for A-class items, piloted in the highest-loss store-department (CA_3 Foods).**

| Number | Source |
|---|---|
| ~$830K | `phase6_summary.json` → `est_lost_revenue_usd` = 829,635 (window 2015-05-25 to 2016-05-22) |
| 1.8% of revenue | `phase6_summary.json` → `lost_as_share_of_window_revenue` = 0.0184 |
| 94% on A-class | `phase6_summary.json` → `lost_revenue_share_by_abc.A` = 0.938 |
| CA_3 / FOODS_3 | `phase6_summary.json` → `top5_store_dept` (≈ $68K) |
| Alert rule (3 days at 2 units/day, 2 days at ≥3/day) | `phase6_summary.json` → `alert_rule_min_zero_days_by_avg_units` |

*Honesty notes:*
- **Always say "estimated" or "inferred".** M5 has no stock data.
- **Poisson alone would give $1.37M** (`poisson_only_est_lost_revenue_usd`). I report the lower
  figure because demand is overdispersed (median variance/mean 2.2), so Poisson alone over-flags
  short gaps. Explaining this choice is a strong interview point.

## Optional bullet 4: safety stock (simulated)

> **Set safety stock and reorder points for 21K high-value SKUs and back-tested them in a 6-month simulation on real demand: simulated fill rate rose from 86.2% to 94.4% and stock-out days per SKU fell from 13.9 to 4.9.**

| Number | Source |
|---|---|
| 21K SKUs (21,074 A+B; 20,858 simulated) | `phase5_summary.json` → `skus_A_B`, `skus_simulated` |
| 86.2% → 94.4% | `phase5_simulation_summary.csv` → row `ALL`, `fill_rate_no_ss` / `fill_rate_ss` |
| 13.9 → 4.9 days | same row, `avg_stockout_days_no_ss` / `avg_stockout_days_ss` |

*Honesty note:* label it **simulated**, with an assumed 7-day lead time. Be ready to explain that it
works for steady SKUs (98.6%) and not for erratic ones (65.9%).
