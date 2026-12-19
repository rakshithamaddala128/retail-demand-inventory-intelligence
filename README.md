# Retail Demand & Inventory Intelligence

This project turns five years of Walmart sales (the M5 dataset) into inventory decisions:
- which products matter most
- how predictable each product's demand is
- how much safety stock to hold
- where stock-outs are likely costing sales

It is written for a store-operations or supply-chain manager.

> **Important:** the data has **no stock levels**. Stock-outs are **inferred** from sales patterns, and
> inventory KPIs come from a **simulation** with an **assumed 7-day lead time**. Both are labelled
> wherever they appear.

## Key findings

| Question | Answer (from the real data) |
|---|---|
| Which products matter most? | **37.9% of item-store SKUs bring 80% of revenue** (last 52 weeks). That is much flatter than the classic 80/20 rule. The 19% of SKUs that are high-value *and* steady (AX) bring 48% of revenue. |
| How predictable is demand? | Only 24% of SKUs have steady weekly demand (X, CV ≤ 0.5). **36.9% are intermittent even week to week** (Syntetos-Boylan ADI > 1.32), bringing 15.9% of revenue. At daily level, 88% are intermittent. |
| Can we forecast it? | A LightGBM model forecasts 28 days ahead by store and category with **7.8% WAPE**, against 11.4% for seasonal naive and 22.2% for naive. That's a 32% cut in error compared with the best baseline. |
| Does safety stock pay off? *(simulated)* | Over the last 6 months, safety stock at a 95% service level raises the **simulated fill rate from 86.2% to 94.4%**. Stock-out days per SKU fall from 13.9 to 4.9, for about $454k of extra average inventory. It works for steady SKUs (98.6% fill) but not for erratic ones (65.9%). |
| Where are we losing sales? *(inferred)* | About **$830k of sales (1.8% of revenue) was probably lost to stock-outs** in the last year. 94% of it is on A-class SKUs. The top store is **CA_3**, the top department **FOODS_3**, and the top pair **CA_3 / FOODS_3** at an estimated $68k. |
| What drives demand? | Weekends sell 30–44% more than midweek. SNAP (food-stamp) days lift Foods by **+10% (CA), +15% (TX) and +30% (WI)**. Labor Day adds +21%, and New Year (−25%) and Thanksgiving (−17%) are quiet. Prices are inelastic: a 10% price rise goes with 3–8% fewer units. |

![ABC-XYZ matrix](reports/figures/p3_abc_xyz_matrix.png)
![Forecast vs actual](reports/figures/p4_actual_vs_forecast.png)
![Simulated policy](reports/figures/p5_simulation_fill_rate_cover.png)
![Inferred lost sales](reports/figures/p6_lost_sales_store_dept.png)

More charts are in [reports/figures/](reports/figures/), and the full story with takeaways is in
[notebooks/analysis.ipynb](notebooks/analysis.ipynb).

## Dashboard (3 pages)

The dashboard is designed for Power BI: the star-schema CSVs come from step 07 and the build guide
is [POWERBI_GUIDE.md](POWERBI_GUIDE.md). The pages below are a **preview drawn in Python** from the
same CSVs. Every card is computed with the same formulas as the guide's DAX measures, and step 09
checks that they reproduce the pipeline's numbers exactly.

**Page 1: Demand overview**
![Dashboard page 1](reports/dashboard/page1_demand_overview.png)

**Page 2: ABC-XYZ and inventory policy** *(simulated KPIs)*
![Dashboard page 2](reports/dashboard/page2_abc_xyz_inventory_policy.png)

**Page 3: Forecast accuracy and stock-out risk** *(lost sales are inferred)*
![Dashboard page 3](reports/dashboard/page3_forecast_stockout_risk.png)

## Recommendations

1. **Daily zero-sales alert for A-class SKUs.** Raise a shelf check when an item that normally sells
   every day records **3 zero-sales days in a row (if it averages 2 a day) or 2 (if it averages 3 or more a day)**.
   Under both checks used here, such a run is less than 1% likely by chance. Pilot it in **CA_3 / FOODS_3**.
2. **Adopt the reorder points in `dim_item`** (z = 1.65, 7-day lead time) for X and Y SKUs, where the
   simulated fill rate is 98.6% and 91.6%.
3. **Give Z and intermittent SKUs their own policy.** The normal-distribution safety-stock formula
   under-protects them. Use intermittent-demand forecasting (Croston/SBA) and set service targets
   by value: high for AZ, minimal stock or a delisting review for CZ.
4. **Plan Foods stock and staffing around SNAP days and weekends**, especially in Wisconsin.
5. **Use the store × category forecast** for replenishment and labour planning.

## Data

[M5 Forecasting – Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) (Kaggle, Walmart):
- daily unit sales of 3,049 products in 10 stores in California, Texas and Wisconsin, from 2011-01-29
  to 2016-05-22: 30,490 series and 59.2 million item-store-days
- weekly prices
- an event and SNAP calendar

**The data isn't in this repository.** The competition rules don't allow redistributing it. To get
it, accept the rules on Kaggle and download the zip yourself.

Data quality: no gaps, duplicates or negative values. 20.8% of rows fall before a product's first
price; these are treated as **not yet launched**, not zero demand, and none of them has a sale.
Even after launch, 59.6% of item-store days sell nothing.

## Approach

| Phase | What | How |
|---|---|---|
| 1 | Load & reshape | DuckDB unpivots the wide file (30,490 × 1,941 days) to 59M rows, joins calendar and prices, computes revenue and writes Parquet. pandas never loads the full table. |
| 2 | Demand patterns | Trend, weekday and month seasonality. A regression with state × month and state × weekday controls measures the event and SNAP effects. A log-log within-item regression gives each department's price elasticity, with clustered CIs. |
| 3 | ABC-XYZ | ABC by revenue (80/15/5). XYZ by the CV of weekly units (cut-offs 0.5 and 1.0, which on this data sit near the 25th and 75th percentiles). Syntetos-Boylan on daily and weekly buckets. Each of the 9 cells gets a stocking policy. |
| 4 | Forecasting | One global LightGBM model for 30 store × category series, with a 28-day hold-out. This is **direct** forecasting: every sales feature is lagged ≥ 28 days, so there is no leakage. Baselines are naive and seasonal naive. Metrics are WAPE and MAPE. |
| 5 | Inventory policy | Safety stock = z·σ·√L and reorder point = μ·L + SS, for A and B SKUs. A reorder-point simulation runs on the last 182 days of real demand, using parameters from the 182 days before it, with and without safety stock. |
| 6 | Stock-outs | Zero-sales runs for items selling ≥ 2 a day are flagged if Poisson probability < 1% **and** the item's own recent zero-day rate also makes them < 1% likely. Demand is overdispersed (median variance/mean 2.2), so Poisson alone over-flags. Lost $ = days × recent average units × price. |
| 7 | Power BI | Star-schema CSVs in `data/powerbi/`, built using [POWERBI_GUIDE.md](POWERBI_GUIDE.md). |

All assumptions and thresholds are in [src/utils/config.py](src/utils/config.py).

## Limitations

- **No stock data.** Stock-outs are inferred and inventory KPIs are simulated. Observed sales are
  already reduced by real stock-outs, so true demand is somewhat higher than what was sold.
- **Assumed parameters:** 7-day lead time, 14-day order quantity, lost sales (no backorders).
- **One 28-day test window** for the forecast. A rolling back-test would strengthen the claim.
- **Elasticities are associations**, not experiments: promotions and competitor prices are unobserved.
- **US data from 10 stores, 2011–2016.** Results may not transfer to other retailers or markets.

## How to run

Requirements: Python 3.12 on Windows, macOS or Linux. The pipeline takes about 3 minutes (measured
on this project's laptop: 8 cores, 16 GB RAM). Results are reproducible: two full runs give identical numbers. DuckDB's memory is capped at 4 GB (`RDI_DUCKDB_MEMORY`), and it spills to disk above that.

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Put m5-forecasting-accuracy.zip in your Downloads folder (or pass its path to step 00), then:
python run_all.py                 # all steps: unzip -> phases 1-7 -> notebook -> dashboard preview
python run_all.py --from 4        # rerun from a given step
```

No environment variables or API keys are needed.

Outputs:
- `data/processed/`: Parquet files
- `data/powerbi/`: CSVs for the dashboard
- `reports/figures/`: charts
- `reports/results/`: every number quoted here
- `notebooks/analysis.ipynb`: the analysis story
- `reports/dashboard/`: the 3-page dashboard preview

### Tests and lint

```bash
pytest -q          # unit tests + an end-to-end run on a tiny synthetic dataset
ruff check .
```

## Project structure

```
sql/        01_unpivot_sales, 02_revenue, 03_aggregates, 04_item_store_stats (DuckDB)
src/        00-09 numbered pipeline steps; utils/ = tested helpers (classification, metrics,
            inventory, stockouts, plotting, config)
notebooks/  analysis.ipynb
reports/    figures/, results/ and dashboard/
tests/      pytest tests + synthetic M5-format data generator
run_all.py  one command for the whole pipeline
```

Also see [LEARNING.md](LEARNING.md) (concepts and interview Q&A) and
[RESULTS_FOR_RESUME.md](RESULTS_FOR_RESUME.md) (resume bullets with sources).
