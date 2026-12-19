# LEARNING: how this project works, in plain words

## Part 1: Each phase, simply

**Phase 1: Load and reshape.** The sales file is "wide": one row per product-store and one column per
day (1,941 columns). Analysis needs it "long", with one row per product, store and day, which comes
to 59,181,090 rows. That's too big for pandas on a laptop, so DuckDB (a fast SQL engine that runs
inside Python) does the reshaping. It then joins the calendar and the weekly prices, computes
revenue = units × price, and saves everything to Parquet (a compressed, column-based file format).

- **Checks:** no gaps, no duplicates, no negative values.
- **Not yet launched:** 20.8% of rows have no price because the product wasn't on sale yet. None of
  them has a sale, so they're treated as "not yet launched" rather than zero demand.
- **Sparse demand:** even after launch, 59.6% of days sell zero units.

**Phase 2: Demand patterns.**
- **Growth and mix:** revenue grew 9.1% a year (2012–2015), and Foods is 58% of revenue.
- **Weekends:** they sell 30–44% more than Tuesday to Thursday.
- **Events and SNAP days:** a regression compares each event day with a normal day in the same
  state, month and weekday. SNAP days lift Foods by +10% (CA), +15% (TX) and +30% (WI).
- **Price:** a 10% price rise goes with 3–8% fewer units.

**Phase 3: ABC-XYZ.** Every product-store (SKU) gets two letters:
- **ABC = value:** A = the SKUs that make up the top 80% of revenue.
- **XYZ = predictability:** X = steady, Z = erratic.

37.9% of SKUs are A. 36.9% of SKUs have intermittent demand (they skip many weeks). Each of the 9
cells gets a stocking rule.

**Phase 4: Forecasting.** Predict the next 28 days of units for each store × category (30 series).
The last 28 days are hidden, the model is trained on everything before them, and its forecast is
compared with what actually happened:
- **LightGBM:** WAPE 7.6%
- **Repeat last week (seasonal naive):** 11.4%
- **Repeat yesterday (naive):** 22.2%

**Phase 5: Safety stock and simulation.** Each A and B SKU gets a safety stock and a reorder point.
Then a store is "replayed" over the last 6 months of real demand: every day it sells, and when stock
gets low it orders, with the goods arriving 7 days later. The replay runs twice, with and without
safety stock. Fill rate goes from 86.2% to 94.4% (simulated).

**Phase 6: Likely stock-outs.** If an item usually sells 5 a day and then sells 0 for 3 days, that's
almost impossible by chance, so it was probably out of stock. Such runs are flagged, and the lost
sales are estimated as days × usual daily sales × price. The estimate is about $830k in a year
(inferred, not observed).

**Phase 7: Power BI.** The results are exported as small tables (facts and dimensions), and the
guide explains how to build a 3-page dashboard from them.

## Part 2: Concepts (2–3 lines each)

- **Unpivot (wide → long):** turn many columns (d_1 … d_1941) into rows, with one column holding
  the day name and another the value. Long format is what SQL joins, grouping and models expect.
- **DuckDB / Parquet:** DuckDB is an in-process SQL database built for analytics; it streams data
  and can spill to disk, so 59M rows fit on a laptop. Parquet is a compressed columnar file format,
  so you read only the columns you need.
- **ABC analysis:** rank SKUs by revenue and cut where cumulative revenue reaches 80% (A) and 95% (B).
  It shows where money is concentrated and where attention pays.
- **Coefficient of variation (CV):** standard deviation ÷ mean, so variability is scale-free.
  A CV of 0.3 means demand usually stays within about ±30% of its average. A higher CV means less
  predictable.
- **XYZ analysis:** classify SKUs by the CV of weekly demand. Here X ≤ 0.5, Y is 0.5–1.0 and
  Z > 1.0, the standard cut-offs, which on this data fall near the 25th and 75th percentiles.
- **Syntetos-Boylan (ADI, CV²):** ADI = periods ÷ periods with a sale. ADI > 1.32 means
  intermittent demand, and CV² of the sale sizes > 0.49 means sizes vary a lot. Together they give
  4 demand types: smooth, erratic, intermittent and lumpy. Intermittent items need special
  forecasting methods (Croston/SBA).
- **Price elasticity:** % change in units for a 1% change in price, from the slope of
  log(units) on log(price). An elasticity of −0.5 means +10% price goes with about −5% units.
  Between 0 and −1 is "inelastic", so revenue rises when price rises.
- **Fixed effects / controls:** compare like with like, such as an item with its own usual level,
  or a day with the same weekday and month. That way you measure the effect of interest, not
  seasonality or store size.
- **WAPE vs MAPE:** WAPE = total absolute error ÷ total actual units, which weights big days more
  and never divides by zero. MAPE averages the % error of each day; one tiny day can explode it, and
  a zero day makes it undefined. Use WAPE for retail.
- **Data leakage:** the model accidentally sees information it wouldn't have at forecast time,
  which makes test scores look too good. Here every sales feature is ≥ 28 days old (direct
  forecasting), so forecasting day T+28 uses only data up to day T.
- **Direct vs recursive forecasting:** direct means one model predicts each future day using only
  information known today (lags ≥ the horizon). Recursive means predicting one day, feeding the
  prediction back in and repeating; it is more flexible, but errors compound.
- **Baseline (naive / seasonal naive):** the simplest possible forecast. A model is only useful
  if it beats these.
- **Safety stock = z × σ × √L:** extra units to cover demand above average during the lead time.
  σ is the daily standard deviation, L the lead time in days, and z = 1.65 gives about 95%
  coverage. The √L appears because random daily ups and downs partly cancel out.
- **Reorder point = μ × L + safety stock:** when stock on hand + on order falls to this level,
  order. μ × L is the expected demand while you wait for the delivery.
- **Fill rate vs service level:** a 95% (cycle) service level means 95% of order cycles have no
  stock-out. Fill rate is the share of units demanded that were served from stock.
- **Poisson distribution:** models counts of random events at an average rate λ.
  P(0 sales on a day) = e^(−λ), so k zero days in a row = e^(−λk). When that is tiny, the zero run
  probably wasn't chance.
- **Overdispersion:** real demand varies more than Poisson assumes (variance > mean; here the
  median variance ÷ mean is 2.2), so Poisson over-flags short gaps. That's why a second,
  item-specific check was added.

## Part 3: 15 likely interview questions (with model answers)

**1. What problem does this project solve?**
A store manager has to decide what to stock, how much, and where sales are leaking. I used 5 years
of Walmart sales for 30,490 product-store combinations to rank products by value and
predictability. I forecast demand (7.6% WAPE), set safety stock and reorder points, and estimated
that about $830k a year is probably lost to stock-outs.

**2. Why DuckDB and not pandas?**
Unpivoting gives 59 million rows. In pandas that could need several GB of RAM. DuckDB streams the
reshape and the joins straight to Parquet with a 4 GB memory cap, so Phase 1 runs in about 1.5
minutes on my laptop. Pandas only touches the small aggregated tables.

**3. How did you treat missing prices?**
A missing price means the product wasn't on sale yet in that store. That's 20.8% of rows, and I
checked that none of them has a sale. Counting them as zero demand would make products look slower
and more intermittent than they are, so I excluded them.

**4. Explain your ABC result. Is it the 80/20 rule?**
No. 37.9% of SKUs bring 80% of revenue, so revenue is spread wide. I reported that honestly rather
than forcing 80/20. It means inventory attention can't stop at a short top list; the A class
covers 11,547 SKUs.

**5. How did you choose the XYZ thresholds?**
I used the standard cut-offs on the CV of weekly demand: 0.5 and 1.0. I checked them against the
distribution: the 25th percentile CV is 0.51 and the 75th is 1.03. So X is roughly the steadiest
quarter and Z the most erratic quarter. Weekly is the level at which replenishment decisions are
made.

**6. What is intermittent demand and how much did you find?**
Demand that is often zero. Syntetos-Boylan calls a SKU intermittent if ADI > 1.32. On weekly buckets,
36.9% of SKUs are intermittent; on daily buckets, 88%. The daily figure flags almost everything,
so I used weekly for the stocking policy. These SKUs need Croston-type forecasts and different
safety stock.

**7. What did SNAP and events show?**
I controlled for state, month and weekday. SNAP days lift Foods units by about +10% in CA, +15% in
TX and +30% in WI, all with tight confidence intervals. Labor Day is +21%. New Year is −25% and
Thanksgiving −17%, and stores are closed on Christmas.

**8. How did you estimate price elasticity, and what did you find?**
I ran a log-log regression of weekly units on price within each item-store, removing the
department's week-by-week movement in that store, with standard errors clustered by item.
Elasticities range from −0.29 (HOUSEHOLD_1) to −0.88 (FOODS_1), so every department is inelastic:
a 10% price rise goes with 3–8% fewer units. It's correlational, because promotions aren't observed.

**9. Walk me through your forecasting setup.**
There are 30 store × category series. The last 28 days are held out and the 28 before them are used
for early stopping. One LightGBM model covers all series, using calendar, lag, rolling-mean, price,
event and SNAP features. It scored 7.6% WAPE, against 11.4% for seasonal naive and 22.2% for naive,
which is 33% less error than the best baseline.

**10. How did you avoid data leakage?**
I used direct forecasting with all sales lags ≥ 28 days, so every feature for the 28 forecast days
is known on the forecast date. Prices, events and SNAP are planned in advance. The test window was
never used for training or for choosing hyperparameters.

**11. Why WAPE instead of MAPE?**
MAPE divides by each day's actual sales, so near-zero days blow it up, and zero days break it. WAPE
divides total error by total sales, so it reads as "we were off by X% of units". I report MAPE as
well (8.6%), because store × category totals never hit zero in the test window.

**12. Explain the safety stock formula and your result.**
SS = z × σ_daily × √lead-time, and reorder point = average daily demand × lead time + SS. I used
z = 1.65 and an assumed 7-day lead time. In a 6-month simulation on real demand, with parameters
taken from the 6 months before it, the fill rate rose from 86.2% to 94.4%. Stock-out days per SKU
fell from 13.9 to 4.9, for about $454k of extra average inventory. All of this is simulated.

**13. Where did the formula not work, and why?**
For Z (erratic) SKUs the simulated fill rate was only 65.9%. The formula assumes roughly normal
daily demand, but these items are intermittent and lumpy. They need intermittent-demand methods,
and service targets set by their value.

**14. How can you find stock-outs without stock data?**
For items selling at least 2 units a day, I asked how likely a run of zero days is. Under Poisson
it's e^(−λk). But demand turned out to be overdispersed (median variance ÷ mean = 2.2), so Poisson
alone flagged 53,652 runs ($1.37M). I added a second check based on the item's own recent zero-day
rate. That left 14,648 runs on 6,419 SKUs, about $830k or 1.8% of revenue. It's an inference, not
observed stock data.

**15. What would you do next / what are the limitations?**
- **More test windows:** a rolling back-test over several 28-day windows.
- **Better treatment of hidden demand:** observed sales are already reduced by real stock-outs.
- **Intermittent-demand forecasting:** Croston/SBA for intermittent SKUs.
- **Real inputs:** actual lead times and stock levels from the retailer.
- **The alert in practice:** pilot the zero-sales alert in CA_3 / FOODS_3, the pair with the
  highest estimated lost sales (about $68k).

The main limitations are: no stock data, an assumed lead time, a single test window, and US data only.
