# Market-Making Lab

Build a tradable fair value from real order book data, quote around it with
different market-making strategies, test them in simulated markets with
different structures, and check how far the simulation is from real trading.

> **Status:** Day 2 of the plan: data pipeline and fair value model done. See [Roadmap](#roadmap).

## Motivation

A market maker continuously quotes a bid and an ask and earns the spread, but
carries inventory risk and loses to better-informed traders (adverse selection).
This project asks:

1. Does the order book (queue imbalance) predict short-term price moves,
   and does a better fair value improve quoting?
2. Which quoting strategy (fixed spread vs. Avellaneda-Stoikov) works in which
   market structure, and why?
3. How much of a simulated edge survives an honest fill model on real data?

## Data

| | |
|---|---|
| Source | [Tardis.dev](https://tardis.dev) public datasets (CSV), free for the first day of each month, no API key |
| Exchange | Binance USDⓈ-M futures (`binance-futures`) |
| Symbols | `BTCUSDT` (very liquid), `LINKUSDT` (less liquid) |
| Days | 2026-09-01, 2026-10-01, 2026-11-01, 2026-12-01 |
| Types | `quotes` (best bid/ask price and size), `trades` (price, size, aggressor side) |
| Split (fixed in advance) | train: Sep + Oct, validation: Nov, test: Dec (used once, at the end) |

Raw and processed data are **not** in this repository. Rebuild them with the
scripts below. Usage is subject to the data provider's terms; see
[Tardis.dev](https://tardis.dev) before redistributing any data.

**Cleaning** (`src/mmlab/data/cleaning.py`) removes only clearly invalid rows
and logs how many each rule removed: outside the UTC day, missing values,
non-positive prices or sizes, crossed or locked books (`bid >= ask`), spreads
wider than 1 % of the mid, exact duplicates (quotes) and repeated trade ids
(trades). Nothing is filled in or interpolated; gaps are reported, not filled.
Prices are also stored as integer ticks; the tick size is inferred from the data
and checked so that every price lies on the tick grid.

See the full **[data report](reports/data_report.md)**: spread distribution,
activity over the day, gaps, latency and the cleaning log.

### First findings

![spread share](reports/figures/spread_share.png)

- **The spread sits at its minimum.** It is exactly one tick 99.7-100 % of the time,
  for BTCUSDT *and* for the less liquid LINKUSDT. The expectation that LINK would
  show a varying spread was wrong. A quote is therefore either *at* the best price
  or behind it; there is no room to "optimise the spread" inside the book, and
  **queue position** and **adverse selection** decide fills and profit.
- **But the two books are very different (found on day 2):** LINK is a *large-tick*
  asset (the mid moves 1-2 ticks at a time, ~1 tick per second), BTC a *small-tick*
  asset (one tick is 0.013 bp; the mid moves ~20 ticks per second, in jumps with a
  median size of ~20-50 ticks). For BTC the tick is not what limits price moves.
- **Data quality is high:** at most one row per file removed (a quote stamped just
  before midnight), no crossed books, no out-of-order timestamps, one 7 s gap in
  LINK on 2026-09-01. Median latency exchange -> recorder is about 2 ms.
  Quote updates arrive in steps of about 26 ms (a conflated feed), so not every
  change of the queue is visible. This limits the fill model on real data.
- **Intraday pattern:** activity peaks around 13:30-16:00 UTC (US market open).

## Fair value model

Question: does the order book imbalance predict the next seconds' price move,
and is the microprice a better fair value than the mid?

**Setup.** The book is sampled once per second. For every second *t*:

- imbalance `I = Q_bid / (Q_bid + Q_ask)` from the best bid/ask sizes,
- feature `x = microprice - mid = (I - 0.5) * spread` (in ticks),
- label `y = mid(t + h) - mid(t)` (in ticks) for h = 1, 5, 10 s,
- model `y = alpha + beta * x + error`, fitted by OLS on the **train days only**,
  evaluated on the **validation day only**. The test day is not touched.

This parameterisation makes the three fair values nested: the **mid** is
`beta = 0`, the **microprice** is `alpha = 0, beta = 1`, and the **regression**
estimates beta from data. Features use only quotes with timestamp <= t (checked
by a test that rewrites the future and asserts the features do not change);
labels never cross midnight into another split.

**Inference.** With h > 1 s the labels overlap (y_5s at t and t+1 share 4 s of
price path), and BTC's errors have very unequal variance. Classic OLS standard
errors are far too small in both cases. The project uses **Newey-West**
standard errors (implemented by hand, validated in a Monte Carlo test where the
true sampling error is known) and cross-checks them by refitting on
non-overlapping samples with White standard errors.

![beta by horizon](reports/figures/beta_by_horizon.png)

| | BTCUSDT | LINKUSDT |
|---|---|---|
| beta at 1 s / 5 s / 10 s | 14 / 27 / 29 (95 % CI ~ ±11 to ±26) | **1.02** / 1.93 / 2.16 (CI ±0.03 to ±0.14) |
| OOS R² vs mid, microprice (5 s) | +0.2 % | +3.4 % |
| OOS R² vs mid, regression (5 s) | **+4.0 %** | **+3.8 %** |
| direction hit rate (1 s, where price moved) | 88 % | 75 % |
| sd of mid change in 1 s | 20 ticks | 1 tick |

Full tables: [fair value report](reports/fair_value_report.md).

**Findings.**

- **LINK (large tick): the microprice is almost exactly right at 1 s.**
  beta = 1.02 with CI [0.99, 1.04], so the data cannot reject "fair value =
  microprice". Over 5-10 s beta grows to about 2: the imbalance is persistent,
  so the microprice *under*-states the move over longer horizons.
- **BTC (small tick): the imbalance predicts the direction very well, but not the
  size.** When the price moves within 1 s, the sign of the imbalance is right 88 %
  of the time. But x can only move the fair value by ±0.5 tick, while the typical
  move is ~20 ticks, so the microprice barely helps (OOS R² +0.2 %), and the
  fitted beta is large and imprecise: 20 observations out of 173,000 carry 30 % of
  the covariance, and beta changes from 27 to 69 when only every 5th second is used.
- **Calibration** (below): LINK lies close to the diagonal. For BTC the
  realised moves in the extreme bins are larger than the linear model predicts:
  when one queue is almost empty, the price tends to jump, a non-linear effect.
- **Out-of-sample R² of 2-4 % is small but not useless:** a market maker quotes
  thousands of times per day; a small edge in where to center the quotes
  compounds. Whether it pays after adverse selection is the question of days 5-9.
- **Consequence for the next days:** the strategies use the regression fair value;
  for the simulator, LINK's numbers (beta ~ 1 at 1 s, 1 tick per second) are the
  realistic large-tick setting, BTC's the small-tick, jump-driven setting.

![calibration](reports/figures/calibration.png)

## Reproduce

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; on Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

python scripts/download_data.py   # ~250 MB into data/raw/
python scripts/build_dataset.py   # clean -> data/processed/*.parquet
python scripts/data_report.py     # -> reports/data_report.md + figures
python scripts/fit_fair_value.py  # -> reports/fair_value_report.md, fair_value_params.json + figures
pytest
```

## Project structure

```
configs/          data selection and train/validation/test split
scripts/          command-line entry points (download, build, report)
src/mmlab/        the library
  config.py       typed loading of configs/data.toml
  data/           download, loader, cleaning, descriptive stats, features and labels
  fairvalue/      OLS with Newey-West SE, mid/microprice/regression models, OOS metrics
  plots.py        shared figure style
tests/            pytest suite
reports/          generated report and figures (committed)
```

## Roadmap

- [x] **Day 1**: data download, cleaning, Parquet storage, data report
- [x] **Day 2**: fair value: mid, microprice, imbalance regression (out-of-sample)
- [ ] Day 3: simulator core: ledger, strategy interface, naive and Avellaneda-Stoikov, market A
- [ ] Day 4: markets B (informed flow) and C (volatility / tick size), common random numbers
- [ ] Day 5: Monte Carlo, metrics, paired t-test and bootstrap
- [ ] Day 6: experiments and interpretation
- [ ] Days 8-9: backtest on real data with a queue-position fill model; simulation vs. reality
- [ ] Day 10: Streamlit dashboard
- [ ] Day 11: write-up
