# Market-Making Lab

Build a tradable fair value from real order book data, quote around it with
different market-making strategies, test them in simulated markets with
different structures, and check how far the simulation is from real trading.

> **Status:** Day 1 of the plan: data pipeline and data report. See [Roadmap](#roadmap).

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

- **Both books are tick-constrained.** The spread is exactly one tick 99.7-100 % of
  the time, for BTCUSDT *and* for the less liquid LINKUSDT. The expectation that
  LINK would show a varying spread was wrong.
- **Consequence for market making:** on these books a quote is either *at* the best
  price or behind it; there is no room to "optimise the spread" inside the book.
  What decides fills and profit is **queue position** and **adverse selection**.
  This shapes the rest of the project: the fill model (queue position) and the
  simulated market with a coarse tick become central.
- **Data quality is high:** at most one row per file removed (a quote stamped just
  before midnight), no crossed books, no out-of-order timestamps, one 7 s gap in
  LINK on 2026-09-01. Median latency exchange -> recorder is about 2 ms.
- **Intraday pattern:** activity peaks around 13:30-16:00 UTC (US market open).

## Reproduce

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; on Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

python scripts/download_data.py   # ~250 MB into data/raw/
python scripts/build_dataset.py   # clean -> data/processed/*.parquet
python scripts/data_report.py     # -> reports/data_report.md + figures
pytest
```

## Project structure

```
configs/          data selection and train/validation/test split
scripts/          command-line entry points (download, build, report)
src/mmlab/        the library
  config.py       typed loading of configs/data.toml
  data/           download, loader, cleaning, descriptive stats
tests/            pytest suite
reports/          generated report and figures (committed)
```

## Roadmap

- [x] **Day 1**: data download, cleaning, Parquet storage, data report
- [ ] Day 2: fair value: mid, microprice, imbalance regression (out-of-sample)
- [ ] Day 3: simulator core: ledger, strategy interface, naive and Avellaneda-Stoikov, market A
- [ ] Day 4: markets B (informed flow) and C (volatility / tick size), common random numbers
- [ ] Day 5: Monte Carlo, metrics, paired t-test and bootstrap
- [ ] Day 6: experiments and interpretation
- [ ] Days 8-9: backtest on real data with a queue-position fill model; simulation vs. reality
- [ ] Day 10: Streamlit dashboard
- [ ] Day 11: write-up
