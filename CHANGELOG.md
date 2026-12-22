# Changelog

## [day-03] - 2026-12-22

### Added
- `Ledger`: cash, inventory, fees and an exact PnL split into spread income and inventory PnL.
- Interfaces for markets and strategies; naive and Avellaneda-Stoikov market makers.
- Market A (random flow) with separate random streams for prices and fills, so strategies
  can be compared on identical paths.
- Simulation loop with post-only quotes; `scripts/run_simulation.py` and `configs/simulation.toml`.
- Tests: hand-computed ledger example, PnL recomputed from fills, fill rate against the formula,
  no adverse selection in market A, no look-ahead in the loop, seeds, common random numbers.

## [day-02] - 2026-12-22

### Added
- Features and labels on a 1-second grid (`mmlab.data.features`): imbalance, microprice - mid,
  future mid changes for 1/5/10 s; as-of logic that only uses quotes with timestamp <= t;
  labels never cross midnight.
- Hand-written OLS with classic and Newey-West standard errors (`mmlab.fairvalue.regression`).
- Fair-value models behind one interface: mid, microprice, linear imbalance regression.
- Out-of-sample metrics: R² against the mid (zero-change) forecast, hit rate, calibration table.
- `scripts/fit_fair_value.py`: fit on train days, evaluate on the validation day, report,
  fitted parameters (`reports/fair_value_params.json`) and two figures.
- Tests: look-ahead test that rewrites the future, labels at midnight, OLS against numpy,
  Monte Carlo check that Newey-West matches the true sampling error with overlapping labels.

### Changed
- Shared figure style moved to `mmlab.plots`.
- README: corrected the day-1 statement that both books are tick-constrained. Only LINK is a
  large-tick asset; BTC's price moves ~20 ticks per second.

## [day-01] - 2026-12-21

### Added
- Project skeleton (`pyproject.toml`, src layout, pytest).
- `configs/data.toml`: exchange, symbols, days and a train/validation/test split fixed in advance.
- Download of Tardis.dev daily CSV files (first day of each month) with skip-if-present and size check.
- Loader with fixed dtypes; cleaning of quotes and trades with a per-rule removal log;
  tick-size inference and integer tick prices; gap detection.
- Parquet pipeline (`scripts/build_dataset.py`) and data report (`scripts/data_report.py`)
  with time-weighted spread distribution and activity profile.
- Tests for download paths, loader, every cleaning rule, tick handling and statistics.
