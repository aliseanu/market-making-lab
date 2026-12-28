# Changelog

## [v1.1] - 2026-12-28

### Added
- Live dashboard on Streamlit Community Cloud: <https://market-making-lab.streamlit.app>.

### Changed
- Main figure: plain labels, backtest rows highlighted. Numbers unchanged.
- Dashboard: "local only" moved from the config file to the start command, because hosting needs an open address.

## [v1.0] - 2026-12-24

### Added
- Backtest with the regression fair value and with fitted volatility and fill decay.
- MIT license, CI workflow, references and architecture diagram.

### Changed
- README restructured.

## [day-11] - 2026-12-23

### Changed
- README rewritten: question, results and limits first. Details moved to `docs/methodology.md`.
- README: section on how results were verified.

### Fixed
- Documentation said the strategies use the regression fair value; they use the microprice.

## [day-10] - 2026-12-23

### Added
- `app/dashboard.py`: interactive comparison of both strategies in all markets, including the calibrated one.
- Report section on wide quotes, where the calibrated simulator is too optimistic.
- Tests: dashboard numbers equal the report code; the app runs for every market.

## [day-09] - 2026-12-22

### Added
- `mmlab.backtest.calibration`: maximum-likelihood fit of the simulator's fill formula to probe orders.
- `scripts/compare_reality.py`: same strategies in original and calibrated markets, on recorded
  price paths, and in the backtest.
- `scripts/final_test.py`: predictions committed first, then one run on the test day (5 of 6 correct).

## [day-08] - 2026-12-22

### Added
- `mmlab.backtest`: queue-position fill model and event-driven backtest with order latency.
- `scripts/run_backtest.py`: half spreads, sensitivity to the fill assumptions, fees, and a check of
  the markouts that needs no fill model.
- Tests: queue rules by hand, latency, post-only, accounting, no look-ahead.

## [day-06] - 2026-12-22

### Added
- `scripts/run_experiments.py`: sweeps over half spread, fair value, risk aversion and informed
  share, with confirmation on separate seeds.
- Optional config settings `half_spread` and `fair_value`; average quoted width per run.
- README: summary of which strategy works in which market, and why.

### Changed
- Simulator about 40 % faster (NamedTuples, precomputed constants); results are bit-identical.

## [day-05] - 2026-12-22

### Added
- Metrics: standard error, Sharpe ratio (per simulated hour, not annualised), max drawdown.
- Paired t-test, percentile bootstrap and Holm correction (`mmlab.analysis.hypothesis`).
- Parallel Monte Carlo runner shared by all evaluation scripts; cached raw results.
- `scripts/evaluate_strategies.py`: 1000 paired runs per market on fresh seeds, report and figures.
- Tests: t-test against scipy, false-alarm rate on skewed data, Holm and metrics by hand.

### Changed
- README: corrected the day-4 statement that inventory control does not help against informed
  traders. With 1000 runs, Avellaneda-Stoikov earns significantly more in market B.

## [day-04] - 2026-12-22

### Added
- Market B (informed flow): a share of the orders knows the future price and trades only if it pays.
- Scenarios A, B, C1 (high volatility), C2 (coarse tick) built from `configs/simulation.toml`,
  with all results converted to base ticks.
- Markout analysis and `scripts/compare_markets.py` (parallel runs over many seeds).
- Tests: B without informed traders equals A, informed traders never lose at their horizon,
  adverse selection only in B, identical price paths across scenarios, tick rescaling.

### Changed
- `scripts/run_simulation.py` takes `--scenario`; the example figure carries the scenario name.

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
