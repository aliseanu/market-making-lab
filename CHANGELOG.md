# Changelog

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
