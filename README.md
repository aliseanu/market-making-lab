# Market-Making Lab

**Does a textbook market maker survive real order book data?**

I test two quoting strategies, a fixed spread and Avellaneda-Stoikov, in simulated markets and then on
4.6 million recorded quotes and trades of a crypto future, with queue position and latency.
In the simulation both make money. On real data both lose, even before fees. This project
measures why.

![Simulation versus reality](reports/figures/sim_vs_reality.png)

## Key results

**1. Adverse selection turns the simulated profit into a loss.** The gap, taken apart one assumption at a time
(Avellaneda-Stoikov, before fees):

| Market | PnL per fill (ticks) |
|---|---|
| Simulation with assumed parameters | +1.45 |
| Fill rate and volatility fitted to real data | +1.46 |
| ... plus adverse selection fitted to real data | **-0.56** |
| ... plus the recorded price path instead of a random walk | -1.36 |
| Backtest on real data | **-1.58** |

These are the two days used for fitting. On the validation day the same order holds, but the last gap is
larger (-0.69 vs. -1.53).

**2. You are filled when you do not want to be.** If the price moves through a quote within one second, the order is filled in
90-99 % of the cases. If it does not, in 0.4-5 %. A cross-check without any fill model agrees: the
passive side of *all* recorded trades loses 0.6-1.1 ticks within a second.

**3. Inventory control reduces risk, but creates no edge.** On three real days Avellaneda-Stoikov halves the
standard deviation of hourly PnL (521 vs. 1129 ticks). The difference in mean PnL is not significant (-110 ± 126).

**4. The predictions were tested out of sample.** Six predictions were committed before the test day was evaluated, once.
[Five were correct](reports/final_test.md). The sixth missed its range: -1.16 ticks per fill instead of -1.9 to -1.2.

## How it works

| Step | What it does |
|---|---|
| **Fair value** | Mid, microprice and an order book imbalance regression, compared out of sample. For LINK the microprice is almost exactly right at 1 s: beta = 1.02, 95 % CI [0.99, 1.04]. |
| **Simulator** | Random flow, informed traders, high volatility, coarse tick. Same price paths for both strategies. |
| **Statistics** | 1000 paired runs per market, paired t-tests, bootstrap, Holm correction, separate seeds for exploring and confirming. |
| **Backtest** | Event-driven replay. An order waits behind the displayed queue; new orders and cancellations arrive 50 ms late. |
| **Calibration** | Maximum-likelihood fit of the simulator's fill model to probe orders, then the same strategies again. |

Details, formulas and all findings: **[methodology](docs/methodology.md)**. Generated reports:
[data](reports/data_report.md) · [fair value](reports/fair_value_report.md) ·
[strategy tests](reports/strategy_evaluation.md) · [experiments](reports/experiments.md) ·
[backtest](reports/backtest.md) · [simulation vs. reality](reports/sim_vs_reality.md) · [final test](reports/final_test.md)

## Which strategy works where?

| Market | Result (1000 simulated hours each, no fees) |
|---|---|
| Random flow | No detectable difference in mean PnL. Avellaneda-Stoikov has a 30 times smaller average drawdown. |
| Informed traders | Avellaneda-Stoikov earns more (+68 ticks per hour, 95 % CI [26, 109]): it moves its quotes away after a fill. |
| High volatility | No detectable difference in mean PnL. The naive strategy loses money in 25 % of the hours, Avellaneda-Stoikov in none. |
| Coarse tick | No detectable difference in mean PnL. Rounding to whole ticks limits both. |
| **Real data** | **Both lose. Avellaneda-Stoikov loses more steadily.** |

## Limits

- Four days and one traded symbol (LINKUSDT perpetual). This shows a mechanism, not long-run profitability.
- Fills are modelled, not observed: top-of-book data, updates about every 26 ms, no market impact.
- The calibrated simulator is still too optimistic for wide quotes: it shows a small profit where the
  backtest shows a loss, because its prices do not jump.
- Results are before fees. Break-even would need a maker rebate of about 1.2 bps.

**What I would try next:** cancel on short-term signals to avoid toxic fills, add jumps to the
simulator, use full-depth data for the queue model, and test more days and symbols.

## Dashboard

Change market, risk aversion, spread and seed, and compare both strategies on the same simulated hours.

![Dashboard](reports/figures/dashboard.jpg)

## Run it

Python 3.11 or newer. Dashboard and tests need no market data.

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; on Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

pytest                            # 122 tests
streamlit run app/dashboard.py
```

<details>
<summary>Rebuild all results from raw data</summary>

```bash
python scripts/download_data.py        # ~250 MB into data/raw/
python scripts/build_dataset.py        # clean -> data/processed/*.parquet
python scripts/data_report.py          # -> reports/data_report.md
python scripts/fit_fair_value.py       # -> reports/fair_value_report.md
python scripts/run_simulation.py       # one example run (--scenario A, B, C1, C2)
python scripts/compare_markets.py      # -> reports/market_comparison.md
python scripts/evaluate_strategies.py  # -> reports/strategy_evaluation.md (several minutes)
python scripts/run_experiments.py      # -> reports/experiments.md (several minutes)
python scripts/run_backtest.py         # -> reports/backtest.md (about 2 minutes)
python scripts/compare_reality.py      # -> reports/sim_vs_reality.md (about 2 minutes)
python scripts/final_test.py           # refuses to run while reports/final_test.md exists
```

</details>

**Data:** [Tardis.dev](https://tardis.dev) public datasets (Binance USDⓈ-M futures, first day of each month, no
API key). Market data is not part of this repository; the provider's terms apply.

```
src/mmlab/     data, fairvalue, markets, strategies, engine, backtest, analysis
scripts/       one script per report
app/           Streamlit dashboard
tests/         accounting identities, look-ahead checks, estimators with known answers
configs/       all parameters
reports/       generated reports and figures
docs/          methodology
```

## How results are checked

- **Known answers:** estimators must recover parameters from simulated data; rules are checked by hand calculation.
- **No look-ahead:** tests rewrite the future and require an unchanged past.
- **Accounting identities:** equity equals cash plus inventory value, and equals spread plus inventory PnL.
- **Plausibility:** the first backtest was wrong because 94 % of the decisions of one strategy ended in rejected orders.
  One fill per hour gave it away. The error was fixed and is now covered by a test.

*Educational project, not trading advice.*
