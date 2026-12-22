# Market-Making Lab

Build a tradable fair value from real order book data, quote around it with
different market-making strategies, test them in simulated markets with
different structures, and check how far the simulation is from real trading.

> **Status:** Analysis, final test and dashboard done (day 10 of the plan). Next: write-up. See [Roadmap](#roadmap).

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

## Simulator and strategies

All simulation prices are in ticks, times in seconds.

**One step of the loop:** observe the book -> compute the fair value -> strategy
quotes -> market fills at the prices of time *t* -> price moves to *t + dt* ->
inventory is marked to the new mid. A test rewrites all future prices and checks
that nothing before that moment changes.

**Market A (random flow).** A hidden price *S* follows a Gaussian random walk. The
visible book is the pair of ticks around *S*, and the queue sizes reveal where *S*
lies between them, so the microprice is the correct fair value by construction.
A quote at distance *d* from *S* is filled at Poisson rate `A * exp(-k * d)`,
independently of the next price move: there is **no adverse selection**.
Running the regression from the real data on this simulated book gives beta = 1
(tested), as for LINKUSDT at 1 s.

**Strategies.**

| | bid / ask before rounding |
|---|---|
| Naive | `fair value -/+ h` |
| Avellaneda-Stoikov | `r -/+ s/2` with `r = fv - q*gamma*sigma^2*tau` and `s = gamma*sigma^2*tau + (2/gamma)*ln(1 + gamma/k)` |

Both round away from the fair value to whole ticks, are post-only and stop quoting
the side that would exceed the inventory limit. The naive strategy gets the same half
spread that Avellaneda-Stoikov has at zero inventory, so they differ only in how
they react to inventory. Unlike the paper, the risk horizon `tau` is constant.

**Accounting.** `equity = cash + inventory * mid`, and the same number split by
source: spread income + inventory PnL - fees (exact identity, tested).

![one simulated hour](reports/figures/simulation_example_A.png)

This is **one random path, not evidence**: it only illustrates that
Avellaneda-Stoikov keeps the inventory near zero, which gives a much smoother
equity curve.

**Simplifications:** `A` and `k` are assumed, not yet estimated; fees are zero; a
quote gets at most one fill per side and second; no queue position; constant
volatility without jumps. The PnL level is therefore not realistic.

## Markets with different structures

Each scenario changes **one** thing against market A (`configs/simulation.toml`,
fixed before looking at results). The hidden price path is the same for the same
seed in A, B and C2.

| Market | Change |
|---|---|
| A | random flow only |
| B | 30 % of arriving orders are informed: they know the price in 5 s and trade only if it pays |
| C1 | twice the volatility |
| C2 | a tick four times as coarse (same economics, coarser price grid) |

**Markout** = `sign * (mid(t + h) - fill price)`: what a fill is worth h seconds later.

![markouts](reports/figures/markouts.png)

100 runs of one hour per market, values in base ticks, ± one standard error
([full table](reports/market_comparison.md)):

| Market | PnL naive | PnL Avellaneda-Stoikov | sd per run (naive / AS) |
|---|---|---|---|
| A | 1089 ± 73 | 972 ± 7 | 727 / 73 |
| B | 523 ± 70 | 508 ± 7 | 697 / 71 |
| C1 | 716 ± 105 | 611 ± 8 | 1054 / 79 |
| C2 | 593 ± 54 | 523 ± 8 | 544 / 76 |

- **Informed traders cost about half of the profit, for both strategies.** The spread
  earned at the moment of the fill is unchanged, but the markout falls from 1.7 (AS: 1.5) to
  0.7 ticks within exactly the 5 s the informed traders can look ahead.
- **Avellaneda-Stoikov cuts risk, not costs:** the PnL varies 7-13 times less between runs
  in every market. Whether the means differ cannot be judged by eye from 100 runs;
  see [Statistical evaluation](#statistical-evaluation).
- **A coarse tick costs profit** because quotes can only be rounded outwards: fewer fills.
- **Measurement trap:** in C2 the AS markout also drops slightly, without any informed trader.
  Checked against the hidden price: the price does not move against us (0.00 ± 0.02 ticks);
  with a coarse tick the *mid* is simply an inaccurate reference at the moment of the fill.

**Simplifications:** the informed share and horizon are assumed; informed traders ignore
each other and do not move the price; both strategies know the true volatility.

## Statistical evaluation

1000 runs per market, both strategies on the same price paths. Fixed before running:
fresh seeds (the hypotheses came from the earlier runs, so testing on those would be
data snooping), 8 two-sided paired t-tests, Holm correction, bootstrap intervals as a
cross-check. [Full report](reports/strategy_evaluation.md).

![difference](reports/figures/pnl_difference.png)

| Market | PnL: AS - naive [95 % CI] | p (Holm) | mean max drawdown naive / AS | losing runs naive / AS |
|---|---|---|---|---|
| A: random flow | -25 [-65, 16] | 0.47 | 550 / 17 | 6.5 % / 0 % |
| **B: informed traders** | **+68 [26, 109]** | **0.006** | 696 / 30 | 23.9 % / 0 % |
| C1: high volatility | -54 [-124, 15] | 0.38 | 1129 / 18 | 24.6 % / 0 % |
| C2: coarse tick | -8 [-42, 26] | 0.65 | 515 / 26 | 14.4 % / 0 % |

![distributions](reports/figures/distributions.png)

- **Risk: Avellaneda-Stoikov is far better in every market** (drawdowns 20-60 times
  smaller, all p < 1e-200). It holds less than 1 unit on average, naive 7-9.
- **Mean PnL: no detectable difference in A, C1 and C2.** That is not proof of equality;
  the intervals show what remains possible. Theory agrees: without drift or informed
  traders, inventory costs nothing on average, it only adds risk.
- **Mean PnL: Avellaneda-Stoikov is better against informed traders.** After 5 s a fill
  is worth the same for both (0.74 ticks), but Avellaneda-Stoikov gets more fills.
  Naive's higher margin per fill (1.71 vs 1.44 ticks in A) is gone in B. One reason:
  after a fill it moves its quotes away, so informed traders hit it less often
  repeatedly. It still loses about half of its PnL compared with market A.
- **Common random numbers barely help here** (correlation of the PnLs 0.07-0.17): naive's
  PnL is dominated by its own random inventory, which Avellaneda-Stoikov does not share.
- **Test assumptions:** runs are independent (different seeds); the mean of 1000 differences
  is close to normal (t and bootstrap intervals agree). A test checks that the t-test
  gives about 5 % false alarms on skewed data without any effect.
- **Significant in the simulation means better in this model**, not in the real market. Zero
  losing hours is a sign of how friendly the model is: no fees, no queue, no jumps.

## Experiments

Expectations were written down first. Parameters were chosen on one set of seeds and
confirmed on another, because the best of many noisy results looks better than it is.
[Full report](reports/experiments.md).

![spread](reports/figures/exp_spread.png)

| Expectation | Result |
|---|---|
| H1: the best spread is wider with informed traders | **Not confirmed.** With the microprice, a half spread of 1.0 is best in both markets (grid 0.25-0.5). Tight quotes are punished harder in B, but the optimum does not visibly move. |
| H2: risk aversion lowers risk, and costs profit only at high values | **Confirmed.** In A, going from gamma 0.0005 to 0.005 cuts the PnL sd from 240 to 93 for about 2 % less PnL. In B even gamma = 0.02 costs nothing measurable. |
| H3: PnL falls with the informed share and turns negative | **Confirmed.** Break-even is at about 60 % informed orders, for both strategies. |
| H4: the microprice beats the mid, each at its own best spread | **Confirmed, but small:** +18 ± 3 (A) and +16 ± 3 (B) ticks per hour, 2-3 %. |

- **The Avellaneda-Stoikov spread formula is too wide on a tick grid.** It gives 1.30, but
  1.0 earns 53 ± 3 more in A. The formula knows nothing about rounding, and rounding outwards
  adds about half a tick per side on average. In B the gain is not significant (6 ± 3).

![informed share](reports/figures/exp_informed.png)

## Answer so far: which strategy works in which market, and why?

| Market | Better choice | Why |
|---|---|---|
| A: random flow | Avellaneda-Stoikov for risk, no detectable difference in mean PnL | inventory is free on average, it only adds risk |
| B: informed traders | Avellaneda-Stoikov for both | the margin advantage of naive disappears, and quotes move away after a fill |
| C1: high volatility | Avellaneda-Stoikov for risk | inventory risk grows with sigma; naive loses money in 25 % of the hours |
| C2: coarse tick | Avellaneda-Stoikov for risk | rounding limits both; about half the PnL of A |

This holds **inside the model**. Fees, queue position, latency and price jumps are missing.
They are the subject of the backtest on real data.

## Backtest on real data

Both strategies, unchanged, on three recorded days of LINKUSDT. Our orders were never really in the
market, so the fills must be modelled ([full report](reports/backtest.md)):

- **Queue position:** a new order waits behind everything displayed at its price and is filled only
  after that volume has traded, or when the price moves through it.
- **Latency:** orders and cancellations arrive 50 ms later. Until then the old order can be filled.
- **Cancellations** of others are assumed to be behind us (pessimistic); alternatives are tested.

**Result: both strategies lose money, even before fees.** The simulated profit does not survive.

![markouts](reports/figures/backtest_markouts.png)

- **Why: adverse selection.** With the widest quotes a fill earns about 1 tick against the current mid,
  but 0.1 seconds later it is worth about -1 tick. A resting order is often filled *because* the price
  is moving through it.
- **It is not only our fill model.** The passive side of all recorded trades, measured without any
  model, also loses 0.6 to 1.1 ticks after one second. Our result is worse (about -1.4). A likely
  reason: an order at the back of the queue misses many harmless trades.
- **The tested assumptions change the size, not the sign.** Zero latency makes no visible difference.
  Always being first in the queue improves the PnL per fill from -1.57 to -1.17 ticks.
- **Avellaneda-Stoikov still controls risk, but not the loss.** Hourly PnL sd 521 vs. 1129 for naive;
  the difference in mean PnL is not significant (-110 ± 126). Inventory control cannot repair fills
  that lose on average.
- **Fees make it worse.** Break-even would need a rebate of about 1.2 bps per fill; regular users
  pay a maker fee of 2 bps ([Binance example rate](https://www.binance.com/support/faq/360033544231)).

Limits: three days, one symbol, top of book only, quotes updated about every 26 ms, no market
impact. A fourth day was kept untouched for the final test below.

## Simulation versus reality

Why did the simulation promise a profit? The simulator was fitted to the two train days by maximum
likelihood, then the same strategies ran in every market ([full report](reports/sim_vs_reality.md)).

![fill probability](reports/figures/fill_probability.png)

**We are filled when we do not want to be.** If the fair value moves through our quote within a second,
the order is filled in 90-99 % of the cases. If not, in 0.4-5 %. 83 % of all probe fills happened in
a second in which the price moved through the quote.

| Avellaneda-Stoikov, train days | PnL per fill (ticks) | fills / h |
|---|---|---|
| Simulation, original market A | +1.45 | 667 |
| Simulation, original market B (30 % informed) | +0.74 | 686 |
| Calibrated A: fitted fill rate and volatility, no adverse selection | +1.46 | 543 |
| Calibrated B: with adverse selection | -0.56 | 989 |
| Calibrated B on the recorded price path | -1.36 | 518 |
| **Real data (backtest)** | **-1.58** | **518** |

1. **Better parameters alone do not help.** Calibrated A still promises a profit.
2. **Adverse selection flips the sign.** My assumption of 30 % informed orders with a 5 second horizon
   was far too harmless; the data prefer about 98 % and 1 second. This is an *effective* number: an order
   in the way of a moving price is filled mechanically, whoever trades.
3. **The price process explains most of the rest.** The real price stands still in more than half of all
   seconds and then jumps; a random walk moves all the time. With the recorded prices the simulator
   gets close on the train days. On the validation day a clear gap remains (-0.69 vs. -1.53).

4. **The calibrated simulator is still wrong for wide quotes.** With a half spread of 3 ticks it shows a small
   profit (+46 per hour), the backtest a loss (-240): wide quotes are filled by the jumps the random walk
   does not have. It must not be used to choose a spread.

### Final test on the untouched day

Parameters and six predictions were committed before 2026-12-01 was evaluated, once
([report](reports/final_test.md)). **Five of six were correct:**

- Correct: both strategies lose before fees (-372 and -301 ticks per hour); fills lose about 1 tick within a
  second; Avellaneda-Stoikov has the smaller risk (sd 297 vs. 849); the average passive order loses, too;
  the calibrated simulator has the right sign but underestimates the loss.
- **Wrong:** the PnL per fill of Avellaneda-Stoikov was -1.16 ticks, just outside the predicted range
  of -1.9 to -1.2. Three days were not enough to know how much this number varies.

**Conclusion:** inventory control reduces risk, in the simulation and in reality. It does not create an
edge. A strategy like this one would need fewer toxic fills (better short-term signals, faster cancels,
queue priority) or a maker rebate.

## Dashboard

```bash
streamlit run app/dashboard.py    # from the project folder
```

Choose the market, risk aversion, spread, share of informed traders and seed, and compare both strategies
on the same simulated hour or over many hours with a paired test. It uses the same code as the reports
(tested for equal numbers) and needs no market data download.

![dashboard](reports/figures/dashboard.jpg)

## Reproduce

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; on Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

python scripts/download_data.py   # ~250 MB into data/raw/
python scripts/build_dataset.py   # clean -> data/processed/*.parquet
python scripts/data_report.py     # -> reports/data_report.md + figures
python scripts/fit_fair_value.py  # -> reports/fair_value_report.md, fair_value_params.json + figures
python scripts/run_simulation.py  # -> one example run + figure (--scenario A, B, C1, C2)
python scripts/compare_markets.py # -> reports/market_comparison.md + figure
python scripts/evaluate_strategies.py  # -> reports/strategy_evaluation.md + figures (several minutes, then cached)
python scripts/run_experiments.py      # -> reports/experiments.md + figures (several minutes, then cached)
python scripts/run_backtest.py         # -> reports/backtest.md + figures (about 2 minutes)
python scripts/compare_reality.py      # -> reports/sim_vs_reality.md, calibration.json + figures (about 2 minutes)
python scripts/final_test.py           # refuses to run while reports/final_test.md exists
streamlit run app/dashboard.py         # interactive dashboard
pytest
```

## Project structure

```
configs/          data selection and split, simulation parameters
app/              Streamlit dashboard
scripts/          command-line entry points (download, build, report)
src/mmlab/        the library
  config.py       typed loading of configs/data.toml
  data/           download, loader, cleaning, descriptive stats, features and labels
  fairvalue/      OLS with Newey-West SE, mid/microprice/regression models, OOS metrics
  types.py        MarketState, Quote, Fill
  markets/        simulated markets (random flow, informed flow)
  scenarios.py    builds markets A, B, C1, C2 and matching strategies from the config
  strategies/     naive and Avellaneda-Stoikov quoting
  engine/         ledger (PnL accounting) and simulation loop
  backtest/       queue-position fill model, replay of recorded days, calibration
  analysis/       markouts, metrics, Monte Carlo runner, hypothesis tests
  dashboard.py    calculations behind the dashboard
  plots.py        shared figure style
tests/            pytest suite
reports/          generated report and figures (committed)
```

## Roadmap

- [x] **Day 1**: data download, cleaning, Parquet storage, data report
- [x] **Day 2**: fair value: mid, microprice, imbalance regression (out-of-sample)
- [x] **Day 3**: simulator core: ledger, strategy interface, naive and Avellaneda-Stoikov, market A
- [x] **Day 4**: markets B (informed flow) and C (volatility / tick size), common random numbers
- [x] **Day 5**: Monte Carlo, metrics, paired t-test and bootstrap
- [x] **Day 6**: experiments and interpretation
- [x] **Day 8**: backtest on real data with a queue-position fill model
- [x] **Day 9**: calibration, simulation vs. reality, final run on the untouched test day
- [x] **Day 10**: Streamlit dashboard
- [ ] Day 11: write-up
