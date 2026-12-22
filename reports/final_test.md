# Final test (2026-12-01)

Generated once by `scripts/final_test.py`. LINKUSDT, before fees. Parameters and predictions were fixed and committed
before this run. The day had only appeared in the data-quality report before.

| prediction                                 | result (naive / AS)                         | correct   |
|:-------------------------------------------|:--------------------------------------------|:----------|
| P1 both lose before fees                   | PnL per hour -372 / -301                    | yes       |
| P2 AS PnL per fill in [-1.9, -1.2]         | -1.16                                       | **no**    |
| P3 markout after 1 s in [-1.8, -1.0]       | -1.03 / -1.05                               | yes       |
| P4 AS has the smaller sd                   | 849 / 297                                   | yes       |
| P5 passive side of all trades loses in 1 s | -0.63                                       | yes       |
| P6 simulator: right sign, loss too small   | real -1.78 / -1.16, predicted -0.43 / -0.56 | yes       |

| strategy           | source                                 |   fills / h |   PnL per fill (ticks) | PnL / h ± SE   |   sd of hourly PnL | markout 0 / 1 s / 10 s   |   mean abs. inventory |
|:-------------------|:---------------------------------------|------------:|-----------------------:|:---------------|-------------------:|:-------------------------|----------------------:|
| naive              | prediction: calibrated B (frozen)      |         867 |                  -0.43 | -373 ± 59      |               1077 | +1.70 / -0.55 / -0.46    |                  10   |
| naive              | calibrated B on the prices of this day |         266 |                  -0.55 | -147 ± 92      |                900 | +1.75 / -0.14 / -0.33    |                  12.6 |
| naive              | REAL                                   |         210 |                  -1.78 | -372 ± 173     |                849 | +0.82 / -1.03 / -1.10    |                  13.7 |
| avellaneda-stoikov | prediction: calibrated B (frozen)      |         989 |                  -0.56 | -549 ± 5       |                 85 | +1.44 / -0.63 / -0.55    |                   0.7 |
| avellaneda-stoikov | calibrated B on the prices of this day |         321 |                  -0.48 | -153 ± 32      |                317 | +1.50 / -0.26 / -0.49    |                   0.7 |
| avellaneda-stoikov | REAL                                   |         261 |                  -1.16 | -301 ± 61      |                297 | +0.76 / -1.05 / -1.15    |                   0.6 |

One day is one draw of market conditions. This confirms or contradicts the pattern of the other days, it does not measure
long-run profitability.
