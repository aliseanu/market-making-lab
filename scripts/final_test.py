"""The one and only run on the test day.

Nothing is fitted or chosen here. Strategies, fill model and simulator parameters were fixed
before (reports/calibration.json, configs/backtest.toml), and so were these predictions,
written down after seeing the train and validation days:

  P1  both strategies lose money before fees
  P2  Avellaneda-Stoikov: PnL per fill between -1.9 and -1.2 ticks (other days: -1.63 to -1.49)
  P3  markout 1 s after a fill between -1.8 and -1.0 ticks for both strategies (other days: about -1.4)
  P4  Avellaneda-Stoikov has the smaller sd of hourly PnL
  P5  without any fill model: the passive side of all trades loses within 1 s
  P6  the calibrated simulator (market B, fitted on the train days) has the right sign,
      but its loss per fill is too small, for both strategies

The script refuses to run again once its report exists.

Usage:
    python scripts/final_test.py             # test day, writes reports/final_test.md
    python scripts/final_test.py --dry-run   # same code on the validation day, only prints
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from compare_reality import FIRST_SEED, REPLAY_SEEDS, format_row, load_backtest_config, real_day, simulate_day, summary
from mmlab.config import load_data_config
from run_backtest import AS, NAIVE, benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    report = Path("reports/final_test.md")
    if report.exists() and not args.dry_run:
        raise SystemExit(f"{report} exists: the test day has been used. A second look would not be a test any more.")

    bt = load_backtest_config()
    frozen = json.loads(Path("reports/calibration.json").read_text(encoding="utf-8"))
    (day,) = (str(d) for d in load_data_config("configs/data.toml").split["validation" if args.dry_run else "test"])

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        real = pool.map(real_day, [dict(symbol=bt["symbol"], lot_size=bt["lot_size"], latency_ms=bt["latency_ms"],
                                        interval_s=bt["interval_s"], queue_model=bt["queue_model"], fair_value="microprice",
                                        strategy=s, half_spread=frozen["half_spread"], date=day) for s in (NAIVE, AS)])
        replay_jobs = [(frozen["markets"]["calibrated B"], s, FIRST_SEED + i, (bt["symbol"], day))
                       for s in (NAIVE, AS) for i in range(REPLAY_SEEDS)]
        replays = list(pool.map(simulate_day, replay_jobs))
        passive = pool.submit(benchmark, bt["symbol"], day).result()
        real = {r["strategy"]: summary([r]) for r in real}
    replay = {s: summary([r for j, r in zip(replay_jobs, replays) if j[1] == s]) for s in (NAIVE, AS)}
    predicted = {s: {k: np.array(v) for k, v in frozen["prediction"][s].items()} for s in (NAIVE, AS)}

    both = (NAIVE, AS)
    show = lambda key: " / ".join(f"{real[s][key]:+.2f}" for s in both)
    checks = [
        ("P1 both lose before fees", "PnL per hour " + " / ".join(f"{real[s]['pnl_h']:.0f}" for s in both),
         all(real[s]["pnl_h"] < 0 for s in both)),
        ("P2 AS PnL per fill in [-1.9, -1.2]", f"{real[AS]['pnl_fill']:+.2f}", -1.9 <= real[AS]["pnl_fill"] <= -1.2),
        ("P3 markout after 1 s in [-1.8, -1.0]", " / ".join(f"{real[s]['markout'][1]:+.2f}" for s in both),
         all(-1.8 <= real[s]["markout"][1] <= -1.0 for s in both)),
        ("P4 AS has the smaller sd", " / ".join(f"{real[s]['sd']:.0f}" for s in both), real[AS]["sd"] < real[NAIVE]["sd"]),
        ("P5 passive side of all trades loses in 1 s", passive["after 1 s"], float(passive["after 1 s"]) < 0),
        ("P6 simulator: right sign, loss too small", f"real {show('pnl_fill')}, predicted "
         + " / ".join(f"{predicted[s]['pnl_fill']:+.2f}" for s in both),
         all(real[s]["pnl_fill"] < predicted[s]["pnl_fill"] < 0 for s in both)),
    ]
    check_table = pd.DataFrame([{"prediction": a, "result (naive / AS)": b, "correct": "yes" if c else "**no**"} for a, b, c in checks])
    rows = pd.DataFrame([{"strategy": s, "source": label} | format_row(data[s]) for s in both for label, data in (
        ("prediction: calibrated B (frozen)", predicted), ("calibrated B on the prices of this day", replay), ("REAL", real))])
    text = f"""# Final test ({day})

Generated once by `scripts/final_test.py`. {bt['symbol']}, before fees. Parameters and predictions were fixed and committed
before this run. The day had only appeared in the data-quality report before.

{check_table.to_markdown(index=False)}

{rows.to_markdown(index=False)}

One day is one draw of market conditions. This confirms or contradicts the pattern of the other days, it does not measure
long-run profitability.
"""
    if not args.dry_run:
        report.write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
