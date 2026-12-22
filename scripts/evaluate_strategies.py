"""Monte Carlo evaluation and hypothesis tests: Avellaneda-Stoikov vs naive.

Decided BEFORE running:
- Seeds start at 1000. Seeds 0-199 were used while building the simulator and
  suggested the hypotheses, so testing on them would be data snooping.
- 8 two-sided paired tests: mean PnL and mean max drawdown in each of 4 markets,
  Holm-corrected together.
- 1000 runs: enough to detect a PnL difference of 100 with ~80 % power in every
  market (sd of the difference: ~650 in A, ~1000 in C1).

The raw results are cached in data/simulation/ (not in git), so the report can be
rebuilt without simulating again. Use --rerun after changing any parameter.

Writes:
    reports/strategy_evaluation.md
    reports/figures/pnl_difference.png, reports/figures/distributions.png

Usage:
    python scripts/evaluate_strategies.py [--runs 1000] [--workers 6] [--rerun]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mmlab.analysis.hypothesis import holm, paired_test
from mmlab.analysis.metrics import standard_error
from mmlab.analysis.montecarlo import run_monte_carlo
from mmlab.plots import BLUE, INK, INK_SECONDARY, REFERENCE, SERIES, plt, style, title
from mmlab.scenarios import load_simulation_config

FIRST_SEED = 1000
NAIVE, AS = "naive", "avellaneda-stoikov"


def mean_se(values: pd.Series, digits: int = 0) -> str:
    return f"{values.mean():.{digits}f} ± {standard_error(values):.{digits}f}"


def interval(ci: tuple[float, float]) -> str:
    return f"[{ci[0]:.0f}, {ci[1]:.0f}]"


def load_or_run(cfg: dict, runs: int, workers: int, rerun: bool) -> pd.DataFrame:
    # The file name contains a fingerprint of the config: other parameters, other file.
    fingerprint = hashlib.sha256(json.dumps([cfg, runs, FIRST_SEED], sort_keys=True).encode()).hexdigest()[:10]
    cache = Path("data/simulation") / f"runs_{fingerprint}.parquet"
    if cache.exists() and not rerun:
        return pd.read_parquet(cache)
    df = run_monte_carlo(cfg, range(FIRST_SEED, FIRST_SEED + runs), workers)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--config", default="configs/simulation.toml")
    parser.add_argument("--out", default="reports")
    args = parser.parse_args()

    cfg = load_simulation_config(args.config)
    df = load_or_run(cfg, args.runs, args.workers, args.rerun)
    labels = df.drop_duplicates("scenario").set_index("scenario")["label"]

    metric_rows, tests = [], []
    for key, label in labels.items():
        sub = df[df["scenario"] == key]
        wide = sub.pivot(index="seed", columns="strategy", values=["pnl", "max_drawdown"])  # aligned by seed
        for name in (NAIVE, AS):
            g = sub[sub["strategy"] == name]
            metric_rows.append({
                "market": label, "strategy": name, "PnL ± SE": mean_se(g["pnl"]),
                "PnL sd": f"{g['pnl'].std(ddof=1):.0f}", "losing runs": f"{np.mean(g['pnl'] < 0):.1%}",
                "Sharpe (1 h) ± SE": mean_se(g["sharpe"], 2),
                "mean / sd across runs": f"{g['pnl'].mean() / g['pnl'].std(ddof=1):.2f}",
                "max drawdown: mean": f"{g['max_drawdown'].mean():.0f}",
                "95 % quantile": f"{g['max_drawdown'].quantile(0.95):.0f}",
                "mean abs. inventory": f"{g['mean_abs_q'].mean():.1f}",
            })
        for metric, text in (("pnl", "PnL"), ("max_drawdown", "max drawdown")):
            a, b = wide[metric][NAIVE], wide[metric][AS]
            tests.append({"key": key, "market": label, "metric": text, "result": paired_test(a, b),
                          "corr": np.corrcoef(a, b)[0, 1], "se_unpaired": np.hypot(standard_error(a), standard_error(b))})
    for test, p in zip(tests, holm([t["result"].p_value for t in tests])):
        test["p_holm"] = p
    tests.sort(key=lambda t: t["metric"] != "PnL")   # PnL tests first, order of markets kept

    metrics = pd.DataFrame(metric_rows)
    test_table = pd.DataFrame([{
        "metric": t["metric"], "market": t["market"], "AS - naive ± SE": f"{t['result'].mean_diff:.0f} ± {t['result'].se:.0f}",
        "95 % CI (t)": interval(t["result"].ci_t), "95 % CI (bootstrap)": interval(t["result"].ci_bootstrap),
        "t": f"{t['result'].t:.1f}", "p": f"{t['result'].p_value:.2g}", "p (Holm)": f"{t['p_holm']:.2g}",
        "significant at 5 %": "yes" if t["p_holm"] < 0.05 else "no",
        "corr(AS, naive)": f"{t['corr']:.2f}", "SE if unpaired": f"{t['se_unpaired']:.0f}",
    } for t in tests])

    # ---- Figure 1: PnL difference with 95 % interval
    pnl_tests = [t for t in tests if t["metric"] == "PnL"][::-1]
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    for y, t in enumerate(pnl_tests):
        r = t["result"]
        ax.plot(r.ci_t, [y, y], color=BLUE, linewidth=2)
        ax.plot(r.mean_diff, y, "o", color=BLUE, markersize=8)
        ax.annotate(f"{r.mean_diff:.0f}", (r.mean_diff, y), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=8, color=INK)
    ax.axvline(0, color=REFERENCE, linewidth=1)
    ax.set_yticks(range(len(pnl_tests)), [t["market"] for t in pnl_tests])
    ax.set_ylim(-0.5, len(pnl_tests) - 0.3)
    ax.set_xlabel("mean PnL per hour, Avellaneda-Stoikov minus naive (base ticks)", color=INK_SECONDARY, fontsize=9)
    style(ax)
    ax.grid(axis="y", visible=False)
    title(fig, f"Difference in mean PnL, 95 % CI, {args.runs} paired runs")
    fig.tight_layout()
    (Path(args.out) / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(args.out) / "figures" / "pnl_difference.png", dpi=150)
    plt.close(fig)

    # ---- Figure 2: distribution of PnL across runs, and of inventory over time
    limit = int(cfg["strategy"]["max_inventory"])
    fig, axes = plt.subplots(2, len(labels), figsize=(3.1 * len(labels), 5.4), sharey="row", sharex="row")
    bins = np.linspace(*df["pnl"].quantile([0.001, 0.999]), 50)
    for col, (key, label) in enumerate(labels.items()):
        for color, name in zip(SERIES, (NAIVE, AS)):
            g = df[(df["scenario"] == key) & (df["strategy"] == name)]
            axes[0, col].hist(g["pnl"], bins=bins, weights=np.full(len(g), 100 / len(g)),
                              color=color, alpha=0.6, label=name)
            share = np.stack(g["inventory_share"].to_list()).mean(axis=0) * 100
            axes[1, col].plot(np.arange(-limit, limit + 1), share, color=color, linewidth=1.5)
        axes[0, col].axvline(0, color=REFERENCE, linewidth=0.8)
        axes[0, col].set_title(label, fontsize=10, color=INK, loc="left")
        axes[0, col].set_xticks(range(-2000, 3001, 2000))
        axes[0, col].set_xlabel("PnL per run (base ticks)", color=INK_SECONDARY, fontsize=9)
        axes[1, col].set_xlabel("inventory (units)", color=INK_SECONDARY, fontsize=9)
        style(axes[0, col])
        style(axes[1, col])
    axes[0, 0].set_ylabel("% of runs", color=INK_SECONDARY, fontsize=9)
    axes[1, 0].set_ylabel("% of time", color=INK_SECONDARY, fontsize=9)
    axes[0, 0].legend(fontsize=8, frameon=False, labelcolor=INK, loc="upper left")
    title(fig, f"PnL across {args.runs} runs (top) and time spent at each inventory level (bottom)")
    fig.tight_layout()
    fig.savefig(Path(args.out) / "figures" / "distributions.png", dpi=150)
    plt.close(fig)

    report = f"""# Strategy evaluation: Avellaneda-Stoikov vs naive

Generated by `scripts/evaluate_strategies.py`: {args.runs} runs of one hour per market (seeds
{FIRST_SEED}-{FIRST_SEED + args.runs - 1}, not used before), fair value = microprice, no fees, values in base ticks.

## Metrics

{metrics.to_markdown(index=False)}

- *Sharpe (1 h)*: from PnL per minute, scaled to the one-hour run, averaged over runs. Not annualised.
- *mean / sd across runs*: the same idea measured directly between runs. For naive it is clearly
  lower: its risk differs a lot from run to run (large or small inventory), and averaging
  mean / sd over runs over-weights the calm ones. It is the more honest number.
- *max drawdown*: largest fall from a previous equity high within a run.

## Tests (difference = Avellaneda-Stoikov minus naive, same price path)

{test_table.to_markdown(index=False)}

- H0: the mean difference is zero. Two-sided paired t-test, p-values Holm-corrected for {len(tests)} tests.
- A negative drawdown difference means that Avellaneda-Stoikov has smaller drawdowns.
- "not significant" does not mean "equal": the interval shows which differences remain possible.
- *SE if unpaired*: what the SE would be with independent price paths. The gap to the SE
  above shows how much the common random numbers help.

![difference](figures/pnl_difference.png)

![distributions](figures/distributions.png)
"""
    (Path(args.out) / "strategy_evaluation.md").write_text(report, encoding="utf-8", newline="\n")
    print(report)


if __name__ == "__main__":
    main()
