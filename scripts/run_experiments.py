"""Parameter experiments: spread, risk aversion, informed share, fair value.

Expectations written down BEFORE running:
  H1  the best half spread is wider in market B (informed traders) than in A
  H2  higher risk aversion lowers risk; mean PnL only suffers at high values
  H3  PnL falls with the share of informed traders and turns negative at some point
  H4  the microprice beats the mid when each gets its own best spread. (At the same half
      spread the comparison is unfair: rounding makes mid-based quotes narrower.)

Exploration and confirmation are separate. The sweeps (seeds 2000+) are used to PICK the
best spreads. The best of many noisy results looks better than it is (winner's curse),
so the four resulting claims are tested on new seeds (3000+), Holm-corrected.

Writes: reports/experiments.md, reports/figures/exp_{spread,gamma,informed}.png

Usage:
    python scripts/run_experiments.py [--workers 6] [--rerun]
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mmlab.analysis.hypothesis import holm, paired_test
from mmlab.analysis.metrics import standard_error
from mmlab.analysis.montecarlo import run_jobs
from mmlab.plots import INK, INK_SECONDARY, REFERENCE, SERIES, plt, style, title
from mmlab.scenarios import build_scenario, load_simulation_config

NAIVE, AS = "naive", "avellaneda-stoikov"
MARKETS = {"A": "A: random flow", "B": "B: informed traders"}
HALF_SPREADS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
GAMMAS = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]
INFORMED_SHARES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
COLUMNS = ["pnl", "fills", "max_drawdown", "mean_abs_q", "mean_width"]


def vary(cfg: dict, share: float | None = None, **strategy) -> dict:
    """Copy of the config with some strategy parameters (or the informed share) replaced."""
    new = copy.deepcopy(cfg)
    new["strategy"].update(strategy)
    if share is not None:
        new["scenarios"]["B"]["informed_share"] = share
    return new


def simulate(settings: list[dict], workers: int, rerun: bool) -> pd.DataFrame:
    """settings: tags (columns of the result) plus cfg, key, seeds, strategies."""
    jobs, tags = [], []
    for s in settings:
        for seed in s["seeds"]:
            jobs.append((s["cfg"], s["key"], seed, s["strategies"]))
            tags.append(s["tags"] | {"market": s["key"]})
    text = json.dumps([[*j[:3], list(j[3])] for j in jobs], sort_keys=True)
    cache = Path("data/simulation") / f"experiments_{hashlib.sha256(text.encode()).hexdigest()[:10]}.parquet"
    if cache.exists() and not rerun:
        return pd.read_parquet(cache)
    rows = [tag | {"strategy": r["strategy"], "seed": r["seed"]} | {c: r[c] for c in COLUMNS}
            for tag, result in zip(tags, run_jobs(jobs, workers)) for r in result]
    df = pd.DataFrame(rows)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


def summarise(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = df.groupby(by, sort=False)
    return g.agg(pnl=("pnl", "mean"), se=("pnl", standard_error), sd=("pnl", "std"), fills=("fills", "mean"),
                 max_drawdown=("max_drawdown", "mean"), mean_width=("mean_width", "mean")).reset_index()


def line_with_band(ax, x, mean, se, color, label):
    ax.fill_between(x, mean - 1.96 * se, mean + 1.96 * se, color=color, alpha=0.2, linewidth=0)
    ax.plot(x, mean, "o-", color=color, linewidth=1.5, markersize=5, label=label)


def panels(ylabel: str, **kwargs):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), **kwargs)
    for ax, label in zip(axes, MARKETS.values()):
        style(ax)
        ax.set_title(label, fontsize=10, color=INK, loc="left")
    axes[0].set_ylabel(ylabel, color=INK_SECONDARY, fontsize=9)
    return fig, axes


def finish(fig, text: str, path: Path) -> None:
    title(fig, text)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--config", default="configs/simulation.toml")
    parser.add_argument("--out", default="reports")
    args = parser.parse_args()
    cfg = load_simulation_config(args.config)
    formula = build_scenario(cfg, "A").strategies[1].half_spread
    figures = Path(args.out) / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    # ---- Exploration. Avellaneda-Stoikov has ~10x less noise, so few runs suffice.
    settings = [dict(tags={"exp": "spread", "h": h, "fv": fv}, cfg=vary(cfg, half_spread=h, fair_value=fv),
                     key=key, seeds=range(2000, 2060), strategies=[AS])
                for key in MARKETS for fv in ("mid", "microprice") for h in HALF_SPREADS]
    # Half spread held at the formula value for the base gamma: only the inventory shift changes.
    settings += [dict(tags={"exp": "gamma", "gamma": g}, cfg=vary(cfg, gamma=g, half_spread=formula),
                      key=key, seeds=range(2000, 2200), strategies=[AS]) for key in MARKETS for g in GAMMAS]
    settings += [dict(tags={"exp": "informed", "share": a}, cfg=vary(cfg, share=a),
                      key="B", seeds=range(2000, 2200), strategies=[NAIVE, AS]) for a in INFORMED_SHARES]
    df = simulate(settings, args.workers, args.rerun)
    spread = summarise(df[df["exp"] == "spread"], ["market", "fv", "h"])
    gamma = summarise(df[df["exp"] == "gamma"], ["market", "gamma"])
    informed = summarise(df[df["exp"] == "informed"], ["strategy", "share"])
    best = spread.loc[spread.groupby(["market", "fv"])["pnl"].idxmax()].set_index(["market", "fv"])

    # ---- Confirmation on new seeds
    seeds = range(3000, 3200)
    variants = {(key, name): dict(tags={"variant": name}, cfg=c, key=key, seeds=seeds, strategies=[AS])
                for key in MARKETS for name, c in {
                    "formula": cfg,
                    "best microprice": vary(cfg, half_spread=float(best.loc[(key, "microprice"), "h"])),
                    "best mid": vary(cfg, half_spread=float(best.loc[(key, "mid"), "h"]), fair_value="mid")}.items()}
    conf = simulate(list(variants.values()), args.workers, args.rerun)
    pnl = conf.pivot(index="seed", columns=["market", "variant"], values="pnl")
    tests = [(key, better, base, paired_test(pnl[key][base], pnl[key][better]))
             for key in MARKETS for better, base in (("best microprice", "formula"), ("best microprice", "best mid"))]
    adjusted = holm([t[3].p_value for t in tests])
    test_table = pd.DataFrame([{
        "market": MARKETS[key], "comparison": f"{better} - {base}", "difference ± SE": f"{r.mean_diff:.1f} ± {r.se:.1f}",
        "95 % CI": f"[{r.ci_t[0]:.0f}, {r.ci_t[1]:.0f}]", "p (Holm)": f"{p:.2g}",
        "mean PnL": f"{pnl[key][better].mean():.0f} vs {pnl[key][base].mean():.0f}",
    } for (key, better, base, r), p in zip(tests, adjusted)])

    # ---- Figures
    fig, axes = panels("mean PnL per hour (base ticks)", sharey=True)
    for ax, key in zip(axes, MARKETS):
        for color, fv in zip(SERIES, ("mid", "microprice")):
            s = spread[(spread["market"] == key) & (spread["fv"] == fv)]
            line_with_band(ax, s["h"], s["pnl"], s["se"], color, fv)
        ax.axvline(formula, color=REFERENCE, linestyle="--", linewidth=1)
        ax.axhline(0, color=REFERENCE, linewidth=0.8)
        ax.text(formula + 0.04, 0.03, "formula", transform=ax.get_xaxis_transform(), fontsize=8, color=INK_SECONDARY)
        ax.set_xlabel("half spread before rounding (ticks)", color=INK_SECONDARY, fontsize=9)
    axes[1].legend(fontsize=8, frameon=False, labelcolor=INK, title="fair value", title_fontsize=8)
    finish(fig, "Avellaneda-Stoikov: PnL by half spread and fair value (band = 95 % CI)", figures / "exp_spread.png")

    fig, axes = panels("mean PnL per hour (base ticks)", sharey=True)
    for ax, key in zip(axes, MARKETS):
        s = gamma[gamma["market"] == key]
        ax.errorbar(s["sd"], s["pnl"], yerr=1.96 * s["se"], fmt="o-", color=SERIES[0], markersize=5, linewidth=1.2)
        for _, row in s.iterrows():
            ax.annotate(f"{row['gamma']:g}", (row["sd"], row["pnl"]), fontsize=8, color=INK,
                        xytext=(-4, -14) if row["gamma"] == GAMMAS[-1] else (4, 7), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_xticks([50, 100, 200], ["50", "100", "200"])
        ax.set_xticks([], minor=True)
        ax.set_xlabel("risk: sd of PnL between runs (log scale)", color=INK_SECONDARY, fontsize=9)
    finish(fig, "Risk aversion gamma (labels): what risk reduction costs (bars = 95 % CI)", figures / "exp_gamma.png")

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for color, name in zip(SERIES, (NAIVE, AS)):
        s = informed[informed["strategy"] == name]
        line_with_band(ax, s["share"] * 100, s["pnl"], s["se"], color, name)
    ax.axhline(0, color=REFERENCE, linewidth=1)
    style(ax)
    ax.set_xlabel("informed share of arriving orders (%)", color=INK_SECONDARY, fontsize=9)
    ax.set_ylabel("mean PnL per hour (base ticks)", color=INK_SECONDARY, fontsize=9)
    ax.legend(fontsize=8, frameon=False, labelcolor=INK)
    finish(fig, "How many informed traders can a market maker survive? (band = 95 % CI)", figures / "exp_informed.png")

    # ---- Report
    show = lambda t: t.round({"pnl": 0, "se": 1, "sd": 0, "fills": 0, "max_drawdown": 0, "mean_width": 2}).to_markdown(index=False)
    report = f"""# Experiments

Generated by `scripts/run_experiments.py`. Runs of one hour, no fees, values in base ticks.
Expectations and seeds were fixed before running (see the script).

## 1. Half spread and fair value (Avellaneda-Stoikov, 60 runs each)

The formula gives {formula:.2f} ticks in both markets. `mean_width` = average quoted ask - bid after rounding.

![spread](figures/exp_spread.png)

{show(spread)}

## 2. Risk aversion (half spread fixed at {formula:.2f}, 200 runs each)

![gamma](figures/exp_gamma.png)

{show(gamma)}

## 3. Share of informed traders (200 runs each)

![informed](figures/exp_informed.png)

{show(informed)}

## 4. Confirmation on new seeds (200 paired runs)

Best half spreads picked in section 1: {", ".join(f"{k} / {fv}: {row['h']:g}" for (k, fv), row in best.iterrows())}.

{test_table.to_markdown(index=False)}
"""
    (Path(args.out) / "experiments.md").write_text(report, encoding="utf-8", newline="\n")
    print(report)


if __name__ == "__main__":
    main()
