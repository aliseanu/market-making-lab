"""Fit and evaluate the fair-value models: mid vs microprice vs imbalance regression.

- Fit on the TRAIN days only, evaluate on the VALIDATION days only.
- The TEST day is never read here (it is reserved for the very end).

Writes:
    reports/fair_value_report.md
    reports/fair_value_params.json         fitted alpha/beta per symbol and horizon (used later by the simulator)
    reports/figures/beta_by_horizon.png    beta with 95 % Newey-West interval vs microprice (beta = 1)
    reports/figures/calibration.png        predicted vs realised mid change on validation data

Usage:
    python scripts/fit_fair_value.py [--config configs/data.toml] [--data data/processed] [--out reports]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mmlab.config import load_data_config
from mmlab.data.features import build_features, label_name
from mmlab.fairvalue.evaluation import calibration_table, hit_rate, mse, oos_r2
from mmlab.fairvalue.models import LinearImbalanceModel, MicropriceModel, MidModel
from mmlab.fairvalue.regression import ols
from mmlab.plots import BLUE, INK, INK_SECONDARY, REFERENCE, SERIES, plt, style, title

STEP_S = 1                  # sample the book once per second
HORIZONS_S = (1, 5, 10)     # predict the mid change over the next 1, 5, 10 seconds


def load_features(data_dir: Path, symbol: str, days) -> pd.DataFrame:
    parts = []
    for day in days:
        quotes = pd.read_parquet(data_dir / symbol / f"{day}_quotes.parquet",
                                 columns=["timestamp", "bid_ticks", "ask_ticks", "bid_amount", "ask_amount"])
        f = build_features(quotes, day, step_s=STEP_S, horizons_s=HORIZONS_S)
        f["date"] = str(day)
        parts.append(f)
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.toml")
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--out", default="reports")
    args = parser.parse_args()

    cfg = load_data_config(args.config)
    train_days, val_days = cfg.split["train"], cfg.split["validation"]
    assert not set(train_days + val_days) & set(cfg.split["test"]), "test day must not be used"
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    fit_rows, eval_rows, params = [], [], {}
    calibration = {}   # (symbol, h) -> table

    for symbol in cfg.symbols:
        train = load_features(Path(args.data), symbol, train_days)
        val = load_features(Path(args.data), symbol, val_days)
        params[symbol] = {}

        for h in HORIZONS_S:
            col = label_name(h)
            tr = train.dropna(subset=[col])
            va = val.dropna(subset=[col])
            overlap = int(h / STEP_S)              # how many neighbouring labels share price path
            lags = 2 * overlap                     # Newey-West window (Bartlett weights need room)

            reg = LinearImbalanceModel(hac_lags=lags).fit(tr["x"].to_numpy(), tr[col].to_numpy())
            r = reg.result
            # Robustness check: only every `overlap`-th row -> labels do not overlap, so no
            # autocorrelation correction is needed. hac_lags=0 = White SE (still robust to
            # unequal error variance, which matters a lot for BTC's jumpy price).
            sub = tr.iloc[::overlap]
            r_sub = ols(sub["x"].to_numpy(), sub[col].to_numpy(), hac_lags=0)

            lo, hi = r.ci_beta()
            fit_rows.append({
                "symbol": symbol, "horizon (s)": h, "n train": f"{r.n:,}",
                "alpha": f"{r.alpha:+.4f}", "beta": f"{r.beta:.3f}",
                "SE classic": f"{r.se_beta_classic:.4f}",
                f"SE Newey-West": f"{r.se_beta:.4f}",
                "SE non-overlap (White)": f"{r_sub.se_beta:.4f}",
                "beta non-overlap": f"{r_sub.beta:.3f}",
                "t (NW)": f"{r.t_beta:.1f}",
                "95% CI (NW)": f"[{lo:.3f}, {hi:.3f}]",
                "R2 in-sample": f"{r.r2:.4f}",
            })
            params[symbol][str(h)] = {"alpha": r.alpha, "beta": r.beta, "se_beta_nw": r.se_beta,
                                      "hac_lags": lags, "n": r.n, "train_days": [str(d) for d in train_days]}

            y = va[col].to_numpy()
            x = va["x"].to_numpy()
            for model in (MidModel(), MicropriceModel(), reg):
                y_hat = model.predict(x)
                eval_rows.append({"symbol": symbol, "horizon (s)": h, "model": model.name,
                                  "OOS R2 vs mid": oos_r2(y, y_hat), "MSE (ticks^2)": mse(y, y_hat),
                                  "hit rate": hit_rate(y, y_hat), "share of seconds with a move": np.mean(y != 0),
                                  "sd of mid change": np.std(y), "n validation": len(y)})
            calibration[(symbol, h)] = calibration_table(reg.predict(x), y, n_bins=10)

    fit_table = pd.DataFrame(fit_rows)
    eval_table = pd.DataFrame(eval_rows)
    (out / "fair_value_params.json").write_text(json.dumps(params, indent=2))

    # ---- Figure 1: beta per horizon with 95 % Newey-West interval
    # Own y-scale per symbol: BTC's betas are ~20x larger than LINK's.
    fig, axes = plt.subplots(1, len(cfg.symbols), figsize=(4.4 * len(cfg.symbols), 3.4))
    for ax, symbol in zip(np.atleast_1d(axes), cfg.symbols):
        betas = [params[symbol][str(h)]["beta"] for h in HORIZONS_S]
        ses = [params[symbol][str(h)]["se_beta_nw"] for h in HORIZONS_S]
        pos = np.arange(len(HORIZONS_S))
        ax.axhline(1.0, color=REFERENCE, linestyle="--", linewidth=1)
        ax.axhline(0.0, color=REFERENCE, linestyle=":", linewidth=1)
        ax.text(pos[-1] + 0.3, 1.0, "microprice (β=1)", va="bottom", fontsize=8, color=INK_SECONDARY)
        ax.text(pos[-1] + 0.3, 0.0, "mid (β=0)", va="top", fontsize=8, color=INK_SECONDARY)
        ax.errorbar(pos, betas, yerr=1.96 * np.array(ses), fmt="o", color=BLUE, markersize=6,
                    capsize=4, linewidth=1.5)
        for p, b in zip(pos, betas):
            ax.annotate(f"{b:.2f}", (p, b), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK)
        ax.set_xticks(pos, [f"{h} s" for h in HORIZONS_S])
        ax.set_xlim(-0.5, len(HORIZONS_S) + 0.6)
        top = max(b + 1.96 * s for b, s in zip(betas, ses))
        ax.set_ylim(-0.12 * top, 1.1 * top)
        ax.set_title(symbol, fontsize=11, color=INK, loc="left")
        ax.set_xlabel("prediction horizon", color=INK_SECONDARY, fontsize=9)
        ax.set_ylabel("beta (ticks per tick of x)", color=INK_SECONDARY, fontsize=9)
        style(ax)
    title(fig, "Regression slope of future mid change on (microprice - mid), train days, 95 % Newey-West CI")
    fig.tight_layout()
    fig.savefig(out / "figures" / "beta_by_horizon.png", dpi=150)
    plt.close(fig)

    # ---- Figure 2: calibration on validation data
    fig, axes = plt.subplots(1, len(cfg.symbols), figsize=(4.6 * len(cfg.symbols), 3.8))
    for ax, symbol in zip(np.atleast_1d(axes), cfg.symbols):
        lims = []
        for color, h in zip(SERIES, HORIZONS_S):
            t = calibration[(symbol, h)]
            ax.plot(t["mean_pred"], t["mean_actual"], marker="o", markersize=4, linewidth=1.5,
                    color=color, label=f"{h} s")
            lims += [t["mean_pred"].min(), t["mean_pred"].max(), t["mean_actual"].min(), t["mean_actual"].max()]
        lo, hi = min(lims), max(lims)
        ax.plot([lo, hi], [lo, hi], color=REFERENCE, linestyle="--", linewidth=1)
        ax.text(hi, hi, " perfect", fontsize=8, color=INK_SECONDARY, va="bottom", ha="right")
        ax.axhline(0, color=REFERENCE, linewidth=0.6)
        ax.set_title(symbol, fontsize=11, color=INK, loc="left")
        ax.set_xlabel("predicted mid change (ticks)", color=INK_SECONDARY, fontsize=9)
        ax.set_ylabel("realised mid change (ticks)", color=INK_SECONDARY, fontsize=9)
        ax.legend(title="horizon", fontsize=8, title_fontsize=8, frameon=False, labelcolor=INK)
        style(ax)
    title(fig, "Calibration of the regression model on validation data (10 quantile bins)")
    fig.tight_layout()
    fig.savefig(out / "figures" / "calibration.png", dpi=150)
    plt.close(fig)

    # ---- Markdown report
    pivot = eval_table.pivot_table(index=["symbol", "horizon (s)"], columns="model",
                                   values="OOS R2 vs mid").reindex(columns=["mid", "microprice", "regression"])
    hits = eval_table.pivot_table(index=["symbol", "horizon (s)"], columns="model",
                                  values="hit rate").reindex(columns=["microprice", "regression"])
    moves = eval_table.groupby(["symbol", "horizon (s)"])["share of seconds with a move"].first()
    sd_move = eval_table.groupby(["symbol", "horizon (s)"])["sd of mid change"].first()
    summary = pivot.map(lambda v: f"{v:+.4f}")
    summary.columns = [f"OOS R2 {c}" for c in summary.columns]
    for c in hits.columns:
        summary[f"hit rate {c}"] = hits[c].map(lambda v: f"{v:.1%}")
    summary["share of seconds with a move"] = moves.map(lambda v: f"{v:.1%}")
    summary["sd of mid change (ticks)"] = sd_move.map(lambda v: f"{v:.2f}")

    text = f"""# Fair value report

Generated by `scripts/fit_fair_value.py`. Book sampled every {STEP_S} s.
Train days: {", ".join(map(str, train_days))}. Validation days: {", ".join(map(str, val_days))}.
The test day is not used here.

Feature: `x = microprice - mid = (imbalance - 0.5) * spread`, in ticks.
Label: `y = mid(t + h) - mid(t)`, in ticks. Model: `y = alpha + beta * x + error`.
If the microprice were exactly the expected future mid, alpha = 0 and beta = 1.

## 1. Regression on the train days

{fit_table.to_markdown(index=False)}

- *SE classic* assumes independent errors with equal variance. Both fail here: labels overlap
  for h > {STEP_S} s, and the error variance is very unequal (BTC moves in rare large jumps).
- *SE Newey-West* is robust to both (Bartlett weights, lags = 2 x horizon in steps).
- *SE / beta non-overlap (White)*: refit on every h-th second only, so labels do not overlap;
  White SE handles the unequal variance. It should be of the same size as the Newey-West SE.
  A large jump between *beta* and *beta non-overlap* means a few observations drive the estimate.

![beta](figures/beta_by_horizon.png)

## 2. Out-of-sample evaluation on the validation day(s)

{summary.to_markdown()}

- *OOS R2 vs mid*: `1 - SSE(model) / SSE(mid)`. The mid model predicts no change, so it is 0 by
  definition. Positive = better than the mid.
- *hit rate*: share of correct directions, only where the price moved and the model predicted a move.

![calibration](figures/calibration.png)
"""
    (out / "fair_value_report.md").write_text(text, encoding="utf-8")
    print(fit_table.to_string(index=False))
    print()
    print(summary.to_string())
    print(f"\nwrote {out / 'fair_value_report.md'}, params and 2 figures")


if __name__ == "__main__":
    main()
