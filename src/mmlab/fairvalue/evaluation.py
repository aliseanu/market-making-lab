"""Out-of-sample metrics for predicted mid changes (all in ticks)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def mse(y: np.ndarray, y_hat: np.ndarray) -> float:
    return float(np.mean((np.asarray(y) - np.asarray(y_hat)) ** 2))


def oos_r2(y: np.ndarray, y_hat: np.ndarray) -> float:
    """1 - SSE(model) / SSE(zero forecast).

    The benchmark is "the mid does not move" (the MidModel), NOT the mean of
    the test data: that mean is unknown at prediction time, so using it as the
    benchmark would itself be a small look-ahead.
    R2 > 0: better than the mid. R2 < 0: worse than just using the mid.
    """
    y = np.asarray(y, dtype=float)
    sse_zero = np.sum(y ** 2)
    if sse_zero == 0:
        return float("nan")
    return float(1.0 - np.sum((y - np.asarray(y_hat)) ** 2) / sse_zero)


def hit_rate(y: np.ndarray, y_hat: np.ndarray) -> float:
    """Share of correct directions, counted only where the price moved AND the model made a call."""
    y, y_hat = np.asarray(y), np.asarray(y_hat)
    mask = (y != 0) & (y_hat != 0)
    if not mask.any():
        return float("nan")
    return float(np.mean(np.sign(y[mask]) == np.sign(y_hat[mask])))


def calibration_table(y_hat: np.ndarray, y: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Group by predicted value (quantile bins) and compare mean prediction with mean outcome.

    A well-calibrated model lies on the diagonal: when it predicts +0.2 ticks,
    the price moves +0.2 ticks on average.
    `se_actual` treats observations as independent; with overlapping labels it
    is too small, so read it as a rough guide only.
    """
    df = pd.DataFrame({"y_hat": y_hat, "y": y})
    df["bin"] = pd.qcut(df["y_hat"], q=n_bins, labels=False, duplicates="drop")
    table = df.groupby("bin").agg(mean_pred=("y_hat", "mean"), mean_actual=("y", "mean"),
                                  n=("y", "size"), sd_actual=("y", "std"))
    table["se_actual"] = table["sd_actual"] / np.sqrt(table["n"])
    return table.drop(columns="sd_actual").reset_index(drop=True)
