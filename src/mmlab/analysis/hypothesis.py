"""Is strategy B different from strategy A? Paired tests on the same random numbers.

Run i gives one difference D_i = result_B,i - result_A,i on the SAME price path.
    Var(D) = Var(A) + Var(B) - 2 Cov(A, B)
so pairing helps exactly as much as the two results are positively correlated.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class PairedTest:
    mean_diff: float
    se: float
    t: float
    p_value: float              # two-sided
    ci_t: tuple[float, float]   # 95 % interval from the t distribution
    ci_bootstrap: tuple[float, float]
    n: int


def paired_t(diff: np.ndarray) -> tuple[float, float, float, float]:
    """Return mean, SE, t and two-sided p-value for H0: E[D] = 0.

    t = mean(D) / (sd(D) / sqrt(n)), compared with a t distribution with n - 1 df.
    Assumes independent D_i and a roughly normal MEAN of D (central limit theorem).
    """
    diff = np.asarray(diff, dtype=float)
    mean, se = diff.mean(), diff.std(ddof=1) / np.sqrt(diff.size)
    t = mean / se
    return float(mean), float(se), float(t), float(2 * stats.t.sf(abs(t), df=diff.size - 1))


def bootstrap_ci(diff: np.ndarray, n_boot: int = 10_000, level: float = 0.95,
                 seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean.

    Draw n values from the n differences WITH replacement, take the mean, repeat.
    The middle 95 % of these means is the interval. No normality needed, but the
    runs must be independent.
    """
    diff = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.array([diff[rng.integers(0, diff.size, diff.size)].mean() for _ in range(n_boot)])
    tail = (1 - level) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(low), float(high)


def paired_test(a: np.ndarray, b: np.ndarray, n_boot: int = 10_000) -> PairedTest:
    """Test b - a. The arrays must be ordered by the same seeds."""
    diff = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    mean, se, t, p = paired_t(diff)
    margin = stats.t.ppf(0.975, df=diff.size - 1) * se
    return PairedTest(mean, se, t, p, (mean - margin, mean + margin), bootstrap_ci(diff, n_boot), diff.size)


def holm(p_values: list[float]) -> np.ndarray:
    """Holm-adjusted p-values for several tests.

    With 8 tests at 5 %, the chance of at least one false alarm is up to 34 %.
    Holm: sort p-values, multiply the smallest by m, the next by m - 1, ..., and
    never let an adjusted value drop below the previous one. Comparing the result
    with 0.05 keeps the chance of ANY false alarm at 5 % or less.
    """
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    factors = p.size - np.arange(p.size)
    adjusted = np.minimum(np.maximum.accumulate(p[order] * factors), 1.0)
    out = np.empty_like(adjusted)
    out[order] = adjusted
    return out
