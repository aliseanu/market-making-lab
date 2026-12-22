"""Ordinary least squares y = alpha + beta * x with two kinds of standard errors.

Written out by hand (instead of statsmodels) so that every step can be explained.
A test checks the results against numpy.

Classic standard errors assume the errors are independent with equal variance.
Our labels overlap: y_5s at t and at t+1s share 4 seconds of the same price
path, so neighbouring errors are correlated and the classic SE is too small.
Newey-West (HAC = heteroskedasticity and autocorrelation consistent) adds the
covariances of nearby errors, down-weighted linearly (Bartlett weights).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OLSResult:
    alpha: float
    beta: float
    se_alpha: float          # Newey-West
    se_beta: float           # Newey-West
    se_beta_classic: float   # assumes independent, equal-variance errors
    r2: float                # in-sample
    n: int
    hac_lags: int

    @property
    def t_beta(self) -> float:
        return self.beta / self.se_beta

    def ci_beta(self, z: float = 1.96) -> tuple[float, float]:
        """Approximate 95 % confidence interval for beta (normal approximation, large n)."""
        return self.beta - z * self.se_beta, self.beta + z * self.se_beta


def newey_west_cov(X: np.ndarray, residuals: np.ndarray, lags: int) -> np.ndarray:
    """Newey-West covariance matrix of the OLS coefficients.

    V = (X'X)^-1  S  (X'X)^-1, with
    S = sum_t u_t u_t'  +  sum_{l=1..L} w_l * sum_t (u_t u_{t-l}' + u_{t-l} u_t'),
    u_t = x_t * e_t (one row per observation), w_l = 1 - l / (L + 1).
    With lags = 0 this is White's heteroskedasticity-robust covariance.
    """
    u = X * residuals[:, None]
    S = u.T @ u
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1)
        gamma = u[lag:].T @ u[:-lag]
        S += weight * (gamma + gamma.T)
    xtx_inv = np.linalg.inv(X.T @ X)
    return xtx_inv @ S @ xtx_inv


def ols(x: np.ndarray, y: np.ndarray, hac_lags: int = 0) -> OLSResult:
    """Fit y = alpha + beta * x by least squares.

    beta = Cov(x, y) / Var(x),  alpha = mean(y) - beta * mean(x).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("x and y must be 1-d arrays of equal length")
    n = x.size
    if n < 3:
        raise ValueError("need at least 3 observations")

    X = np.column_stack([np.ones(n), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    alpha, beta = float(coef[0]), float(coef[1])
    residuals = y - X @ coef

    # Classic: sigma^2 * (X'X)^-1 with sigma^2 = sum(e^2) / (n - 2)
    sigma2 = residuals @ residuals / (n - 2)
    cov_classic = sigma2 * np.linalg.inv(X.T @ X)
    cov_hac = newey_west_cov(X, residuals, hac_lags)

    tss = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - (residuals @ residuals) / tss if tss > 0 else 0.0

    return OLSResult(
        alpha=alpha,
        beta=beta,
        se_alpha=float(np.sqrt(cov_hac[0, 0])),
        se_beta=float(np.sqrt(cov_hac[1, 1])),
        se_beta_classic=float(np.sqrt(cov_classic[1, 1])),
        r2=float(r2),
        n=n,
        hac_lags=hac_lags,
    )
