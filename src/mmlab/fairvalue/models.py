"""Three fair-value models behind one interface.

Every model predicts the expected mid change in ticks from the feature
x = microprice - mid (in ticks). x can be one number or a numpy array. The fair value is then

    fair value = mid + tick * prediction

  MidModel              prediction = 0            (price is a martingale; ignores the book)
  MicropriceModel       prediction = x            (fair value = microprice)
  LinearImbalanceModel  prediction = alpha + beta * x, fitted on training data only

The strategies only need `fair_value`, so any model can be plugged in.
"""

from __future__ import annotations

from types import SimpleNamespace

from typing import Protocol

import numpy as np

from mmlab.fairvalue.regression import OLSResult, ols


class FairValueModel(Protocol):
    name: str

    def fit(self, x: np.ndarray, y: np.ndarray) -> "FairValueModel": ...

    def predict(self, x: np.ndarray) -> np.ndarray: ...


class MidModel:
    name = "mid"

    def fit(self, x, y):
        return self  # nothing to learn

    def predict(self, x):
        return 0.0 * x


class MicropriceModel:
    name = "microprice"

    def fit(self, x, y):
        return self  # nothing to learn: alpha = 0, beta = 1 by construction

    def predict(self, x):
        return x


class LinearImbalanceModel:
    name = "regression"

    def __init__(self, hac_lags: int = 0):
        self.hac_lags = hac_lags
        self.result: OLSResult | None = None

    def fit(self, x, y):
        self.result = ols(x, y, hac_lags=self.hac_lags)
        return self

    @classmethod
    def from_parameters(cls, alpha: float, beta: float) -> LinearImbalanceModel:
        """Model with coefficients fitted earlier (reports/fair_value_params.json)."""
        model = cls()
        model.result = SimpleNamespace(alpha=alpha, beta=beta)
        return model

    def predict(self, x):
        if self.result is None:
            raise RuntimeError("call fit() on training data first")
        return self.result.alpha + self.result.beta * x


def fair_value(model: FairValueModel, bid: float, ask: float, bid_size: float, ask_size: float,
               tick: float) -> float:
    """Fair value of one book state, in price units."""
    mid = (bid + ask) / 2
    spread_ticks = round((ask - bid) / tick)
    x = (bid_size / (bid_size + ask_size) - 0.5) * spread_ticks
    return float(mid + tick * model.predict(x))
