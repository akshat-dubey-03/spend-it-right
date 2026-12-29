"""Low / middle / high prediction of a post against the creator's usual.

Three gradient-boosted quantile models, then a conformal correction measured on a
later calibration window so that the low-high range aims to hold 80% of results.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import CATEGORICAL, FEATURES

QUANTILES = (0.1, 0.5, 0.9)
TARGET_COVERAGE = 0.8


class RangeModel:
    def __init__(self, seed: int = 7):
        self.seed = seed
        self.models = {}
        self.offset = 0.0

    def _fit_one(self, q: float, frame: pd.DataFrame):
        model = HistGradientBoostingRegressor(
            loss="quantile", quantile=q, learning_rate=0.04, max_iter=250, max_depth=3,
            min_samples_leaf=40, l2_regularization=1.0, early_stopping=False,
            categorical_features=[f in CATEGORICAL for f in FEATURES], random_state=self.seed,
        )
        return model.fit(self._x(frame), frame["y"].to_numpy(float))

    @staticmethod
    def _x(frame: pd.DataFrame) -> np.ndarray:
        x = frame[FEATURES].to_numpy(float)
        code = FEATURES.index("category_code")
        x[x[:, code] < 0, code] = np.nan  # a category never seen in training
        return x

    def fit(self, train: pd.DataFrame, calibration: pd.DataFrame) -> "RangeModel":
        self.models = {q: self._fit_one(q, train) for q in QUANTILES}
        self.offset = 0.0
        low, _, high = self.predict(calibration)
        y = calibration["y"].to_numpy(float)
        miss = np.maximum(low - y, y - high)
        level = min(1.0, math.ceil((len(y) + 1) * TARGET_COVERAGE) / len(y))
        self.offset = float(np.quantile(miss, level, method="higher"))
        return self

    def predict(self, frame: pd.DataFrame):
        """Returns (low, middle, high) as log10 ratios to the creator's usual."""
        x = self._x(frame)
        low, mid, high = (self.models[q].predict(x) for q in QUANTILES)
        low, high = np.minimum(low, mid) - self.offset, np.maximum(high, mid) + self.offset
        return np.minimum(low, mid), mid, np.maximum(high, mid)
