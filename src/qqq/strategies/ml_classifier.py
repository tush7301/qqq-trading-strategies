"""Slot 5: long/flat classifier on technical indicators. Owner: Aneesh.

Models: "logistic" (scaled logistic regression) or "gbm" (gradient boosting).
Fit on training prices only; future returns are used exclusively as labels.
Positions update daily, even for multi-day targets. Training predictions are
in-sample; use later periods to assess performance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from qqq import config
from qqq import features as F
from qqq.strategies.base import Strategy


class MLClassifierStrategy(Strategy):
    name = "ml_classifier"

    def __init__(self, model: str = "logistic", horizon: int = 5, threshold: float = 0.5,
                 seed: int = config.RANDOM_SEED):
        if model not in ("logistic", "gbm"):
            raise ValueError("model must be 'logistic' or 'gbm'")
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be in [0, 1]")
        self.model_name = model
        self.horizon = horizon
        self.threshold = threshold
        self.seed = seed
        self.model = None

    @staticmethod
    def _features(prices: pd.DataFrame) -> pd.DataFrame:
        return F.technical_indicators(prices).replace([np.inf, -np.inf], np.nan)

    def fit(self, train_prices: pd.DataFrame) -> MLClassifierStrategy:
        """Fit on complete training rows whose forward return is already known."""
        features = self._features(train_prices)
        forward_returns = F.forward_return(train_prices, self.horizon)
        # Mask before binarizing: missing future prices are not negative labels.
        valid = features.notna().all(axis=1) & forward_returns.notna()
        X = features.loc[valid]
        y = (forward_returns.loc[valid] > 0).astype(int)
        if y.nunique() < 2:
            raise ValueError("Training data needs valid features and both return classes")

        if self.model_name == "logistic":
            model = make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=1000, random_state=self.seed)
            )
        else:
            model = GradientBoostingClassifier(random_state=self.seed)
        self.model = model.fit(X, y)
        return self

    def generate_positions(self, prices: pd.DataFrame) -> pd.Series:
        """Use the fitted model; incomplete feature rows stay flat. Do not shift."""
        if self.model is None:
            raise ValueError("Call fit(train_prices) before generating positions")
        features = self._features(prices).dropna()
        positions = pd.Series(0.0, index=prices.index, name="position")
        if not features.empty:
            probability = self.model.predict_proba(features)[:, 1]
            positions.loc[features.index] = (probability > self.threshold).astype(float)
        return positions

    def params(self) -> dict:
        return {"model": self.model_name, "horizon": self.horizon,
                "threshold": self.threshold, "seed": self.seed}
