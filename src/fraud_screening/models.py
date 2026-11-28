"""The two candidate models. Hyperparameters match the analysis notebook."""

from __future__ import annotations

import lightgbm as lgb
from sklearn.linear_model import LogisticRegression

MODEL_NAMES = ("logistic_regression", "lightgbm")


def make_model(name: str, seed: int = 42, n_estimators: int = 400):
    if name == "logistic_regression":
        return LogisticRegression(C=4.0, class_weight="balanced", max_iter=3000)
    if name == "lightgbm":
        return lgb.LGBMClassifier(
            n_estimators=n_estimators,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.3,
            scale_pos_weight=5,
            random_state=seed,
            verbose=-1,
        )
    raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")
