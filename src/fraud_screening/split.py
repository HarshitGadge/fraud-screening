"""Hold out unseen posters, so test fraud comes from scam operations the model never saw."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def grouped_split(df: pd.DataFrame, seed: int = 42, n_splits: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, test) with roughly 1/n_splits of posters in test and none shared."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr_idx, te_idx = next(sgkf.split(df, df["fraudulent"], groups=df["poster"]))
    train, test = df.iloc[tr_idx].copy(), df.iloc[te_idx].copy()
    if not set(train["poster"]).isdisjoint(test["poster"]):
        raise AssertionError("a poster appears in both train and test")
    return train, test


def grouped_folds(df: pd.DataFrame, seed: int = 42, n_splits: int = 5):
    """Yield (train_idx, valid_idx) for cross-validation grouped by poster."""
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    yield from skf.split(df, df["fraudulent"], groups=df["poster"])
