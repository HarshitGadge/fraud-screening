"""Ranking metrics and what a fixed review budget buys."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def ranking_metrics(y, p) -> dict[str, float]:
    return {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p))}


def at_budget(y, p, share: float) -> dict[str, float]:
    """Review the top ``share`` of postings by score: how many, how clean, how much fraud caught."""
    y, p = np.asarray(y), np.asarray(p)
    if not 0 < share <= 1:
        raise ValueError("share must be in (0, 1]")
    k = int(round(share * len(p)))
    idx = np.argsort(-p, kind="stable")[:k]
    total = y.sum()
    return {
        "reviews": k,
        "precision": float(y[idx].mean()) if k else float("nan"),
        "recall": float(y[idx].sum() / total) if total else float("nan"),
    }
