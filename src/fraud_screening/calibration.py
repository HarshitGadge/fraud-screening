"""Turn a risk score into a decision: calibrated probabilities and a review cutoff set by cost.

A ranking model only says which postings look riskier. To decide *how many* to review, the
score has to mean something: "0.3" should be fraud about 30% of the time. Then, given what a
review costs and what a missed scam costs, the cheapest rule is to review every posting whose
probability exceeds review_cost / miss_cost.
"""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    """Average |observed fraud rate - mean predicted probability| over equal-count bins, weighted by size."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    bins = np.array_split(order, n_bins)
    return float(sum(len(b) * abs(y[b].mean() - p[b].mean()) for b in bins if len(b)) / len(p))


def reliability_table(y, p, n_bins: int = 10) -> list[dict]:
    y, p = np.asarray(y, float), np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    return [
        {"mean_predicted": float(p[b].mean()), "observed_rate": float(y[b].mean()), "postings": int(len(b))}
        for b in np.array_split(order, n_bins)
        if len(b)
    ]


def brier(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean((p - y) ** 2))


class Calibrator:
    """Map raw scores to probabilities, fitted on out-of-fold scores (never on the scores of training rows)."""

    def __init__(self, method: str = "isotonic"):
        if method not in ("isotonic", "platt"):
            raise ValueError("method must be 'isotonic' or 'platt'")
        self.method = method

    def fit(self, scores, y) -> Calibrator:
        s, y = np.asarray(scores, float), np.asarray(y)
        if self.method == "isotonic":
            self.model_ = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(s, y)
        else:
            self.model_ = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(s)[:, None], y)
        return self

    def transform(self, scores) -> np.ndarray:
        s = np.asarray(scores, float)
        if self.method == "isotonic":
            return self.model_.predict(s)
        return self.model_.predict_proba(_logit(s)[:, None])[:, 1]


def _logit(s, eps: float = 1e-6):
    s = np.clip(s, eps, 1 - eps)
    return np.log(s / (1 - s))


def expected_cost(y, p, threshold: float, review_cost: float, miss_cost: float, always=None) -> dict:
    """Cost per posting of reviewing everything with p >= threshold (a caught scam costs only its review).

    ``always`` is an optional boolean mask of postings that are reviewed whatever their score, e.g.
    the ones a rule flags; the model then only adds to that queue.
    """
    y, p = np.asarray(y), np.asarray(p)
    flag = p >= threshold
    if always is not None:
        flag = flag | np.asarray(always, bool)
    reviews, missed = int(flag.sum()), int((y.astype(bool) & ~flag).sum())
    total = review_cost * reviews + miss_cost * missed
    return {
        "threshold": float(threshold),
        "reviews": reviews,
        "review_share": reviews / len(y),
        "missed_fraud": missed,
        "precision": float(y[flag].mean()) if reviews else float("nan"),
        "recall": float(y[flag].sum() / y.sum()) if y.sum() else float("nan"),
        "cost_per_1000_postings": 1000 * total / len(y),
    }


def best_threshold(y, p, review_cost: float, miss_cost: float, always=None) -> float:
    """Threshold that minimises expected cost on (y, p); candidates are the observed probabilities."""
    y, p = np.asarray(y).astype(bool), np.asarray(p, float)
    base = np.zeros(len(p), bool) if always is None else np.asarray(always, bool)
    # sweep cutoffs from high to low: each step adds the postings at that score not already reviewed
    order = np.argsort(-p, kind="stable")
    ps, extra, fraud = p[order], ~base[order], (y & ~base)[order]
    candidates = np.unique(ps)[::-1]
    idx = np.searchsorted(-ps, -candidates, side="right")  # count with p >= each candidate
    added_reviews = np.concatenate([[0], np.cumsum(extra)])[idx]
    added_caught = np.concatenate([[0], np.cumsum(fraud)])[idx]
    base_cost = review_cost * base.sum() + miss_cost * (y & ~base).sum()
    costs = base_cost + review_cost * added_reviews - miss_cost * added_caught
    costs = np.concatenate([[base_cost], costs])
    candidates = np.concatenate([[np.inf], candidates])
    return float(candidates[int(np.argmin(costs))])
