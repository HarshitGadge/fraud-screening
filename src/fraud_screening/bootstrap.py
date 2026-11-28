"""Confidence intervals that respect how fraud clusters by poster.

Resampling individual postings would treat 20 copies of one scam as 20 independent
observations and give intervals that are far too narrow. Instead whole posters are resampled,
so a scam operation is either in a bootstrap sample with all its postings or not at all.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np

from .evaluate import at_budget, ranking_metrics


def default_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    top5 = at_budget(y, p, 0.05)
    return {
        "pr_auc": ranking_metrics(y, p)["pr_auc"],
        "recall_at_5pct": top5["recall"],
        "precision_at_5pct": top5["precision"],
    }


def cluster_bootstrap(
    y,
    scores: Mapping[str, np.ndarray],
    groups,
    baseline: str,
    n_boot: int = 2000,
    seed: int = 0,
    metric_fn: Callable[[np.ndarray, np.ndarray], dict[str, float]] = default_metrics,
    alpha: float = 0.05,
) -> dict:
    """Point estimates, percentile CIs and paired differences against ``baseline``.

    Every model is scored on the same resampled posters in each replicate, so the difference
    intervals are paired: they answer "is model A better than the baseline on the same postings?".
    """
    y = np.asarray(y)
    groups = np.asarray(groups)
    if baseline not in scores:
        raise KeyError(f"baseline {baseline!r} not in scores")
    uniq, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(uniq))]
    rng = np.random.default_rng(seed)

    point = {m: metric_fn(y, np.asarray(p)) for m, p in scores.items()}
    keys = list(next(iter(point.values())))
    draws = {m: {k: [] for k in keys} for m in scores}
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[g] for g in pick])
        if y[idx].sum() == 0:
            continue  # a replicate with no fraud has no PR-AUC; vanishingly rare at real sizes
        for m, p in scores.items():
            for k, v in metric_fn(y[idx], np.asarray(p)[idx]).items():
                draws[m][k].append(v)

    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    out: dict = {"n_boot": n_boot, "n_groups": int(len(uniq)), "baseline": baseline, "models": {}}
    for m in scores:
        row = {}
        for k in keys:
            d = np.asarray(draws[m][k])
            b = np.asarray(draws[baseline][k])
            diff = d - b
            row[k] = {
                "estimate": float(point[m][k]),
                "ci": [float(np.nanpercentile(d, lo)), float(np.nanpercentile(d, hi))],
                "diff_vs_baseline": float(point[m][k] - point[baseline][k]),
                "diff_ci": [float(np.nanpercentile(diff, lo)), float(np.nanpercentile(diff, hi))],
                # share of replicates where this model is no better than the baseline
                "p_not_better": float(np.mean(diff <= 0)) if m != baseline else None,
            }
        out["models"][m] = row
    return out
