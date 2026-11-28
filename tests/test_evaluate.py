import math

import numpy as np
import pytest

from fraud_screening.evaluate import at_budget, ranking_metrics


def test_at_budget_hand_example():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
    r = at_budget(y, p, 0.3)
    assert r == {"reviews": 3, "precision": pytest.approx(2 / 3), "recall": pytest.approx(2 / 3)}
    assert at_budget(y, p, 1.0)["recall"] == 1.0


def test_at_budget_rejects_bad_share():
    with pytest.raises(ValueError):
        at_budget([0, 1], [0.1, 0.2], 0)


def test_zero_reviews_gives_nan_precision():
    assert math.isnan(at_budget([0, 1], [0.1, 0.2], 0.1)["precision"])


def test_ranking_metrics_perfect_ranking():
    assert ranking_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == {"roc_auc": 1.0, "pr_auc": 1.0}
