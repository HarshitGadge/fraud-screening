import numpy as np
import pytest

from fraud_screening.bootstrap import cluster_bootstrap


def _data(seed=0, n_groups=80):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_groups), 5)
    y = (groups % 8 == 0).astype(int)  # fraud clusters by group, like scam operations
    good = y + rng.normal(0, 0.3, len(y))
    noise = rng.random(len(y))
    return y, groups, {"good": good, "noise": noise}


def test_point_estimates_and_intervals_bracket_them():
    y, g, scores = _data()
    out = cluster_bootstrap(y, scores, g, baseline="noise", n_boot=300, seed=1)
    for m in scores:
        for v in out["models"][m].values():
            assert v["ci"][0] <= v["ci"][1]
    good = out["models"]["good"]["pr_auc"]
    assert good["diff_vs_baseline"] > 0
    assert good["diff_ci"][0] > 0  # clearly better than random scores
    assert good["p_not_better"] < 0.05
    assert out["models"]["noise"]["pr_auc"]["diff_ci"] == [0.0, 0.0]
    assert out["n_groups"] == 80


def test_same_seed_same_result():
    y, g, scores = _data()
    a = cluster_bootstrap(y, scores, g, baseline="noise", n_boot=100, seed=3)
    b = cluster_bootstrap(y, scores, g, baseline="noise", n_boot=100, seed=3)
    assert a == b


def test_resampling_posters_gives_wider_intervals_than_postings():
    # Every posting duplicated 5 times within its group: posting-level resampling would be overconfident.
    y, g, scores = _data()
    by_group = cluster_bootstrap(y, scores, g, baseline="noise", n_boot=400, seed=0)
    by_row = cluster_bootstrap(y, scores, np.arange(len(y)), baseline="noise", n_boot=400, seed=0)

    def width(o):
        lo, hi = o["models"]["good"]["recall_at_5pct"]["ci"]
        return hi - lo

    assert width(by_group) > width(by_row)


def test_unknown_baseline_raises():
    y, g, scores = _data()
    with pytest.raises(KeyError):
        cluster_bootstrap(y, scores, g, baseline="missing", n_boot=10)
