import numpy as np
import pytest

from fraud_screening.calibration import (
    Calibrator,
    best_threshold,
    brier,
    expected_calibration_error,
    expected_cost,
    reliability_table,
)


def _miscalibrated(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    true_p = rng.beta(0.5, 8, n)
    y = (rng.random(n) < true_p).astype(int)
    raw = np.clip(true_p * 4, 0, 1)  # overconfident scores, like a model trained with class weights
    return y, raw, true_p


def test_ece_is_zero_for_perfect_and_large_for_overconfident():
    y, raw, true_p = _miscalibrated()
    assert expected_calibration_error(y, true_p) < 0.02
    assert expected_calibration_error(y, raw) > 0.05


@pytest.mark.parametrize("method", ["isotonic", "platt"])
def test_calibrator_reduces_brier_and_ece(method):
    y, raw, _ = _miscalibrated()
    fit_y, fit_raw = y[:2000], raw[:2000]
    cal = Calibrator(method).fit(fit_raw, fit_y)
    p = cal.transform(raw[2000:])
    assert brier(y[2000:], p) < brier(y[2000:], raw[2000:])
    assert expected_calibration_error(y[2000:], p) < expected_calibration_error(y[2000:], raw[2000:])
    assert p.min() >= 0 and p.max() <= 1


def test_unknown_method_rejected():
    with pytest.raises(ValueError):
        Calibrator("magic")


def test_expected_cost_hand_example():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.6, 0.2, 0.1])
    c = expected_cost(y, p, 0.5, review_cost=1, miss_cost=10)
    # 2 reviews + 1 missed scam at 10 = 12 per 4 postings
    assert c["reviews"] == 2 and c["missed_fraud"] == 1
    assert c["cost_per_1000_postings"] == pytest.approx(3000)
    assert c["precision"] == 0.5 and c["recall"] == 0.5


def test_best_threshold_matches_bayes_rule_on_calibrated_scores():
    y, _, true_p = _miscalibrated(n=40000, seed=1)
    t = best_threshold(y, true_p, review_cost=1, miss_cost=20)
    assert abs(t - 1 / 20) < 0.03


def test_best_threshold_can_choose_to_review_nothing():
    y = np.array([0, 0, 0, 1])
    p = np.array([0.1, 0.2, 0.3, 0.05])
    assert best_threshold(y, p, review_cost=1, miss_cost=0.5) == np.inf


def test_reliability_bins_cover_every_posting():
    y, raw, _ = _miscalibrated()
    assert sum(b["postings"] for b in reliability_table(y, raw)) == len(y)


def test_best_threshold_fast_sweep_matches_brute_force():
    rng = np.random.default_rng(3)
    y = rng.random(400) < 0.1
    p = np.round(np.clip(y * 0.3 + rng.random(400) * 0.7, 0, 1), 2)  # ties on purpose
    always = rng.random(400) < 0.15
    for miss in (2, 10, 40):
        for mask in (None, always):
            cands = np.unique(np.concatenate([p, [np.inf]]))
            brute = [expected_cost(y, p, t, 1, miss, always=mask)["cost_per_1000_postings"] for t in cands]
            t = best_threshold(y, p, 1, miss, always=mask)
            assert expected_cost(y, p, t, 1, miss, always=mask)["cost_per_1000_postings"] == pytest.approx(min(brute))


def test_always_mask_is_reviewed_even_below_cutoff():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.1, 0.05])
    c = expected_cost(y, p, 0.5, 1, 10, always=np.array([0, 0, 1, 0], bool))
    assert c["reviews"] == 3 and c["missed_fraud"] == 0
