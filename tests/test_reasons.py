import numpy as np
import pandas as pd
import pytest

from fraud_screening.features import Featurizer
from fraud_screening.models import make_model
from fraud_screening.reasons import describe, reason_codes, rules_fired, shap_contributions
from fraud_screening.split import grouped_split


@pytest.fixture(scope="module")
def fitted(postings):
    train, test = grouped_split(postings)
    fz = Featurizer(min_df=2, min_frequency=2).fit(train)
    lgbm = make_model("lightgbm", 0, 50).fit(fz.transform(train), train.fraudulent)
    return fz, lgbm, fz.transform(test)


def test_shap_values_add_up_to_the_log_odds(fitted):
    _, lgbm, X = fitted
    full = lgbm.booster_.predict(X, pred_contrib=True)
    full = full.toarray() if hasattr(full, "toarray") else full
    raw = lgbm.booster_.predict(X, raw_score=True)
    np.testing.assert_allclose(full.sum(axis=1), raw, atol=1e-6)
    assert shap_contributions(lgbm, X).shape == (X.shape[0], X.shape[1])


def test_reason_codes_are_positive_and_sorted(fitted):
    fz, lgbm, X = fitted
    names = fz.feature_names()
    codes = reason_codes(lgbm, X, names, n_text=len(fz.tfidf_.get_feature_names_out()), top_k=3)
    assert len(codes) == X.shape[0]
    for c in codes:
        assert len(c) <= 3
        shaps = [r["shap"] for r in c]
        assert all(s > 0 for s in shaps) and shaps == sorted(shaps, reverse=True)
        assert all(r["feature"] in set(names) for r in c)


def test_describe_plain_words():
    assert describe("missing_company_profile", 1) == "no company profile"
    assert describe("has_company_logo", 0) == "no company logo"
    assert describe("employment_type_Part-time", 1) == "employment type: Part-time"
    assert describe("industry_infrequent_sklearn", 1) == "rare industry"
    assert describe("data entry", 1, is_text=True) == 'text mentions "data entry"'
    # a text term that shares a metadata name is still described as text
    assert describe("telecommuting", 1, is_text=True) == 'text mentions "telecommuting"'
    with pytest.raises(ValueError):
        describe("not_a_feature", 1)


def test_rules_fired_uses_plain_words():
    row = pd.Series({"job_id": 1, "r1_no_logo_no_profile": True, "r6_scam_phrasing": False, "r9_new": 1})
    assert rules_fired(row) == ["no logo and no company profile", "r9_new"]
