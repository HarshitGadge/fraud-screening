import numpy as np
import pytest

from fraud_screening.scorer import INPUT_FIELDS, Scorer, build_scorer, to_frame


@pytest.fixture(scope="module")
def scorer(postings):
    return build_scorer(postings, n_estimators=30)


def test_to_frame_treats_blanks_as_missing_and_flags_as_ints():
    f = to_frame([{"title": "  ", "description": "earn money", "telecommuting": True}, {}])
    assert f["title"].isna().all()
    assert f.loc[0, "description"] == "earn money"
    assert f["telecommuting"].tolist() == [1, 0]
    assert f["country"].tolist() == ["Unknown", "Unknown"]
    assert set(INPUT_FIELDS) <= set(f.columns)


def test_scorer_ranks_scams_above_real_postings(scorer, raw_postings):
    rows = raw_postings.drop(columns=["job_id", "fraudulent"]).astype(object)
    rows = rows.where(rows.notna(), None).to_dict("records")
    out = scorer.score(rows)
    assert len(out) == len(rows)
    p = np.array([o["fraud_probability"] for o in out])
    y = raw_postings["fraudulent"].to_numpy()
    assert ((0 <= p) & (p <= 1)).all()
    assert p[y == 1].mean() > p[y == 0].mean() + 0.3
    flagged = np.array([o["send_to_review"] for o in out])
    assert y[flagged].mean() > y.mean()


def test_score_explains_with_reasons_and_rules(scorer):
    scam = {
        "title": "Data Entry Clerk",
        "description": "earn money weekly pay data entry work from home no experience needed",
        "industry": "Oil & Energy",
    }
    out = scorer.score([scam])[0]
    assert set(out) == {"fraud_probability", "risk_score", "send_to_review", "reasons", "rules_fired"}
    assert 0 < len(out["reasons"]) <= 3
    assert "high-risk industry" in out["rules_fired"]
    assert "scam phrasing in the text" in out["rules_fired"]


def test_meta_reports_held_out_numbers(scorer, postings):
    m = scorer.meta
    assert m["train_postings"] + m["test_postings"] == len(postings)
    assert 0 <= m["test"]["pr_auc"] <= 1 + 1e-9
    # the cutoff comes from out-of-fold training scores, so on this small synthetic set the held-out
    # queue can come out empty (it did on Python 3.10 in CI); precision is then None, not NaN
    assert 0 <= m["test_review_share"] < 1
    if m["test_review_share"] == 0:
        assert m["test_review_precision"] is None
    else:
        assert 0 <= m["test_review_precision"] <= 1
    assert 0 < scorer.cutoff < 1


def test_save_and_load_round_trip(scorer, tmp_path):
    path = tmp_path / "models" / "scorer.joblib"
    scorer.save(path)
    again = Scorer.load(path)
    post = {"title": "Software Engineer", "company_profile": "company 3 builds things", "has_company_logo": 1}
    assert again.score([post]) == scorer.score([post])
