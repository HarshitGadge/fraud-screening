import numpy as np
import pandas as pd

from fraud_screening.rules import rule_columns, rule_flags, score_rules


def _posting(**kw):
    base = {
        "job_id": 1,
        "fraudulent": 0,
        "has_company_logo": 1,
        "company_profile": "x",
        "has_questions": 1,
        "industry": "Internet",
        "telecommuting": 0,
        "required_experience": "Mid-Senior level",
        "required_education": "Bachelor's Degree",
        "salary_range": None,
        "description": "build things",
        "benefits": None,
    }
    base.update(kw)
    return base


def test_each_rule_fires_on_its_own_pattern():
    rows = pd.DataFrame(
        [
            _posting(job_id=1),
            _posting(job_id=2, has_company_logo=0, company_profile=None),
            _posting(job_id=3, has_company_logo=0, has_questions=0),
            _posting(job_id=4, industry="Oil & Energy"),
            _posting(job_id=5, telecommuting=1, required_experience="Entry level", has_company_logo=0),
            _posting(job_id=6, required_education="High School or equivalent", salary_range="10-20"),
            _posting(job_id=7, description="Work from home and EARN $500"),
        ]
    )
    flags = rule_flags(rows).set_index("job_id")
    cols = rule_columns(flags)
    assert len(cols) == 6
    assert not flags.loc[1, cols].any()
    assert flags.loc[2, "r1_no_logo_no_profile"]
    assert flags.loc[3, "r2_no_logo_no_screening_qs"]
    assert flags.loc[4, "r3_high_risk_industry"]
    assert flags.loc[5, "r4_remote_entry_no_logo"]
    assert flags.loc[6, "r5_low_edu_with_salary_bait"]
    assert flags.loc[7, "r6_scam_phrasing"]


def test_null_industry_counts_as_not_flagged():
    flags = rule_flags(pd.DataFrame([_posting(industry=None)]))
    assert flags["r3_high_risk_industry"].dtype == bool
    assert not flags["r3_high_risk_industry"].iloc[0]


def test_score_rules_matches_hand_counts(postings):
    table, flags = score_rules(postings)
    cols = rule_columns(flags)
    anyf = flags[cols].any(axis=1)
    y = flags.fraudulent
    row = table.loc["ANY rule fires"]
    assert row.flagged == anyf.sum()
    assert np.isclose(row.precision, y[anyf].mean())
    assert np.isclose(row.recall, y[anyf].sum() / y.sum())
    assert list(table.index) == cols + ["ANY rule fires"]
