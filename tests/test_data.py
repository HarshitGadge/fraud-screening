import pandas as pd
import pytest

from fraud_screening.data import add_derived_columns, load_postings, sha256_of


def test_country_is_first_location_part_and_unknown_when_blank(raw_postings):
    df = add_derived_columns(raw_postings)
    expected = raw_postings.location.fillna("").str.split(",").str[0].str.strip().replace("", "Unknown")
    assert (df.country == expected).all()
    assert "Unknown" in set(df.country)


def test_poster_uses_profile_when_present_else_description():
    df = pd.DataFrame(
        [
            {"company_profile": "ACME, inc", "description": "x"},
            {"company_profile": "acme inc", "description": "y"},
            {"company_profile": None, "description": "Earn $$$ fast"},
        ]
    )
    for c in [
        "job_id",
        "title",
        "location",
        "department",
        "salary_range",
        "requirements",
        "benefits",
        "telecommuting",
        "has_company_logo",
        "has_questions",
        "employment_type",
        "required_experience",
        "required_education",
        "industry",
        "function",
        "fraudulent",
    ]:
        df[c] = None
    out = add_derived_columns(df)
    # case and punctuation differences collapse to the same poster
    assert out.poster[0] == out.poster[1]
    assert out.poster[0].startswith("c:acme inc")
    assert out.poster[2].startswith("d:earn")


def test_missing_columns_are_reported(raw_postings):
    with pytest.raises(ValueError, match="missing columns"):
        add_derived_columns(raw_postings.drop(columns=["industry"]))


def test_checksum_is_enforced(tmp_path, raw_postings):
    p = tmp_path / "postings.csv"
    raw_postings.to_csv(p, index=False)
    with pytest.raises(ValueError, match="SHA-256"):
        load_postings(p)
    df = load_postings(p, verify=False)
    assert len(df) == len(raw_postings)
    assert len(sha256_of(p)) == 64


def test_missing_file_points_to_data_readme(tmp_path):
    with pytest.raises(FileNotFoundError, match="data/README.md"):
        load_postings(tmp_path / "nope.csv")


def test_fraud_sharing_description_counts_only_fraud_with_a_copy(postings):
    from fraud_screening.pipeline import fraud_sharing_description

    df = postings.head(4).copy()
    df["description"] = ["Same, text", "same TEXT", "unique a", "unique b"]
    df["fraudulent"] = [1, 0, 1, 0]
    assert fraud_sharing_description(df) == 1
