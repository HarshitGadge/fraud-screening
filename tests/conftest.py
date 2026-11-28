"""Synthetic postings that look like EMSCAD: same columns, repeat posters, fraud tied to missing fields."""

import numpy as np
import pandas as pd
import pytest

from fraud_screening.data import add_derived_columns

LEGIT_WORDS = "team engineering product customers growth platform analytics design".split()
SCAM_WORDS = "earn money weekly pay data entry work from home no experience needed".split()


def make_postings(n_posters: int = 120, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    job_id = 1
    for poster in range(n_posters):
        fraud = poster % 6 == 0  # about 1 in 6 posters is a scam operation
        has_profile = (rng.random() < 0.25) if fraud else (rng.random() < 0.9)
        profile = f"company {poster} builds things for clients" if has_profile else None
        for _ in range(int(rng.integers(2, 6))):
            words = rng.choice(SCAM_WORDS if fraud else LEGIT_WORDS, size=12)
            rows.append(
                {
                    "job_id": job_id,
                    "title": "Data Entry Clerk" if fraud else "Software Engineer",
                    "location": rng.choice(["US, NY, New York", "GB, LND, London", "AU, NSW, Sydney", None]),
                    "department": None if rng.random() < 0.6 else "Engineering",
                    "salary_range": None if rng.random() < 0.8 else "40000-60000",
                    "company_profile": profile,
                    "description": f"posting from poster {poster} " + " ".join(words),
                    "requirements": None if rng.random() < 0.2 else "requirements text",
                    "benefits": None if rng.random() < 0.4 else "benefits text",
                    "telecommuting": int(fraud and rng.random() < 0.5),
                    "has_company_logo": int(rng.random() < (0.3 if fraud else 0.9)),
                    "has_questions": int(rng.random() < 0.5),
                    "employment_type": rng.choice(["Full-time", "Part-time", None]),
                    "required_experience": rng.choice(["Entry level", "Mid-Senior level", None]),
                    "required_education": rng.choice(["Bachelor's Degree", "High School or equivalent", None]),
                    "industry": rng.choice(["Oil & Energy", "Internet", "Accounting", None]),
                    "function": rng.choice(["Engineering", "Administrative", None]),
                    "fraudulent": int(fraud),
                }
            )
            job_id += 1
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def raw_postings() -> pd.DataFrame:
    return make_postings()


@pytest.fixture(scope="session")
def postings(raw_postings) -> pd.DataFrame:
    return add_derived_columns(raw_postings)
