"""Load the EMSCAD job postings and add the derived columns every step relies on."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

# The Kaggle copy of EMSCAD ("Real or Fake Job Posting"): 17,880 rows, 866 fraudulent.
EXPECTED_SHA256 = "59253295129d8b6a27607f9904f7d4ddf4dbb0ee35e079c7eb51b58b5e62bf60"
EXPECTED_ROWS = 17_880
EXPECTED_FRAUD = 866

REQUIRED_COLUMNS = [
    "job_id",
    "title",
    "location",
    "department",
    "salary_range",
    "company_profile",
    "description",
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
]


def sha256_of(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def normalise_text(text: object) -> str:
    """Lower-case, collapse non-word runs to one space, keep the first 300 characters."""
    return re.sub(r"\W+", " ", str(text).lower())[:300]


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``country`` and ``poster``.

    A *poster* is the company profile text when present, otherwise the description text.
    Copies of the same scam share a poster, so splitting by poster keeps them on one side.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    df = df.copy()
    df["country"] = df["location"].fillna("").str.split(",").str[0].str.strip().replace("", "Unknown")
    df["poster"] = np.where(
        df["company_profile"].notna(),
        "c:" + df["company_profile"].map(normalise_text),
        "d:" + df["description"].map(normalise_text),
    )
    return df


def load_postings(path: str | Path, verify: bool = True) -> pd.DataFrame:
    """Read the CSV and add derived columns.

    With ``verify=True`` the file must be the exact published dataset (checked by SHA-256),
    so the numbers in the README can be reproduced.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; see data/README.md for how to download it")
    if verify:
        digest = sha256_of(path)
        if digest != EXPECTED_SHA256:
            raise ValueError(
                f"{path} has SHA-256 {digest}, expected {EXPECTED_SHA256}. "
                "Use the Kaggle file, or pass --no-verify to run on other data."
            )
    return add_derived_columns(pd.read_csv(path))
