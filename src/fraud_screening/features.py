"""TF-IDF text features plus one-hot metadata and missing-field flags."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder

TEXT = ["title", "company_profile", "description", "requirements", "benefits"]
CATS = ["employment_type", "required_experience", "required_education", "industry", "function", "country"]
FLAGS = ["telecommuting", "has_company_logo", "has_questions"]
MISS = ["company_profile", "requirements", "benefits", "salary_range", "department"]


def text_of(frame: pd.DataFrame) -> pd.Series:
    return frame[TEXT].fillna("").agg(" ".join, axis=1)


@dataclass
class Featurizer:
    """Fit on training postings only, then transform any postings into one sparse matrix."""

    min_df: int = 3
    max_features: int = 50_000
    min_frequency: int = 20

    def fit(self, frame: pd.DataFrame) -> Featurizer:
        self.tfidf_ = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=self.min_df,
            max_features=self.max_features,
            sublinear_tf=True,
            stop_words="english",
        ).fit(text_of(frame))
        self.onehot_ = OneHotEncoder(handle_unknown="ignore", min_frequency=self.min_frequency).fit(
            frame[CATS].fillna("Missing")
        )
        return self

    def transform(self, frame: pd.DataFrame) -> sparse.csr_matrix:
        num = np.column_stack([frame[FLAGS].values, frame[MISS].isna().values.astype(int)])
        return sparse.hstack(
            [
                self.tfidf_.transform(text_of(frame)),
                self.onehot_.transform(frame[CATS].fillna("Missing")),
                sparse.csr_matrix(num),
            ]
        ).tocsr()

    def feature_names(self) -> np.ndarray:
        return np.concatenate(
            [
                self.tfidf_.get_feature_names_out(),
                self.onehot_.get_feature_names_out(CATS),
                np.array(FLAGS + [f"missing_{c}" for c in MISS]),
            ]
        )
