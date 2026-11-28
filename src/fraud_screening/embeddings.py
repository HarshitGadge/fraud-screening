"""Use precomputed sentence embeddings (from experiments/embed.py) as model features."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import OneHotEncoder

from .features import CATS, FLAGS, MISS

EMBED_FIELDS = ["title", "company_profile", "description", "requirements", "benefits"]


def load_embeddings(path: str, job_ids) -> np.ndarray:
    """One dense row per posting: the field embeddings side by side, aligned to ``job_ids``."""
    z = np.load(path, allow_pickle=False)
    pos = pd.Series(np.arange(len(z["job_id"])), index=z["job_id"])
    rows = pos.loc[np.asarray(job_ids)].values
    return np.hstack([z[f][rows] for f in EMBED_FIELDS]).astype(np.float32)


class MetadataFeaturizer:
    """The non-text part of the baseline features: one-hot metadata, binary flags, missing-field flags."""

    def __init__(self, min_frequency: int = 20):
        self.min_frequency = min_frequency

    def fit(self, frame: pd.DataFrame) -> MetadataFeaturizer:
        self.onehot_ = OneHotEncoder(handle_unknown="ignore", min_frequency=self.min_frequency).fit(
            frame[CATS].fillna("Missing")
        )
        return self

    def transform(self, frame: pd.DataFrame) -> sparse.csr_matrix:
        num = np.column_stack([frame[FLAGS].values, frame[MISS].isna().values.astype(int)])
        return sparse.hstack([self.onehot_.transform(frame[CATS].fillna("Missing")), sparse.csr_matrix(num)]).tocsr()
