"""Score new postings one at a time: the model behind the API and the demo.

``build_scorer`` trains on the training posters only, so the held-out numbers it reports are
honest. It fits an isotonic calibrator on out-of-fold scores, so a score reads as a probability,
and sets the review cutoff at the score that would put 5% of training postings in the queue.
``Scorer.score`` takes postings as plain dicts (any missing field counts as empty) and returns
the probability, whether the posting goes to review, the top reasons and the rules that fire.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .calibration import Calibrator
from .data import REQUIRED_COLUMNS
from .evaluate import ranking_metrics
from .features import Featurizer
from .models import make_model
from .reasons import reason_codes, rules_fired
from .rules import rule_flags
from .split import grouped_folds, grouped_split

INPUT_FIELDS = [c for c in REQUIRED_COLUMNS if c not in ("job_id", "fraudulent")]
FLAG_FIELDS = ("telecommuting", "has_company_logo", "has_questions")


def to_frame(postings: list[dict]) -> pd.DataFrame:
    """Postings as the pipeline expects them: every field present, blanks as missing, flags as 0/1."""
    rows = []
    for i, p in enumerate(postings):
        row = {}
        for c in INPUT_FIELDS:
            v = p.get(c)
            if c in FLAG_FIELDS:
                row[c] = int(bool(v))
            else:
                row[c] = None if v is None or (isinstance(v, str) and not v.strip()) else str(v)
        row["job_id"] = i
        row["fraudulent"] = 0
        rows.append(row)
    frame = pd.DataFrame(rows, columns=REQUIRED_COLUMNS)
    frame["country"] = frame["location"].fillna("").str.split(",").str[0].str.strip().replace("", "Unknown")
    return frame


@dataclass
class Scorer:
    featurizer: Featurizer
    model: object
    calibrator: Calibrator
    cutoff: float
    meta: dict = field(default_factory=dict)

    def score(self, postings: list[dict], top_k: int = 3) -> list[dict]:
        frame = to_frame(postings)
        X = self.featurizer.transform(frame)
        raw = self.model.predict_proba(X)[:, 1]
        prob = self.calibrator.transform(raw)
        names = self.featurizer.feature_names()
        reasons = reason_codes(self.model, X, names, n_text=len(self.featurizer.tfidf_.vocabulary_), top_k=top_k)
        flags = rule_flags(frame).set_index("job_id")
        return [
            {
                "fraud_probability": float(prob[i]),
                "risk_score": float(raw[i]),
                "send_to_review": bool(raw[i] >= self.cutoff),
                "reasons": [r["reason"] for r in reasons[i]],
                "rules_fired": rules_fired(flags.loc[i]),
            }
            for i in range(len(frame))
        ]

    def save(self, path: str | Path) -> None:
        import joblib

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> Scorer:
        import joblib

        return joblib.load(path)


def build_scorer(df: pd.DataFrame, seed: int = 42, n_estimators: int = 400, budget: float = 0.05) -> Scorer:
    """Train LightGBM on the training posters, calibrate on out-of-fold scores, check on test posters."""
    start = time.perf_counter()
    train, test = grouped_split(df, seed=seed)
    y_tr = train.fraudulent.values

    oof = np.zeros(len(train))
    for tr_i, va_i in grouped_folds(train, seed=seed):
        tr, va = train.iloc[tr_i], train.iloc[va_i]
        fz = Featurizer().fit(tr)
        est = make_model("lightgbm", seed, n_estimators).fit(fz.transform(tr), tr.fraudulent)
        oof[va_i] = est.predict_proba(fz.transform(va))[:, 1]

    fz = Featurizer().fit(train)
    model = make_model("lightgbm", seed, n_estimators).fit(fz.transform(train), y_tr)
    calibrator = Calibrator("isotonic").fit(oof, y_tr)
    cutoff = float(np.quantile(oof, 1 - budget))

    y_te = test.fraudulent.values
    raw_te = model.predict_proba(fz.transform(test))[:, 1]
    flagged = raw_te >= cutoff
    meta = {
        "version": __version__,
        "model": "lightgbm",
        "seed": seed,
        "train_postings": len(train),
        "test_postings": len(test),
        "test": ranking_metrics(y_te, raw_te),
        "review_budget": budget,
        "test_review_share": float(flagged.mean()),
        # None, not NaN, when undefined, so the metadata stays valid JSON for the API's /health
        "test_review_precision": float(y_te[flagged].mean()) if flagged.any() else None,
        "test_review_recall": float(y_te[flagged].sum() / y_te.sum()) if y_te.sum() else None,
        "build_seconds": round(time.perf_counter() - start, 1),
    }
    return Scorer(fz, model, calibrator, cutoff, meta)
