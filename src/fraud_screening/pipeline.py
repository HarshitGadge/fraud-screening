"""End-to-end run: split, rules, cross-validation, one test evaluation, review budgets."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import __version__
from .data import normalise_text
from .evaluate import at_budget, ranking_metrics
from .features import Featurizer
from .models import MODEL_NAMES, make_model
from .rules import score_rules
from .split import grouped_folds, grouped_split

BUDGETS = (0.02, 0.05, 0.10)


def fraud_sharing_description(df: pd.DataFrame) -> int:
    """Fraud postings whose description opening (first 300 chars, case/punctuation ignored) matches another posting."""
    key = df["description"].map(normalise_text)
    return int(((df["fraudulent"] == 1) & (key.map(key.value_counts()) > 1)).sum())


def run(
    df: pd.DataFrame,
    seed: int = 42,
    n_folds: int = 5,
    n_estimators: int = 400,
    featurizer_kwargs: dict | None = None,
) -> tuple[dict, dict]:
    """Return (metrics, artifacts). Metrics are plain JSON-ready numbers; artifacts hold fitted objects."""
    fk = featurizer_kwargs or {}
    train, test = grouped_split(df, seed=seed)

    rules_train, _ = score_rules(train)

    cv: dict[str, list[dict]] = {m: [] for m in MODEL_NAMES}
    for tr_i, va_i in grouped_folds(train, seed=seed, n_splits=n_folds):
        tr, va = train.iloc[tr_i], train.iloc[va_i]
        fz = Featurizer(**fk).fit(tr)
        Xtr, Xva = fz.transform(tr), fz.transform(va)
        for m in MODEL_NAMES:
            p = make_model(m, seed, n_estimators).fit(Xtr, tr.fraudulent).predict_proba(Xva)[:, 1]
            cv[m].append(ranking_metrics(va.fraudulent, p))
    cv_summary = {
        m: {
            f"{k}_{stat}": float(fn([f[k] for f in folds]))
            for k in ("roc_auc", "pr_auc")
            for stat, fn in (("mean", np.mean), ("sd", np.std))
        }
        for m, folds in cv.items()
    }
    best = max(MODEL_NAMES, key=lambda m: cv_summary[m]["pr_auc_mean"])

    fz = Featurizer(**fk).fit(train)
    Xtr, Xte = fz.transform(train), fz.transform(test)
    final = {m: make_model(m, seed, n_estimators).fit(Xtr, train.fraudulent) for m in MODEL_NAMES}
    p_test = {m: mod.predict_proba(Xte)[:, 1] for m, mod in final.items()}
    y = test.fraudulent.values
    test_metrics = {m: ranking_metrics(y, p) for m, p in p_test.items()}

    # Same logistic regression on a plain random split, to show how much leakage inflates results.
    r_tr, r_te = train_test_split(df, test_size=0.2, stratify=df.fraudulent, random_state=seed)
    r_fz = Featurizer(**fk).fit(r_tr)
    p_rand = (
        make_model("logistic_regression", seed)
        .fit(r_fz.transform(r_tr), r_tr.fraudulent)
        .predict_proba(r_fz.transform(r_te))[:, 1]
    )

    rules_test, _ = score_rules(test)
    anyrule = rules_test.loc["ANY rule fires"]

    metrics = {
        "version": __version__,
        "seed": seed,
        "data": {
            "postings": len(df),
            "fraud": int(df.fraudulent.sum()),
            "posters": int(df.poster.nunique()),
            "fraud_sharing_description_opening": fraud_sharing_description(df),
            "train_postings": len(train),
            "train_fraud": int(train.fraudulent.sum()),
            "test_postings": len(test),
            "test_fraud": int(test.fraudulent.sum()),
        },
        "rules_train": rules_train.reset_index().to_dict(orient="records"),
        "cv": cv_summary,
        "selected_model": best,
        "test": test_metrics,
        "leakage": {
            "random_split_logistic_regression": ranking_metrics(r_te.fraudulent, p_rand),
            "grouped_split_logistic_regression": test_metrics["logistic_regression"],
        },
        "budgets": {f"top_{round(s * 100)}pct": at_budget(y, p_test[best], s) for s in BUDGETS},
        "rules_vs_model": {
            "rules_any": {
                "reviews": int(anyrule.flagged),
                "precision": float(anyrule.precision),
                "recall": float(anyrule.recall),
            },
            "model_same_volume": at_budget(y, p_test[best], float(anyrule.flag_rate)),
        },
    }
    artifacts = {
        "train": train,
        "test": test,
        "featurizer": fz,
        "models": final,
        "p_test": p_test,
        "rules_test": rules_test,
    }
    return metrics, artifacts
