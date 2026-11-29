"""Reason codes: why did this posting get flagged?

Uses TreeSHAP contributions (LightGBM's ``pred_contrib``) for the model score and the SQL rules
for a human-readable second opinion. Each flagged posting gets its top reasons in plain words,
so a reviewer sees "no company profile; text mentions 'data entry'" instead of a bare 0.93.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .features import CATS

_FLAG_WORDS = {
    "telecommuting": ("remote job", "not remote"),
    "has_company_logo": ("has a company logo", "no company logo"),
    "has_questions": ("has screening questions", "no screening questions"),
}
_RULE_WORDS = {
    "r1_no_logo_no_profile": "no logo and no company profile",
    "r2_no_logo_no_screening_qs": "no logo and no screening questions",
    "r3_high_risk_industry": "high-risk industry",
    "r4_remote_entry_no_logo": "remote entry-level job with no logo",
    "r5_low_edu_with_salary_bait": "low education bar with a salary shown",
    "r6_scam_phrasing": "scam phrasing in the text",
}


def describe(feature: str, value: float, is_text: bool = False) -> str:
    """Plain-language label for one feature at this posting's value.

    ``is_text`` marks TF-IDF terms, so a word like "telecommuting" in the text is not mistaken for
    the metadata flag of the same name.
    """
    if is_text:
        return f'text mentions "{feature}"' if value else f'text lacks "{feature}"'
    if feature.startswith("missing_"):
        field = feature.removeprefix("missing_").replace("_", " ")
        return f"no {field}" if value else f"has a {field}"
    if feature in _FLAG_WORDS:
        yes, no = _FLAG_WORDS[feature]
        return yes if value else no
    for c in CATS:
        if feature.startswith(c + "_"):
            level = feature.removeprefix(c + "_")
            label = c.replace("_", " ")
            if level == "infrequent_sklearn":
                return f"rare {label}"
            return f"{label}: {level}" if value else f"{label} is not {level}"
    raise ValueError(f"unknown metadata feature {feature!r}")


def shap_contributions(lgbm, X) -> np.ndarray:
    """TreeSHAP values per feature (last column of LightGBM's output, the bias, is dropped)."""
    contrib = lgbm.booster_.predict(X, pred_contrib=True)
    contrib = contrib.toarray() if hasattr(contrib, "toarray") else np.asarray(contrib)
    return contrib[:, :-1]


def reason_codes(lgbm, X, names, n_text: int, top_k: int = 3) -> list[list[dict]]:
    """Top ``top_k`` features pushing each row toward fraud, with their SHAP value in log-odds.

    ``names`` is the featurizer's column list; the first ``n_text`` of them are TF-IDF terms.
    """
    contrib = shap_contributions(lgbm, X)
    Xd = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    out = []
    for i in range(contrib.shape[0]):
        idx = np.argsort(-contrib[i])[:top_k]
        row = []
        for j in idx:
            if contrib[i, j] > 0:
                name = str(names[j])
                reason = describe(name, Xd[i, j], is_text=j < n_text)
                row.append({"feature": name, "reason": reason, "shap": float(contrib[i, j])})
        out.append(row)
    return out


def rules_fired(flags_row: pd.Series) -> list[str]:
    return [_RULE_WORDS.get(c, c) for c in flags_row.index if re.match(r"r\d+_", c) and bool(flags_row[c])]
