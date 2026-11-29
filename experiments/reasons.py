"""Reason codes for the review queue, and a check that they are faithful.

For each posting in the top-5% review queue: the top 3 SHAP reasons in plain words, plus the SQL
rules that fired. Faithfulness: replacing a posting's top-3 reason features with their training
average should drop its risk score much more than replacing 3 random features it actually has.

    python experiments/reasons.py
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from fraud_screening.data import load_postings
from fraud_screening.evaluate import ranking_metrics
from fraud_screening.features import Featurizer
from fraud_screening.models import make_model
from fraud_screening.reasons import reason_codes, rules_fired, shap_contributions
from fraud_screening.rules import rule_flags
from fraud_screening.split import grouped_split


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/fake_job_postings.csv")
    ap.add_argument("--out", default="results/reason_codes.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-estimators", type=int, default=400)
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    df = load_postings(args.data, verify=not args.no_verify)
    train, test = grouped_split(df, seed=args.seed)
    fz = Featurizer().fit(train)
    Xtr, Xte = fz.transform(train), fz.transform(test)
    names = fz.feature_names()
    lgbm = make_model("lightgbm", args.seed, args.n_estimators).fit(Xtr, train.fraudulent)
    p = lgbm.predict_proba(Xte)[:, 1]

    k = int(round(0.05 * len(test)))
    queue = np.argsort(-p, kind="stable")[:k]
    Xq = Xte[queue]
    codes = reason_codes(lgbm, Xq, names, n_text=len(fz.tfidf_.get_feature_names_out()), top_k=3)
    flags = rule_flags(test.iloc[queue]).reset_index(drop=True)

    # faithfulness: ablate top-3 SHAP features vs 3 random non-zero features, to the training mean
    rng = np.random.default_rng(args.seed)
    means = np.asarray(Xtr.mean(axis=0)).ravel()
    contrib = shap_contributions(lgbm, Xq)
    Xd = Xq.toarray()
    drop_top, drop_rand = [], []
    for i in range(len(queue)):
        base = lgbm.predict_proba(Xd[i : i + 1])[:, 1][0]
        top = np.argsort(-contrib[i])[:3]
        nz = np.flatnonzero(Xd[i])
        rand = rng.choice(nz, size=min(3, len(nz)), replace=False)
        for cols, sink in ((top, drop_top), (rand, drop_rand)):
            x = Xd[i : i + 1].copy()
            x[0, cols] = means[cols]
            sink.append(base - lgbm.predict_proba(x)[:, 1][0])

    reason_counts = Counter(r["reason"] for c in codes for r in c)
    rule_counts = Counter(r for i in range(len(flags)) for r in rules_fired(flags.iloc[i]))
    examples = []
    for i in range(5):
        row = test.iloc[queue[i]]
        examples.append(
            {
                "title": str(row.title),
                "fraudulent": int(row.fraudulent),
                "score": float(p[queue[i]]),
                "reasons": [r["reason"] for r in codes[i]],
                "rules_fired": rules_fired(flags.iloc[i]),
            }
        )
    # the top reasons point at one oil-industry campaign; how much of the test PR-AUC does it carry?
    text = (test.company_profile.fillna("") + " " + test.description.fillna("")).str.lower()
    y_te = test.fraudulent.values
    subsets = {
        "all_test_postings": np.ones(len(test), bool),
        "without_aker_solutions_campaign": ~text.str.contains("aker solutions").values,
        "without_oil_and_energy_industry": ~test.industry.eq("Oil & Energy").values,
    }
    campaign_check = {
        name: {
            "postings": int(m.sum()),
            "fraud": int(y_te[m].sum()),
            "pr_auc": ranking_metrics(y_te[m], p[m])["pr_auc"],
        }
        for name, m in subsets.items()
    }

    has_reason = np.mean([len(c) > 0 for c in codes])
    result = {
        "queue_size": k,
        "queue_fraud": int(test.fraudulent.values[queue].sum()),
        "share_with_a_reason": float(has_reason),
        "faithfulness": {
            "mean_score_drop_top3": float(np.mean(drop_top)),
            "mean_score_drop_random3": float(np.mean(drop_rand)),
            "median_score_drop_top3": float(np.median(drop_top)),
            "median_score_drop_random3": float(np.median(drop_rand)),
            "share_top3_drop_bigger": float(np.mean(np.array(drop_top) > np.array(drop_rand))),
        },
        "most_common_reasons": reason_counts.most_common(10),
        "rules_fired_in_queue": rule_counts.most_common(),
        "queue_with_no_rule_fired": int(sum(1 for i in range(len(flags)) if not rules_fired(flags.iloc[i]))),
        "campaign_check": campaign_check,
        "examples": examples,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "examples"}, indent=1))
    for e in examples:
        print(f"{e['score']:.2f} fraud={e['fraudulent']} {e['title'][:50]!r}: {'; '.join(e['reasons'])}")


if __name__ == "__main__":
    main()
