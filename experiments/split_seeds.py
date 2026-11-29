"""How much does the test PR-AUC depend on which posters land in the test set?

Refits LightGBM on several grouped splits, with the old poster key (profile, else description)
and with the linked key used now, so a change in the headline can be told apart from luck of
the split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fraud_screening.data import load_postings, normalise_text
from fraud_screening.evaluate import ranking_metrics
from fraud_screening.features import Featurizer
from fraud_screening.models import make_model
from fraud_screening.split import grouped_split


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/fake_job_postings.csv")
    ap.add_argument("--seeds", default="42,0,1,2,3")
    ap.add_argument("--out", default="results/split_seeds.json")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    df = load_postings(args.data, verify=not args.no_verify)
    old_key = np.where(
        df.company_profile.notna(),
        "c:" + df.company_profile.map(normalise_text),
        "d:" + df.description.map(normalise_text),
    )
    keys = {"old_key": old_key, "linked_key": df.poster.to_numpy()}
    rows = []
    for name, key in keys.items():
        frame = df.assign(poster=key)
        for seed in [int(s) for s in args.seeds.split(",")]:
            train, test = grouped_split(frame, seed=seed)
            fz = Featurizer().fit(train)
            est = make_model("lightgbm", seed, 400).fit(fz.transform(train), train.fraudulent)
            p = est.predict_proba(fz.transform(test))[:, 1]
            m = ranking_metrics(test.fraudulent.to_numpy(), p)
            rows.append({"key": name, "seed": seed, "test_fraud": int(test.fraudulent.sum()), **m})
            print(rows[-1], flush=True)
    summary = {
        k: {
            "pr_auc_mean": float(np.mean([r["pr_auc"] for r in rows if r["key"] == k])),
            "pr_auc_min": float(np.min([r["pr_auc"] for r in rows if r["key"] == k])),
            "pr_auc_max": float(np.max([r["pr_auc"] for r in rows if r["key"] == k])),
        }
        for k in keys
    }
    out = {
        "model": "lightgbm",
        "posters": {k: int(len(set(v))) for k, v in keys.items()},
        "runs": rows,
        "summary": summary,
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
