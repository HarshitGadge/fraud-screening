"""Record the exported scorer's held-out numbers and time it on real postings.

Postings are scored one at a time (as the API sees them) and in one batch.

python experiments/score_latency.py --scorer models/scorer.joblib --n 200

Writes results/serving.json, the source of the serving numbers in the README.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from fraud_screening.scorer import INPUT_FIELDS, Scorer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/fake_job_postings.csv")
    ap.add_argument("--scorer", default="models/scorer.joblib")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", default="results/serving.json")
    args = ap.parse_args()

    scorer = Scorer.load(args.scorer)
    df = pd.read_csv(args.data).sample(args.n, random_state=0)[INPUT_FIELDS].astype(object)
    posts = df.where(df.notna(), None).to_dict("records")
    scorer.score(posts[:5])  # warm up

    single = []
    for p in posts:
        start = time.perf_counter()
        scorer.score([p])
        single.append((time.perf_counter() - start) * 1000)
    start = time.perf_counter()
    scorer.score(posts)
    batch = (time.perf_counter() - start) * 1000 / len(posts)
    result = {
        "scorer": scorer.meta,
        "latency": {
            "postings": len(posts),
            "single_ms_median": round(float(np.median(single)), 1),
            "single_ms_p90": round(float(np.percentile(single, 90)), 1),
            "batch_ms_per_posting": round(batch, 2),
        },
    }
    with open(args.out, "w") as f:
        f.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["latency"]))


if __name__ == "__main__":
    main()
