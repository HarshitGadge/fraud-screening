"""Zero-shot and few-shot LLM screening compared with LightGBM on the same postings.

The free OpenRouter tier allows only a few dozen requests a day, so this scores a small
balanced sample of held-out test postings (one per poster) rather than the full test set.
Every reply is appended to ``results/llm_predictions.jsonl`` as it arrives, so a run that hits
the daily limit can be resumed the next day and picks up where it stopped.

Because the sample is half fraud, its PR-AUC is not comparable to the full test set's (4.8%
fraud); the point is the paired comparison with LightGBM on the same postings.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from fraud_screening.bootstrap import cluster_bootstrap
from fraud_screening.data import load_postings
from fraud_screening.evaluate import ranking_metrics
from fraud_screening.features import Featurizer
from fraud_screening.llm import (
    DEFAULT_MODEL,
    DailyLimit,
    OpenRouterClient,
    balanced_sample,
    build_messages,
    parse_reply,
)
from fraud_screening.models import make_model
from fraud_screening.split import grouped_split


def label_metrics(y: np.ndarray, p: np.ndarray, cut: float = 0.5) -> dict[str, float]:
    flag = p >= cut
    tp = int((flag & (y == 1)).sum())
    return {
        "accuracy": float((flag == (y == 1)).mean()),
        "precision": tp / int(flag.sum()) if flag.sum() else float("nan"),
        "recall": tp / int((y == 1).sum()),
    }


def ranking(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    m = ranking_metrics(y, p)
    return {"pr_auc": m["pr_auc"], "roc_auc": m["roc_auc"]}


def load_done(path: Path) -> dict[tuple[int, str], dict]:
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done[(row["job_id"], row["mode"])] = row
    return done


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/fake_job_postings.csv")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--n-per-class", type=int, default=25)
    ap.add_argument("--n-shots", type=int, default=2, help="examples per class in the few-shot prompt")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-requests", type=int, default=100, help="stop after this many API calls in this run")
    ap.add_argument("--predictions", default="results/llm_predictions.jsonl")
    ap.add_argument("--out", default="results/llm_classifier.json")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    df = load_postings(args.data, verify=not args.no_verify)
    train, test = grouped_split(df, seed=args.seed)
    sample = balanced_sample(test, args.n_per_class, seed=args.seed)
    shots = balanced_sample(train, args.n_shots, seed=args.seed)
    examples = [(row, int(row.fraudulent)) for _, row in shots.iterrows()]
    modes = {"zero_shot": None, "few_shot": examples}

    pred_path = Path(args.predictions)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(pred_path)
    client = None
    calls = 0
    stopped = None
    with pred_path.open("a") as fh:
        for mode, ex in modes.items():
            for _, row in sample.iterrows():
                key = (int(row.job_id), mode)
                if key in done and done[key]["status"] == "ok":
                    continue
                if calls >= args.max_requests:
                    stopped = f"request budget of {args.max_requests} used"
                    break
                client = client or OpenRouterClient(args.model)
                calls += 1
                try:
                    reply = client.chat(build_messages(row, ex))
                except DailyLimit as e:
                    stopped = f"daily limit: {e}"
                    break
                rec = {
                    "job_id": key[0],
                    "mode": mode,
                    "label": int(row.fraudulent),
                    "model": reply.model,
                    "latency_s": round(reply.latency_s, 3),
                    "prompt_tokens": reply.prompt_tokens,
                    "completion_tokens": reply.completion_tokens,
                }
                try:
                    rec["fraud_probability"], rec["reason"] = parse_reply(reply.text)
                    rec["status"] = "ok"
                except ValueError:
                    rec["status"] = "unparsed"
                    rec["raw"] = reply.text[:300]
                done[key] = rec
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
            if stopped:
                break
    print(f"made {calls} requests this run")

    need = [(int(j), m) for m in modes for j in sample.job_id]
    missing = [k for k in need if k not in done or done[k]["status"] != "ok"]
    if missing:
        print(
            f"stopped ({stopped or 'unparsed replies'}); "
            f"{len(need) - len(missing)} of {len(need)} scored. Re-run to resume."
        )
        return 0

    fz = Featurizer().fit(train)
    est = make_model("lightgbm", args.seed, 400).fit(fz.transform(train), train.fraudulent)
    y = sample.fraudulent.to_numpy()
    scores = {"lightgbm": est.predict_proba(fz.transform(sample))[:, 1]}
    for mode in modes:
        scores[mode] = np.array([done[(int(j), mode)]["fraud_probability"] for j in sample.job_id])

    boot = cluster_bootstrap(
        y, scores, sample.poster.to_numpy(), "lightgbm", n_boot=args.n_boot, seed=args.seed, metric_fn=ranking
    )
    rows = [done[k] for k in need]
    usage = {}
    for mode in modes:
        r = [x for x in rows if x["mode"] == mode]
        lat = np.array([x["latency_s"] for x in r])
        usage[mode] = {
            "requests": len(r),
            "latency_median_s": float(np.median(lat)),
            "latency_p90_s": float(np.percentile(lat, 90)),
            "prompt_tokens_mean": float(np.mean([x["prompt_tokens"] or 0 for x in r])),
            "completion_tokens_mean": float(np.mean([x["completion_tokens"] or 0 for x in r])),
        }
    out = {
        "llm": args.model,
        "models_reported_by_api": sorted({x["model"] for x in rows}),
        "price_per_request_usd": 0.0,
        "sample": {"postings": len(sample), "fraud": int(y.sum()), "one_per_poster": True, "seed": args.seed},
        "few_shot_examples_per_class": args.n_shots,
        "ranking": boot,
        "at_0_5": {m: label_metrics(y, s) for m, s in scores.items() if m != "lightgbm"},
        "usage": usage,
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({m: boot["models"][m]["pr_auc"] for m in scores}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
