"""Command line: ``fraud-screening train`` for the evaluation, ``fraud-screening export`` for the scorer."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .data import load_postings
from .pipeline import run


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fraud-screening")
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train", help="run the full evaluation and write metrics.json")
    tr.add_argument("--data", default="data/fake_job_postings.csv")
    tr.add_argument("--out", default="results")
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--folds", type=int, default=5)
    tr.add_argument("--n-estimators", type=int, default=400)
    tr.add_argument("--no-verify", action="store_true", help="skip the dataset checksum (other data)")
    tr.add_argument("--save-model", action="store_true", help="also write model.joblib")
    ex = sub.add_parser("export", help="build the scorer used by the API and the demo")
    ex.add_argument("--data", default="data/fake_job_postings.csv")
    ex.add_argument("--out", default="models/scorer.joblib")
    ex.add_argument("--seed", type=int, default=42)
    ex.add_argument("--n-estimators", type=int, default=400)
    ex.add_argument("--no-verify", action="store_true", help="skip the dataset checksum (other data)")
    args = ap.parse_args(argv)
    if args.cmd == "export":
        return export(args)

    start = time.perf_counter()
    df = load_postings(args.data, verify=not args.no_verify)
    metrics, art = run(df, seed=args.seed, n_folds=args.folds, n_estimators=args.n_estimators)
    metrics["runtime_seconds"] = round(time.perf_counter() - start, 1)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    if args.save_model:
        import joblib

        joblib.dump(
            {
                "featurizer": art["featurizer"],
                "model": art["models"][metrics["selected_model"]],
                "model_name": metrics["selected_model"],
            },
            out / "model.joblib",
        )

    b = metrics["budgets"]["top_5pct"]
    t = metrics["test"][metrics["selected_model"]]
    print(f"selected {metrics['selected_model']}: test PR-AUC {t['pr_auc']:.3f}, ROC-AUC {t['roc_auc']:.3f}")
    print(f"top 5% queue: {b['reviews']} reviews, precision {b['precision']:.3f}, recall {b['recall']:.3f}")
    print(f"wrote {out / 'metrics.json'} in {metrics['runtime_seconds']}s")
    return 0


def export(args) -> int:
    from .scorer import build_scorer

    df = load_postings(args.data, verify=not args.no_verify)
    scorer = build_scorer(df, seed=args.seed, n_estimators=args.n_estimators)
    scorer.save(args.out)
    m = scorer.meta
    print(f"held-out PR-AUC {m['test']['pr_auc']:.3f}, ROC-AUC {m['test']['roc_auc']:.3f}")
    queue = f"review cutoff sends {m['test_review_share']:.1%} of held-out postings to review"
    if m["test_review_precision"] is not None:
        queue += f": precision {m['test_review_precision']:.3f}, recall {m['test_review_recall']:.3f}"
    print(queue)
    print(f"wrote {args.out} in {m['build_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
