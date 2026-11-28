"""Compare text representations for fraud screening on unseen posters, with poster-level bootstrap CIs.

Candidates
  tfidf_lr, tfidf_lgbm   current baseline: TF-IDF + metadata (tfidf_lgbm is the model in the README)
  emb_<name>_lr          frozen sentence embeddings + metadata, logistic regression
  emb_<name>_lgbm        frozen sentence embeddings + metadata, LightGBM
  hybrid_<name>_lr       TF-IDF + sentence embeddings + metadata, logistic regression
  finetuned              MiniLM fine-tuned end to end (experiments/finetune.py)
  ensemble               rank average of the CV-selected classical model and the fine-tuned model

The classical models are compared by 5-fold CV grouped by poster on the training set; all of them
are then scored once on the held-out test set. Every test number gets a 95% interval from resampling
whole posters, and a paired interval for its difference from tfidf_lgbm.

    python experiments/compare.py --embeddings minilm=emb/minilm.npz --finetuned ft/minilm_ft.npz
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

from fraud_screening.bootstrap import cluster_bootstrap
from fraud_screening.data import load_postings
from fraud_screening.embeddings import MetadataFeaturizer, load_embeddings
from fraud_screening.evaluate import ranking_metrics
from fraud_screening.features import Featurizer
from fraud_screening.models import make_model
from fraud_screening.split import grouped_folds, grouped_split

BASELINE = "tfidf_lgbm"


def build(kind, emb, tr, va, seed, n_estimators):
    """Fit features on ``tr`` only; return (X_tr, X_va, estimator)."""
    if kind.startswith("tfidf") or kind.startswith("hybrid"):
        fz = Featurizer().fit(tr)
        Xtr, Xva = fz.transform(tr), fz.transform(va)
    else:
        mz = MetadataFeaturizer().fit(tr)
        Xtr, Xva = mz.transform(tr), mz.transform(va)
    if emb is not None:
        Xtr = sparse.hstack([Xtr, sparse.csr_matrix(emb(tr))]).tocsr()
        Xva = sparse.hstack([Xva, sparse.csr_matrix(emb(va))]).tocsr()
    if kind.endswith("_lgbm"):
        est = make_model("lightgbm", seed, n_estimators)
    elif kind.startswith("tfidf"):
        est = make_model("logistic_regression", seed)
    else:
        est = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)
    return Xtr, Xva, est


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/fake_job_postings.csv")
    ap.add_argument("--embeddings", action="append", default=[], help="name=path.npz from embed.py")
    ap.add_argument("--finetuned", default=None, help="npz from finetune.py")
    ap.add_argument("--out", default="results/model_comparison.json")
    ap.add_argument("--plot", default="images/model_comparison.png")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-estimators", type=int, default=400)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--mlflow", default=None, help="tracking URI, e.g. sqlite:///mlflow.db")
    args = ap.parse_args()

    df = load_postings(args.data, verify=not args.no_verify)
    train, test = grouped_split(df, seed=args.seed)

    candidates = {"tfidf_lr": None, "tfidf_lgbm": None}
    for spec in args.embeddings:
        name, path = spec.split("=", 1)
        mat = load_embeddings(path, df.job_id.values)
        row = dict(zip(df.job_id.values, range(len(df)), strict=True))

        def emb(frame, mat=mat, row=row):
            return mat[[row[j] for j in frame.job_id.values]]

        candidates[f"emb_{name}_lr"] = emb
        candidates[f"emb_{name}_lgbm"] = emb
        candidates[f"hybrid_{name}_lr"] = emb

    cv, fit_s, infer_ms, p_test = {}, {}, {}, {}
    for kind, emb in candidates.items():
        folds = []
        for tr_i, va_i in grouped_folds(train, seed=args.seed, n_splits=args.folds):
            tr, va = train.iloc[tr_i], train.iloc[va_i]
            Xtr, Xva, est = build(kind, emb, tr, va, args.seed, args.n_estimators)
            folds.append(ranking_metrics(va.fraudulent, est.fit(Xtr, tr.fraudulent).predict_proba(Xva)[:, 1]))
        cv[kind] = {
            "pr_auc_mean": float(np.mean([f["pr_auc"] for f in folds])),
            "pr_auc_sd": float(np.std([f["pr_auc"] for f in folds])),
            "roc_auc_mean": float(np.mean([f["roc_auc"] for f in folds])),
        }
        t0 = time.perf_counter()
        Xtr, Xte, est = build(kind, emb, train, test, args.seed, args.n_estimators)
        est.fit(Xtr, train.fraudulent)
        fit_s[kind] = round(time.perf_counter() - t0, 1)
        t1 = time.perf_counter()
        p_test[kind] = est.predict_proba(Xte)[:, 1]
        infer_ms[kind] = round(1000 * (time.perf_counter() - t1) / len(test), 3)
        print(f"{kind}: CV PR-AUC {cv[kind]['pr_auc_mean']:.3f} ± {cv[kind]['pr_auc_sd']:.3f}", flush=True)

    selected = max(cv, key=lambda k: cv[k]["pr_auc_mean"])
    ft_info = None
    if args.finetuned:
        z = np.load(args.finetuned, allow_pickle=False)
        pos = dict(zip(z["job_id"], z["prob"], strict=True))
        p_test["finetuned"] = np.array([pos[j] for j in test.job_id.values])
        ft_info = json.loads(str(z["info"]))
        # fixed 50/50 rank average, chosen before looking at the test set
        p_test["ensemble"] = (rankdata(p_test[selected]) + rankdata(p_test["finetuned"])) / (2 * len(test))

    boot = cluster_bootstrap(
        test.fraudulent.values, p_test, test.poster.values, BASELINE, n_boot=args.n_boot, seed=args.seed
    )
    result = {
        "seed": args.seed,
        "test_postings": len(test),
        "test_fraud": int(test.fraudulent.sum()),
        "baseline": BASELINE,
        "selected_by_cv": selected,
        "embedding_models": {s.split("=", 1)[0]: str(np.load(s.split("=", 1)[1])["model"]) for s in args.embeddings},
        "cv": cv,
        "fit_seconds": fit_s,
        "infer_ms_per_posting": infer_ms,
        "test": boot,
        "finetuned_info": ft_info,
        "ensemble_parts": [selected, "finetuned"] if args.finetuned else None,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")

    for m, r in boot["models"].items():
        e = r["pr_auc"]
        print(
            f"{m:22s} PR-AUC {e['estimate']:.3f} [{e['ci'][0]:.3f}, {e['ci'][1]:.3f}]  "
            f"diff {e['diff_vs_baseline']:+.3f} [{e['diff_ci'][0]:+.3f}, {e['diff_ci'][1]:+.3f}]  "
            f"recall@5% {r['recall_at_5pct']['estimate']:.3f}"
        )

    if args.plot:
        plot(boot, args.plot)
    if args.mlflow:
        log_mlflow(args, result)


def plot(boot, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = sorted(boot["models"], key=lambda m: boot["models"][m]["pr_auc"]["estimate"])
    est = [boot["models"][m]["pr_auc"]["estimate"] for m in models]
    lo = [e - boot["models"][m]["pr_auc"]["ci"][0] for m, e in zip(models, est, strict=True)]
    hi = [boot["models"][m]["pr_auc"]["ci"][1] - e for m, e in zip(models, est, strict=True)]
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(models) + 1.2))
    colors = ["#888888" if m.startswith("tfidf") else "#4C72B0" for m in models]
    ax.barh(models, est, xerr=[lo, hi], color=colors, capsize=3)
    ax.set_xlabel("PR-AUC on unseen posters (95% CI, posters resampled)")
    ax.set_xlim(0, 1)
    ax.set_title("Text representations for fraud screening")
    plt.tight_layout()
    plt.savefig(path, dpi=120)


def log_mlflow(args, result):
    import mlflow

    mlflow.set_tracking_uri(args.mlflow)
    mlflow.set_experiment("fraud-screening-text-models")
    for m, r in result["test"]["models"].items():
        with mlflow.start_run(run_name=m):
            mlflow.log_params({"model": m, "seed": args.seed, "folds": args.folds, "n_boot": args.n_boot})
            if m in result["cv"]:
                mlflow.log_metrics({f"cv_{k}": v for k, v in result["cv"][m].items()})
                mlflow.log_metric("fit_seconds", result["fit_seconds"][m])
                mlflow.log_metric("infer_ms_per_posting", result["infer_ms_per_posting"][m])
            for k, v in r.items():
                mlflow.log_metric(f"test_{k}", v["estimate"])
                mlflow.log_metric(f"test_{k}_ci_low", v["ci"][0])
                mlflow.log_metric(f"test_{k}_ci_high", v["ci"][1])
            if m == "finetuned" and result["finetuned_info"]:
                info = result["finetuned_info"]
                mlflow.log_params({k: info[k] for k in ("epochs", "max_len", "lr", "pos_weight", "best_epoch")})
                for h in info["history"]:
                    mlflow.log_metric("val_pr_auc", h["val_pr_auc"], step=h["epoch"])


if __name__ == "__main__":
    main()
