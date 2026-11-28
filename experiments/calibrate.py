"""Calibrate the selected model and pick a review cutoff from the cost of a review vs a missed scam.

Calibrators are fitted on out-of-fold scores from 5-fold CV on the training set (grouped by
poster), so the test set is only used to check the result. Cost scenarios fix a review at 1 unit
and vary what a missed scam costs; the cutoff for each is chosen on the training out-of-fold
probabilities and then applied unchanged to the test set.

Four review policies are compared per scenario: the model's cutoff alone, a fixed top-5% queue, the
SQL rules alone, and the rules plus every posting above a model cutoff learned on top of them. The
policy with the lowest training cost is the one the script recommends; its test cost is reported.

    python experiments/calibrate.py
"""

import argparse
import json
from pathlib import Path

import numpy as np

from fraud_screening.bootstrap import cluster_bootstrap
from fraud_screening.calibration import (
    Calibrator,
    best_threshold,
    brier,
    expected_calibration_error,
    expected_cost,
    reliability_table,
)
from fraud_screening.data import load_postings
from fraud_screening.evaluate import ranking_metrics
from fraud_screening.features import Featurizer
from fraud_screening.models import make_model
from fraud_screening.rules import rule_columns, rule_flags
from fraud_screening.split import grouped_folds, grouped_split

MISS_COSTS = (10, 25, 50, 100)  # in units of one manual review


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/fake_job_postings.csv")
    ap.add_argument("--model", default="lightgbm", choices=["lightgbm", "logistic_regression"])
    ap.add_argument("--out", default="results/calibration.json")
    ap.add_argument("--plot", default="images/calibration.png")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--n-estimators", type=int, default=400)
    ap.add_argument("--save-scores", default=None, help="also write raw OOF/test scores to this .npz")
    args = ap.parse_args()

    df = load_postings(args.data, verify=not args.no_verify)
    train, test = grouped_split(df, seed=args.seed)
    y_tr, y_te = train.fraudulent.values, test.fraudulent.values

    oof = np.zeros(len(train))
    for tr_i, va_i in grouped_folds(train, seed=args.seed):
        tr, va = train.iloc[tr_i], train.iloc[va_i]
        fz = Featurizer().fit(tr)
        est = make_model(args.model, args.seed, args.n_estimators).fit(fz.transform(tr), tr.fraudulent)
        oof[va_i] = est.predict_proba(fz.transform(va))[:, 1]
    fz = Featurizer().fit(train)
    est = make_model(args.model, args.seed, args.n_estimators).fit(fz.transform(train), y_tr)
    raw_te = est.predict_proba(fz.transform(test))[:, 1]

    if args.save_scores:
        np.savez_compressed(
            args.save_scores, oof=oof, y_tr=y_tr, raw_te=raw_te, y_te=y_te, poster_te=test.poster.values
        )
    probs_te = {"raw": raw_te}
    probs_tr = {"raw": oof}
    for method in ("platt", "isotonic"):
        cal = Calibrator(method).fit(oof, y_tr)
        probs_te[method] = cal.transform(raw_te)
        probs_tr[method] = cal.transform(oof)

    calibration = {
        m: {
            "brier": brier(y_te, p),
            "ece": expected_calibration_error(y_te, p),
            "mean_predicted": float(p.mean()),
            "pr_auc": ranking_metrics(y_te, p)["pr_auc"],
            "reliability": reliability_table(y_te, p),
        }
        for m, p in probs_te.items()
    }
    chosen = min(("platt", "isotonic"), key=lambda m: brier(y_tr, probs_tr[m]))  # picked on training OOF

    rules_tr, rules_te = _any_rule(train), _any_rule(test)
    scenarios = []
    for miss in MISS_COSTS:
        t_model = best_threshold(y_tr, probs_tr[chosen], 1.0, miss)
        t_combined = best_threshold(y_tr, probs_tr[chosen], 1.0, miss, always=rules_tr)
        train_cost = {
            "model_cutoff": expected_cost(y_tr, probs_tr[chosen], t_model, 1, miss)["cost_per_1000_postings"],
            "top5pct": _budget_cost(y_tr, oof, 0.05, miss)["cost_per_1000_postings"],
            "rules": expected_cost(y_tr, probs_tr[chosen], np.inf, 1, miss, always=rules_tr)["cost_per_1000_postings"],
            "rules_plus_model": expected_cost(y_tr, probs_tr[chosen], t_combined, 1, miss, always=rules_tr)[
                "cost_per_1000_postings"
            ],
        }
        row = {
            "miss_cost": miss,
            "review_cost": 1,
            "threshold_from_train": t_model,
            "threshold_rules_plus_model": t_combined,
            "threshold_bayes": 1.0 / miss,
            "train_oof_cost_per_1000": train_cost,
            "policy_chosen_on_train": min(train_cost, key=train_cost.get),
            "test": {
                "model_cutoff": expected_cost(y_te, probs_te[chosen], t_model, 1, miss),
                "model_bayes_cutoff": expected_cost(y_te, probs_te[chosen], 1.0 / miss, 1, miss),
                "top5pct": _budget_cost(y_te, raw_te, 0.05, miss),
                "rules": expected_cost(y_te, probs_te[chosen], np.inf, 1, miss, always=rules_te),
                "rules_plus_model": expected_cost(y_te, probs_te[chosen], t_combined, 1, miss, always=rules_te),
                "review_nothing": expected_cost(y_te, probs_te[chosen], np.inf, 1, miss),
            },
        }
        scenarios.append(row)

    # poster-level CI on recall and queue size at the learned cutoff for each scenario
    # poster-level bootstrap of cost per 1000 postings, paired against the rules on their own.
    # The "score" handed to the bootstrap is the review flag; the metric needs the threshold so
    # each policy is encoded as a 0/1 vector and compared on the same resampled posters.
    def cost_metric(miss):
        def fn(y, flag):
            flag = flag.astype(bool)
            return {
                "cost_per_1000": 1000 * (flag.sum() + miss * (y.astype(bool) & ~flag).sum()) / len(y),
                "recall": float(y[flag].sum() / max(y.sum(), 1)),
                "review_share": float(flag.mean()),
            }

        return fn

    for row in scenarios:
        miss = row["miss_cost"]
        flags = {
            "rules": rules_te.astype(float),
            "model_cutoff": (probs_te[chosen] >= row["threshold_from_train"]).astype(float),
            "rules_plus_model": (rules_te | (probs_te[chosen] >= row["threshold_rules_plus_model"])).astype(float),
        }
        b = cluster_bootstrap(
            y_te, flags, test.poster.values, "rules", n_boot=args.n_boot, seed=args.seed, metric_fn=cost_metric(miss)
        )
        row["test_ci"] = b["models"]

    result = {
        "model": args.model,
        "seed": args.seed,
        "chosen_calibrator": chosen,
        "test_postings": len(test),
        "test_fraud": int(y_te.sum()),
        "calibration": calibration,
        "cost_scenarios": scenarios,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    for m, c in calibration.items():
        print(
            f"{m:9s} Brier {c['brier']:.4f}  ECE {c['ece']:.4f}  "
            f"mean p {c['mean_predicted']:.3f}  PR-AUC {c['pr_auc']:.3f}"
        )
    print("chosen calibrator:", chosen)
    for r in scenarios:
        t = r["test"]
        cells = "  ".join(f"{k} {v['cost_per_1000_postings']:.0f}" for k, v in t.items())
        print(f"miss={r['miss_cost']:>3} (train picks {r['policy_chosen_on_train']}): {cells}")
    if args.plot:
        plot(calibration, scenarios, args.plot)


def _any_rule(frame):
    flags = rule_flags(frame)
    return flags[rule_columns(flags)].any(axis=1).to_numpy()


def _budget_cost(y, p, share, miss):
    k = int(round(share * len(p)))
    flag = np.zeros(len(p), bool)
    flag[np.argsort(-p, kind="stable")[:k]] = True
    missed = int((y.astype(bool) & ~flag).sum())
    return {
        "reviews": k,
        "review_share": k / len(y),
        "missed_fraud": missed,
        "precision": float(y[flag].mean()),
        "recall": float(y[flag].sum() / y.sum()),
        "cost_per_1000_postings": 1000 * (k + miss * missed) / len(y),
    }


def plot(calibration, scenarios, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.8))
    ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=1, label="perfectly calibrated")
    for m, c in calibration.items():
        r = c["reliability"]
        ax.plot(
            [b["mean_predicted"] for b in r],
            [b["observed_rate"] for b in r],
            marker="o",
            label=f"{m} (Brier {c['brier']:.3f}, ECE {c['ece']:.3f})",
        )
    for axis in (ax.set_xscale, ax.set_yscale):  # most postings sit near 0, so stretch that end
        axis("symlog", linthresh=0.01)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("mean predicted probability (10 equal-count bins, symlog)")
    ax.set_ylabel("observed fraud rate")
    ax.set_title("Held-out test set: calibration")
    ax.legend(fontsize=8)

    policies = ["model_cutoff", "rules", "rules_plus_model", "top5pct"]
    width = 0.2
    x = np.arange(len(scenarios))
    for i, pol in enumerate(policies):
        bx.bar(x + (i - 1.5) * width, [r["test"][pol]["cost_per_1000_postings"] for r in scenarios], width, label=pol)
    bx.set_xticks(x, [f"miss = {r['miss_cost']}" for r in scenarios])
    bx.set_ylabel("test cost per 1000 postings (1 unit = 1 review)")
    bx.set_title("Review policies, cutoffs learned on training CV")
    bx.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=120)


if __name__ == "__main__":
    main()
