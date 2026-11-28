"""Fine-tune a small transformer (MiniLM-L6, 22M parameters) as a fraud classifier on CPU.

Uses the same poster-grouped train/test split as the baseline. 20% of training posters are held
out as a validation set to pick the epoch, so the test set is touched once, at the end.

    python experiments/finetune.py --out ft/minilm_ft.npz
"""

import argparse
import json
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from fraud_screening.data import load_postings
from fraud_screening.split import grouped_split


def as_text(frame):
    """Metadata as short words first (so truncation never cuts it), then the text fields."""

    def yn(v):
        return "yes" if v == 1 else "no"

    meta = (
        "logo "
        + frame.has_company_logo.map(yn)
        + " | questions "
        + frame.has_questions.map(yn)
        + " | remote "
        + frame.telecommuting.map(yn)
        + " | profile "
        + frame.company_profile.notna().map(lambda b: "yes" if b else "no")
        + " | "
        + frame.employment_type.fillna("")
        + " | "
        + frame.industry.fillna("")
        + " | "
        + frame.title.fillna("")
    )
    body = frame[["company_profile", "description", "requirements"]].fillna("").agg(" ".join, axis=1)
    return (meta + " [SEP] " + body).tolist()


@torch.no_grad()
def predict(model, tok, texts, max_len, batch_size=64):
    model.eval()
    order = np.argsort([len(t) for t in texts])
    out = np.zeros(len(texts), dtype=np.float32)
    for i in range(0, len(texts), batch_size):
        idx = order[i : i + batch_size]
        enc = tok([texts[j] for j in idx], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        out[idx] = torch.softmax(model(**enc).logits, -1)[:, 1].numpy()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/fake_job_postings.csv")
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--pos-weight", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="debug: use only this many training rows")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    df = load_postings(args.data, verify=args.limit == 0)
    train, test = grouped_split(df, seed=args.seed)
    inner, val = grouped_split(train, seed=args.seed)
    if args.limit:
        inner, val, test = inner.head(args.limit), val.head(args.limit // 4), test.head(args.limit // 4)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2)
    x_inner, y_inner = as_text(inner), inner.fraudulent.values
    x_val, x_test = as_text(val), as_text(test)

    steps = args.epochs * int(np.ceil(len(x_inner) / args.batch_size))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, args.pos_weight]))

    history, best, best_state = [], -1.0, None
    t0 = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        perm = np.random.permutation(len(x_inner))
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i : i + args.batch_size]
            enc = tok(
                [x_inner[j] for j in idx], truncation=True, max_length=args.max_len, padding=True, return_tensors="pt"
            )
            loss = loss_fn(model(**enc).logits, torch.tensor(y_inner[idx]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        p_val = predict(model, tok, x_val, args.max_len)
        ap_val = float(average_precision_score(val.fraudulent, p_val))
        history.append({"epoch": epoch + 1, "val_pr_auc": ap_val, "elapsed_s": round(time.perf_counter() - t0, 1)})
        print(json.dumps(history[-1]), flush=True)
        if ap_val > best:
            best, best_state = ap_val, {k: v.clone() for k, v in model.state_dict().items()}
    train_seconds = time.perf_counter() - t0

    model.load_state_dict(best_state)
    t1 = time.perf_counter()
    p_test = predict(model, tok, x_test, args.max_len)
    infer_ms = 1000 * (time.perf_counter() - t1) / len(x_test)
    print(f"test PR-AUC {average_precision_score(test.fraudulent, p_test):.3f}, {infer_ms:.1f} ms/posting")
    np.savez_compressed(
        args.out,
        job_id=test.job_id.values,
        prob=p_test,
        info=json.dumps(
            {
                "model": args.model,
                "epochs": args.epochs,
                "max_len": args.max_len,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "pos_weight": args.pos_weight,
                "inner_train_postings": len(inner),
                "val_postings": len(val),
                "history": history,
                "best_epoch": int(np.argmax([h["val_pr_auc"] for h in history]) + 1),
                "train_seconds": round(train_seconds, 1),
                "infer_ms_per_posting": round(infer_ms, 2),
                "torch": torch.__version__,
                "threads": torch.get_num_threads(),
            }
        ),
    )


if __name__ == "__main__":
    main()
