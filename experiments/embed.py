"""Encode each posting's text fields with a frozen sentence-embedding model.

Writes one float32 matrix per field (rows follow the CSV order) so the comparison script can
stack them. The encoder is never trained on our labels, so embedding the whole file up front
does not leak test information.

    python experiments/embed.py --model sentence-transformers/all-MiniLM-L6-v2 --out emb/minilm.npz
"""

import argparse
import time

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

FIELDS = ["title", "company_profile", "description", "requirements", "benefits"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/fake_job_postings.csv")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-seq-length", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    enc = SentenceTransformer(args.model, device="cpu")
    enc.max_seq_length = args.max_seq_length
    out, start = {}, time.perf_counter()
    for f in FIELDS:
        text = df[f].fillna("").astype(str).tolist()
        # empty fields get a zero vector; the missing-field flags already carry that signal
        mask = np.array([bool(t.strip()) for t in text])
        vec = np.zeros((len(df), enc.get_sentence_embedding_dimension()), dtype=np.float32)
        idx = np.flatnonzero(mask)
        vec[idx] = enc.encode(
            [text[i] for i in idx], batch_size=args.batch_size, normalize_embeddings=True, show_progress_bar=False
        ).astype(np.float32)
        out[f] = vec
        print(f"{f}: {mask.sum()} non-empty, {time.perf_counter() - start:.0f}s elapsed", flush=True)
    np.savez_compressed(
        args.out, job_id=df["job_id"].values, model=args.model, max_seq_length=args.max_seq_length, **out
    )
    print(f"wrote {args.out} in {time.perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
