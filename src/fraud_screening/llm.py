"""Score job postings with an instruction-tuned LLM, zero-shot or few-shot.

The model sees the same fields a reviewer would and returns a fraud probability and a short
reason as JSON. Requests go to OpenRouter's OpenAI-compatible chat API; the client is a thin
wrapper over the standard library so the package gains no dependency.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

import numpy as np
import pandas as pd

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl:free"

SYSTEM = (
    "You screen job postings for a job board's trust and safety team. Fake postings are used to "
    "collect personal data or money from applicants. Judge only from the posting. Reply with JSON "
    'only: {"fraud_probability": <number from 0 to 1>, "reason": "<one short sentence>"}.'
)

_FIELDS = [
    ("title", "Title"),
    ("location", "Location"),
    ("department", "Department"),
    ("salary_range", "Salary range"),
    ("employment_type", "Employment type"),
    ("required_experience", "Required experience"),
    ("required_education", "Required education"),
    ("industry", "Industry"),
    ("function", "Function"),
    ("company_profile", "Company profile"),
    ("description", "Description"),
    ("requirements", "Requirements"),
    ("benefits", "Benefits"),
]
_FLAGS = [("has_company_logo", "Company logo"), ("has_questions", "Screening questions"), ("telecommuting", "Remote")]


def format_posting(row: pd.Series, max_chars: int = 2000) -> str:
    """The posting as plain text, long fields cut so every request has a similar size."""
    lines = []
    for col, label in _FLAGS:
        if col in row:
            lines.append(f"{label}: {'yes' if row[col] == 1 else 'no'}")
    for col, label in _FIELDS:
        val = row.get(col)
        if val is None or (isinstance(val, float) and np.isnan(val)) or str(val).strip() == "":
            lines.append(f"{label}: (missing)")
        else:
            clean = re.sub(r"\s+", " ", str(val)).strip()
            lines.append(f"{label}: {clean}")
    text = "\n".join(lines)
    return text if len(text) <= max_chars else text[:max_chars] + " [cut]"


def build_messages(row: pd.Series, examples: list[tuple[pd.Series, int]] | None = None) -> list[dict]:
    """Chat messages for one posting; ``examples`` are (posting, label) pairs shown first."""
    msgs = [{"role": "system", "content": SYSTEM}]
    for ex, label in examples or []:
        msgs.append({"role": "user", "content": format_posting(ex, max_chars=700)})
        verdict = {"fraud_probability": 0.95 if label else 0.05, "reason": "fake" if label else "real"}
        msgs.append({"role": "assistant", "content": json.dumps(verdict)})
    msgs.append({"role": "user", "content": format_posting(row)})
    return msgs


def parse_reply(text: str) -> tuple[float, str]:
    """Pull the probability and reason out of a reply, tolerating code fences and extra prose."""
    m = re.search(r"\{.*\}", text or "", flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            p = float(obj["fraud_probability"])
            if np.isfinite(p):
                return float(min(max(p, 0.0), 1.0)), str(obj.get("reason", ""))[:300]
        except (ValueError, KeyError, TypeError):
            pass
    m = re.search(r"fraud_probability\"?\s*[:=]\s*([0-9.]+)", text or "")
    if m:
        return float(min(max(float(m.group(1)), 0.0), 1.0)), ""
    raise ValueError(f"no fraud_probability in reply: {(text or '')[:120]!r}")


class DailyLimit(RuntimeError):
    """The provider's daily request quota is used up; resume after it resets."""


@dataclass
class Reply:
    text: str
    latency_s: float
    prompt_tokens: int | None
    completion_tokens: int | None
    model: str


class OpenRouterClient:
    def __init__(self, model: str = DEFAULT_MODEL, api_key: str | None = None, timeout: float = 120.0):
        self.model = model
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not self.api_key:
            raise RuntimeError("set OPENROUTER_API_KEY")
        self.timeout = timeout

    def chat(self, messages: list[dict], max_tokens: int = 300, retries: int = 3) -> Reply:
        body = json.dumps(
            {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
        ).encode()
        req = urllib.request.Request(
            OPENROUTER_URL,
            data=body,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        for attempt in range(retries + 1):
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.loads(r.read())
                usage = data.get("usage") or {}
                return Reply(
                    text=data["choices"][0]["message"].get("content") or "",
                    latency_s=time.perf_counter() - t0,
                    prompt_tokens=usage.get("prompt_tokens"),
                    completion_tokens=usage.get("completion_tokens"),
                    model=data.get("model", self.model),
                )
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:300]
                if e.code == 429 and "per-day" in detail:
                    raise DailyLimit(detail) from e
                if e.code in (429, 500, 502, 503) and attempt < retries:
                    time.sleep(10 * (attempt + 1))
                    continue
                raise RuntimeError(f"OpenRouter HTTP {e.code}: {detail}") from e
        raise RuntimeError("unreachable")


def balanced_sample(frame: pd.DataFrame, n_per_class: int, seed: int = 0) -> pd.DataFrame:
    """``n_per_class`` fraud and legitimate postings, at most one per poster.

    One per poster keeps copies of a single scam from filling the sample, so every posting is an
    independent case and plain bootstrap intervals are valid.
    """
    rng = np.random.default_rng(seed)
    parts = []
    for label in (1, 0):
        pool = frame[frame.fraudulent == label]
        pool = pool.iloc[rng.permutation(len(pool))].drop_duplicates("poster")
        if len(pool) < n_per_class:
            raise ValueError(f"only {len(pool)} posters with label {label}")
        parts.append(pool.head(n_per_class))
    out = pd.concat(parts)
    return out.iloc[rng.permutation(len(out))]
