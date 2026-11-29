import io
import json
import urllib.error

import pandas as pd
import pytest

from fraud_screening import llm
from fraud_screening.data import add_derived_columns


def test_format_posting_marks_missing_fields_and_cuts_long_text(raw_postings):
    row = raw_postings.iloc[0].copy()
    row["company_profile"] = None
    row["description"] = "word " * 2000
    text = llm.format_posting(row, max_chars=500)
    assert "Company profile: (missing)" in text
    assert text.endswith("[cut]") and len(text) <= 506


def test_few_shot_messages_alternate_user_and_assistant(raw_postings):
    rows = list(raw_postings.iloc[:3].iterrows())
    msgs = llm.build_messages(rows[0][1], [(rows[1][1], 1), (rows[2][1], 0)])
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert json.loads(msgs[2]["content"])["fraud_probability"] > 0.5
    assert json.loads(msgs[4]["content"])["fraud_probability"] < 0.5


@pytest.mark.parametrize(
    "reply, p",
    [
        ('{"fraud_probability": 0.8, "reason": "no logo"}', 0.8),
        ('```json\n{"fraud_probability": 1.7, "reason": "x"}\n```', 1.0),
        ("Sure! fraud_probability: 0.25 because it looks fine", 0.25),
    ],
)
def test_parse_reply_tolerates_fences_prose_and_out_of_range(reply, p):
    assert llm.parse_reply(reply)[0] == pytest.approx(p)


def test_parse_reply_rejects_replies_without_a_probability():
    with pytest.raises(ValueError):
        llm.parse_reply("I cannot help with that.")


def test_balanced_sample_takes_one_posting_per_poster(raw_postings):
    df = add_derived_columns(raw_postings)
    s = llm.balanced_sample(df, 5, seed=1)
    assert s.fraudulent.sum() == 5 and len(s) == 10
    assert s.poster.is_unique


def test_client_raises_daily_limit_on_per_day_429(monkeypatch):
    def fake_urlopen(req, timeout):
        body = io.BytesIO(b'{"error": {"message": "Rate limit exceeded: free-models-per-day"}}')
        raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, body)

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    client = llm.OpenRouterClient(api_key="test")
    with pytest.raises(llm.DailyLimit):
        client.chat([{"role": "user", "content": "hi"}])


def test_client_reads_text_latency_and_usage(monkeypatch):
    payload = {
        "model": "m",
        "choices": [{"message": {"content": '{"fraud_probability": 0.1}'}}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 9},
    }

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda req, timeout: Resp(json.dumps(payload).encode()))
    reply = llm.OpenRouterClient(api_key="test").chat([{"role": "user", "content": "hi"}])
    assert reply.prompt_tokens == 120 and reply.completion_tokens == 9 and reply.latency_s >= 0
    assert llm.parse_reply(reply.text)[0] == pytest.approx(0.1)


def test_client_needs_a_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        llm.OpenRouterClient()


def test_format_posting_handles_flags():
    row = pd.Series({"has_company_logo": 0, "has_questions": 1, "telecommuting": 0, "title": "Clerk"})
    text = llm.format_posting(row)
    assert "Company logo: no" in text and "Screening questions: yes" in text and "Title: Clerk" in text
