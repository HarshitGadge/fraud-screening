import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from fraud_screening.api import create_app  # noqa: E402
from fraud_screening.scorer import build_scorer  # noqa: E402


@pytest.fixture(scope="module")
def client(postings):
    with TestClient(create_app(build_scorer(postings, n_estimators=30))) as c:
        yield c


def test_health_reports_the_model(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model"]["model"] == "lightgbm"


def test_score_one_posting(client):
    r = client.post("/score", json={"title": "Data Entry Clerk", "description": "earn money weekly pay"})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["fraud_probability"] <= 1
    assert isinstance(body["send_to_review"], bool)
    assert "scam phrasing in the text" in body["rules_fired"]


def test_score_batch_keeps_order(client):
    posts = [{"title": "Software Engineer", "has_company_logo": True}, {"description": "data entry work from home"}]
    r = client.post("/score/batch", json=posts)
    assert r.status_code == 200
    assert len(r.json()) == 2
    assert r.json()[1]["rules_fired"] == [
        "no logo and no company profile",
        "no logo and no screening questions",
        "scam phrasing in the text",
    ]


def test_rejects_bad_input(client):
    assert client.post("/score", json={"telecommuting": "sometimes"}).status_code == 422
