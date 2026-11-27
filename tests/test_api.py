"""API tests. The agent is replaced with a fake so no AWS calls are made."""
from fastapi.testclient import TestClient

import src.iosa.api.main as api


class FakeAgent:
    def __init__(self, result=None, error=None):
        self.result, self.error = result, error

    def invoke(self, state):
        if self.error:
            raise self.error
        return self.result


def test_health():
    assert TestClient(api.app).get("/health").json() == {"status": "ok"}


def test_query_returns_answer_and_sources(monkeypatch):
    monkeypatch.setattr(api, "agent", FakeAgent(result={
        "answer": "Use lockout tagout [Source 1]",
        "route": "vector",
        "refused": False,
        "retrieved_docs": [{"source": "osha3132.pdf", "page_number": 12, "score": 0.8123}],
    }))
    r = TestClient(api.app).post("/query", json={"query": "How do I isolate a pump?"})
    assert r.status_code == 200
    body = r.json()
    assert body["route"] == "vector"
    assert body["sources"] == [{"source": "osha3132.pdf", "page": 12, "score": 0.812}]


def test_empty_query_rejected():
    r = TestClient(api.app).post("/query", json={"query": "   "})
    assert r.status_code == 422


def test_agent_crash_gives_clean_500(monkeypatch):
    monkeypatch.setattr(api, "agent", FakeAgent(error=RuntimeError("boto3 secret detail")))
    r = TestClient(api.app).post("/query", json={"query": "anything"})
    assert r.status_code == 500
    assert "boto3" not in r.text
