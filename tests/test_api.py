"""Tests for the FastAPI serving layer, incl. the Prometheus /metrics route.

Runs fully offline, like scripts/check_eval_gate.py: the deterministic ``fake`` LLM backend
(llm.FakeLLM) means no Ollama/OpenAI call, and a throwaway sqlite MLflow store means no tracking
server. Env vars are set BEFORE the app's lifespan reads settings, and get_settings' lru_cache is
cleared, so config doesn't leak across tests.
"""

import pytest
from fastapi.testclient import TestClient

from essential_rag.api import app
from essential_rag.config import get_settings


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Offline, deterministic config — must be set before the lifespan reads settings.
    monkeypatch.setenv("LLM_BACKEND", "fake")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.chdir(tmp_path)  # keep any mlruns/ artifacts out of the repo tree
    get_settings.cache_clear()  # drop config cached by an earlier import/test

    # Entering the context manager runs startup (builds the chain) and shutdown (lifespan).
    with TestClient(app) as c:
        yield c

    get_settings.cache_clear()


def test_metrics_endpoint_is_exposed(client):
    resp = client.get("/metrics")
    assert resp.status_code == 200
    # Prometheus exposition format is text/plain; version=0.0.4
    assert resp.headers["content-type"].startswith("text/plain")


def test_query_is_recorded_in_request_metrics(client):
    r = client.post("/query", json={"question": "What is retrieval augmented generation?"})
    assert r.status_code == 200
    assert r.json()["answer"]  # FakeLLM returns a non-empty answer from retrieved context

    body = client.get("/metrics").text

    # Counter (declared "http_requests", exposed with the _total suffix) recorded the POST /query.
    assert "http_requests_total{" in body
    assert 'method="POST"' in body
    assert 'path="/query"' in body
    assert 'status="200"' in body

    # Latency histogram recorded a sample for the /query route template.
    assert "http_request_duration_seconds_bucket{" in body
    assert 'http_request_duration_seconds_count{path="/query"}' in body


def test_scrape_endpoint_is_not_self_counted(client):
    # /metrics excludes itself, so no series should ever carry path="/metrics".
    client.get("/metrics")
    body = client.get("/metrics").text
    assert 'path="/metrics"' not in body
