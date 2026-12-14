from fastapi.testclient import TestClient

from project.api import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_status_shape():
    r = client.get("/status")
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"tiers", "features", "settings"}
    assert set(body["tiers"]) == {"local", "groq"}


def test_decision_404():
    assert client.get("/decision/does-not-exist").status_code == 404
