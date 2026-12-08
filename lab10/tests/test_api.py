"""API tests for the FastAPI inference service using TestClient."""

import json

from fastapi.testclient import TestClient
import numpy as np

from lab10.app import app


def test_health_endpoint():
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["model_loaded"] is True


def test_predict_valid_image_and_logging(tmp_path, monkeypatch):
    # Write logs to a temporary file during the test
    log_file = tmp_path / "requests.jsonl"
    monkeypatch.setenv("LAB10_LOG_PATH", str(log_file))

    image = np.full((28, 28), 0.25, dtype=np.float32).tolist()
    with TestClient(app) as client:
        resp = client.post("/predict", json={"image": image})

    assert resp.status_code == 200
    data = resp.json()
    assert len(data["probabilities"]) == 10
    assert np.isclose(sum(data["probabilities"]), 1.0, atol=1e-5)
    assert 0 <= data["predicted_class"] <= 9
    assert 0.0 <= data["confidence"] <= 1.0

    # Verify one request log line was written with required fields
    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    for key in ("time", "input_hash", "prediction", "confidence", "latency_ms"):
        assert key in record


def test_predict_wrong_shape_returns_400():
    bad_image = [[0.0] * 10 for _ in range(10)]
    with TestClient(app) as client:
        resp = client.post("/predict", json={"image": bad_image})
    assert resp.status_code == 400
    assert "Expected image shape" in resp.json()["detail"]


def test_predict_out_of_range_returns_400():
    bad_image = [[2.0] * 28 for _ in range(28)]
    with TestClient(app) as client:
        resp = client.post("/predict", json={"image": bad_image})
    assert resp.status_code == 400
    assert "Pixel values must be in" in resp.json()["detail"]


def test_predict_missing_field_returns_400():
    with TestClient(app) as client:
        resp = client.post("/predict", json={"wrong_key": []})
    assert resp.status_code == 400
    assert "image" in resp.json()["detail"]
