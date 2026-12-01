import numpy as np
from fastapi.testclient import TestClient

from telecom_churn.api import create_app
from telecom_churn.scoring import score_customers


def test_api_predictions_equal_batch(model_dir, payload, latest, bundle):
    with TestClient(create_app(model_dir)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200
        assert client.get("/").status_code == 200
        assert client.get("/static/app.js").status_code == 200
        response = client.post("/api/v1/predict", json=payload)
        assert response.status_code == 200
        assert response.headers["X-Request-ID"]
        expected = score_customers(latest.head(3), bundle)
        np.testing.assert_allclose(
            [row["risk_score"] for row in response.json()], expected["risk_score"]
        )
        assert (
            client.get("/api/v1/model").json()["model_version"]
            == bundle["metadata"]["model_version"]
        )


def test_authentication(model_dir, payload):
    with TestClient(create_app(model_dir, api_key="test-secret")) as client:
        assert client.post("/api/v1/predict", json=payload).status_code == 401
        assert client.get("/api/v1/model").status_code == 401
        assert (
            client.post(
                "/api/v1/predict", json=payload, headers={"X-API-Key": "test-secret"}
            ).status_code
            == 200
        )
        assert client.get("/health").status_code == 200


def test_unavailable_model(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503


def test_invalid_payloads(model_dir, payload):
    with TestClient(create_app(model_dir)) as client:
        assert client.post("/api/v1/predict", json={"customers": []}).status_code == 422
        duplicate = {"customers": payload["customers"] * 2}
        assert client.post("/api/v1/predict", json=duplicate).status_code == 422
        assert (
            client.post(
                "/api/v1/predict", json={"customers": payload["customers"] * 334}
            ).status_code
            == 422
        )
        payload["customers"][0]["churn"] = 1
        assert client.post("/api/v1/predict", json=payload).status_code == 422


def test_production_requires_auth(monkeypatch, tmp_path):
    import pytest

    monkeypatch.setenv("CHURN_ENV", "production")
    with pytest.raises(ValueError, match="CHURN_API_KEY"):
        create_app(tmp_path, api_key="")


def test_browser_workflow(raw_dir, tmp_path, payload):
    import shutil
    import time

    data_dir = tmp_path / "data"
    shutil.copytree(raw_dir, data_dir / "bundled")
    headers = {"X-API-Key": "test-secret"}

    def wait_for_job(client, job_id):
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            state = client.get("/api/v1/workflow", headers=headers).json()
            job = state["job"]
            assert job["id"] == job_id
            if job["status"] != "running":
                assert job["status"] == "succeeded", job
                return state
            time.sleep(0.025)
        raise AssertionError("Workflow job timed out")

    app = create_app(tmp_path / "artifacts", api_key="test-secret", data_dir=data_dir)
    with TestClient(app) as client:
        assert client.get("/ready").status_code == 503
        assert client.post("/api/v1/workflow/features", json={}).status_code == 401
        assert client.post("/api/v1/workflow/train", json={}, headers=headers).status_code == 409
        build = client.post("/api/v1/workflow/features", json={}, headers=headers)
        assert build.status_code == 202
        state = wait_for_job(client, build.json()["id"])
        assert state["feature_source"] == "web"
        assert state["job"]["result"]["rows"] > 0

        fit = client.post("/api/v1/workflow/train", json={"algorithm": "logistic"}, headers=headers)
        assert fit.status_code == 202
        state = wait_for_job(client, fit.json()["id"])
        version = state["job"]["result"]["model_version"]
        assert client.get("/ready").json()["model_version"] == version

        response = client.post("/api/v1/monitor", json=payload, headers=headers)
        assert response.status_code == 200
        assert response.json()["model_version"] == version
        assert response.json()["rows"] == 3
        assert response.json()["small_sample"] is True
        assert response.json()["features"]
        duplicate = {"customers": payload["customers"] * 2}
        assert client.post("/api/v1/monitor", json=duplicate, headers=headers).status_code == 422


def test_production_disables_background_jobs(monkeypatch, model_dir, tmp_path):
    monkeypatch.setenv("CHURN_ENV", "production")
    with TestClient(create_app(model_dir, api_key="secret", data_dir=tmp_path)) as client:
        headers = {"X-API-Key": "secret"}
        state = client.get("/api/v1/workflow", headers=headers).json()
        assert state["enabled"] is False
        for action in ("features", "train"):
            assert (
                client.post(f"/api/v1/workflow/{action}", json={}, headers=headers).status_code
                == 403
            )


def test_unkeyed_workflow_requires_local_browser(monkeypatch, tmp_path):
    monkeypatch.setenv("CHURN_ENV", "development")
    app = create_app(tmp_path / "artifacts", api_key="", data_dir=tmp_path)
    with TestClient(app, base_url="http://external.example", client=("127.0.0.1", 5000)) as client:
        assert client.post("/api/v1/workflow/features", json={}).status_code == 403
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000)) as client:
        assert client.post("/api/v1/workflow/features", json={}).status_code == 409
