from datetime import date

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from telecom_churn.api import create_app
from telecom_churn.outcomes import evaluate_outcomes
from telecom_churn.scoring import score_customers


def test_api_predictions_equal_batch(model_dir, payload, latest, bundle):
    with TestClient(create_app(model_dir)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200
        for path in ("/", "/static/style.css", "/static/app.js"):
            response = client.get(path)
            assert response.status_code == 200
            assert response.headers["Cache-Control"] == "no-store"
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


def test_api_records_predictions_and_evaluates_mature_windows(
    model_dir, payload, prediction_database, monkeypatch
):
    monkeypatch.setenv("CHURN_DATABASE_URL", prediction_database)
    customers = payload["customers"]
    for row in customers:
        row["snapshot_date"] = "2025-12-01"
    customers.append({**customers[0], "snapshot_date": "2025-12-03"})
    with TestClient(create_app(model_dir)) as client:
        response = client.post("/api/v1/predict", json=payload)
        assert response.status_code == 200
        assert client.post("/api/v1/predict", json=payload).status_code == 200

    events = pd.DataFrame(
        {
            "customer_id": [row["customer_id"] for row in customers[:3]],
            "event_at": pd.to_datetime(["2025-12-01", "2025-12-31", "2025-12-15"]),
            "event_type": ["port_out", "voluntary_close", "involuntary_close"],
        }
    )
    report, rows = evaluate_outcomes(prediction_database, events, date(2026, 1, 1))
    assert (report["predictions"], report["mature"], report["pending"]) == (4, 3, 1)
    version = response.json()[0]["model_version"]
    assert report["models"][version]["by_snapshot_date"]["2025-12-01"]["positives"] == 1
    assert report["models"][version]["by_region"][customers[0]["region"]]["positives"] == 1
    assert rows.loc[rows["label_status"] == "pending", "churn"].isna().all()
    stored = rows.set_index(["customer_id", "snapshot_date"])["risk_score"]
    for prediction in response.json():
        key = (prediction["customer_id"], pd.Timestamp(prediction["snapshot_date"]))
        assert stored.loc[key] == prediction["risk_score"]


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


@pytest.mark.parametrize(
    "algorithms",
    [
        "lightgbm",
        ["lightgbm", "random_forest", "logistic", "hist_gradient_boosting", "xgboost", "catboost"],
    ],
)
def test_browser_workflow(raw_dir, tmp_path, payload, algorithms):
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

        fit = client.post("/api/v1/workflow/train", json={"algorithm": algorithms}, headers=headers)
        assert fit.status_code == 202
        state = wait_for_job(client, fit.json()["id"])
        meta = client.get("/api/v1/model", headers=headers).json()
        comparison = meta["validation_comparison"]
        assert set(comparison) == set([algorithms] if isinstance(algorithms, str) else algorithms)
        assert meta["selected_algorithm"] == max(
            comparison, key=lambda n: comparison[n]["average_precision"]
        )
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


def test_workflow_with_missing_data(model_dir, tmp_path):
    with TestClient(create_app(model_dir, api_key="secret", data_dir=tmp_path)) as client:
        headers = {"X-API-Key": "secret"}
        state = client.get("/api/v1/workflow", headers=headers).json()
        assert state["enabled"]
        assert not state["can_build"]
        assert client.post("/api/v1/workflow/features", json={}, headers=headers).status_code == 409


def test_unkeyed_workflow_requires_local_browser(tmp_path):
    app = create_app(tmp_path / "artifacts", api_key="", data_dir=tmp_path)
    with TestClient(app, base_url="http://external.example", client=("127.0.0.1", 5000)) as client:
        assert client.post("/api/v1/workflow/features", json={}).status_code == 403
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000)) as client:
        assert client.post("/api/v1/workflow/features", json={}).status_code == 409
