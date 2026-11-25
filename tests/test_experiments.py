import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from telecom_churn.experiments import _run_stage, run_benchmark
from telecom_churn.metrics import classification_metrics, metric_deltas
from telecom_churn.modeling import train
from telecom_churn.profiling import RunProfile, process_peak_rss_bytes, sha256_file


def test_benchmark_runs_in_isolated_processes_without_promoting_model(
    raw_dir, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    production = tmp_path / "artifacts" / "latest.json"
    production.parent.mkdir()
    production.write_text('{"model_version":"keep-serving"}')
    result = run_benchmark(
        raw_dir,
        tmp_path / "experiments",
        "2025-01-01",
        "2025-12-01",
        "2026-02-01",
        "2025-08-01",
        "2025-10-01",
        "lightgbm",
        42,
        0.1,
    )
    manifest = json.loads((result / "manifest.json").read_text())
    metadata = json.loads(Path(manifest["model_metadata"]).read_text())
    assert manifest["status"] == "complete"
    assert all(stage["return_code"] == 0 for stage in manifest["stages"].values())
    assert manifest["feature_sha256"] == sha256_file(result / "features.csv")
    assert manifest["raw_files"]["usage.csv.gz"]["sha256"] == sha256_file(raw_dir / "usage.csv.gz")
    assert manifest["feature_profile"]["rows"] > 0
    assert manifest["training_profile"]["elapsed_seconds"] > 0
    assert production.read_text() == '{"model_version":"keep-serving"}'
    assert set(metadata["test_comparison"]) == {"logistic", "lightgbm"}
    assert "synthetic" in (result / "report.md").read_text()
    assert (result / "train.log").exists()


@pytest.mark.parametrize("failure", [RuntimeError("worker failed"), KeyboardInterrupt()])
def test_failed_or_cancelled_benchmark_records_status(raw_dir, tmp_path, monkeypatch, failure):
    def fail(*args):
        raise failure

    monkeypatch.setattr("telecom_churn.experiments._run_stage", fail)
    with pytest.raises(type(failure)):
        run_benchmark(
            raw_dir,
            tmp_path,
            "2025-01-01",
            "2025-12-01",
            "2026-02-01",
            "2025-08-01",
            "2025-10-01",
            "lightgbm",
            42,
            0.1,
        )
    manifest_path = next(tmp_path.glob("*/manifest.json"))
    manifest = json.loads(manifest_path.read_text())
    assert manifest["status"] == (
        "cancelled" if isinstance(failure, KeyboardInterrupt) else "failed"
    )
    assert manifest["active_stage"] == "build-features"
    assert "finished_at" in manifest
    assert not manifest_path.with_name("report.md").exists()


def test_worker_nonzero_exit_is_not_reported_as_success(raw_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(
        "telecom_churn.experiments._run_stage",
        lambda command, log_path: {"return_code": 2, "log": str(log_path)},
    )
    with pytest.raises(RuntimeError, match="build-features failed"):
        run_benchmark(
            raw_dir,
            tmp_path,
            "2025-01-01",
            "2025-12-01",
            "2026-02-01",
            "2025-08-01",
            "2025-10-01",
            "lightgbm",
            42,
            0.1,
        )
    manifest = json.loads(next(tmp_path.glob("*/manifest.json")).read_text())
    assert manifest["status"] == "failed"
    assert manifest["stages"]["build-features"]["return_code"] == 2


def test_worker_failure_preserves_diagnostics(tmp_path):
    log = tmp_path / "worker.log"
    result = _run_stage([sys.executable, "-c", "print('invalid input'); raise SystemExit(3)"], log)
    assert result["return_code"] == 3
    assert result["elapsed_seconds"] > 0
    assert "invalid input" in log.read_text()


def test_test_labels_do_not_change_selection_or_thresholds(features, tmp_path):
    original = train(features, tmp_path / "original", algorithm="lightgbm")
    changed = features.copy()
    test_mask = changed["snapshot_date"] >= "2025-10-01"
    changed.loc[test_mask, "churn"] = 1 - changed.loc[test_mask, "churn"]
    flipped = train(changed, tmp_path / "flipped", algorithm="lightgbm")
    first, second = (
        json.loads((path / "metadata.json").read_text()) for path in (original, flipped)
    )
    assert first["selected_algorithm"] == second["selected_algorithm"]
    assert first["thresholds"] == second["thresholds"]
    assert first["validation_comparison"] == second["validation_comparison"]
    assert first["test_metrics"] != second["test_metrics"]
    assert first["data_fingerprint"] != second["data_fingerprint"]
    winner = first["selected_algorithm"]
    assert first["test_metrics"] == first["test_comparison"][winner]
    assert (
        first["test_comparison"]["logistic"]["threshold"]
        == first["validation_comparison"]["logistic"]["threshold"]
    )


@pytest.mark.parametrize(
    ("labels", "scores", "threshold"),
    [
        ([0.5, 1], [0.1, 0.9], 0.5),
        ([[0, 1]], [[0.1, 0.9]], 0.5),
        ([0, 1], [0.1, 0.9], float("nan")),
        ([0, 1], [0.1, 0.9], 2),
    ],
)
def test_invalid_metric_inputs_rejected(labels, scores, threshold):
    with pytest.raises(ValueError):
        classification_metrics(labels, scores, threshold)


def test_metric_deltas_handle_zero_and_missing_reference():
    baseline = classification_metrics([0, 1], [0.9, 0.1], 0.5)
    selected = classification_metrics([0, 1], [0.1, 0.9], 0.5)
    deltas = metric_deltas(selected, baseline)
    assert deltas["roc_auc"] == {"absolute": 1, "relative": None}
    assert deltas["recall_at_k"] == {"absolute": 1, "relative": None}
    assert deltas["brier_score"]["absolute"] < 0
    no_positives = classification_metrics([0, 0], [0.2, 0.1], 0.5)
    assert metric_deltas(no_positives, no_positives)["lift_at_k"] == {
        "absolute": None,
        "relative": None,
    }


@pytest.mark.parametrize(
    ("system", "expected"), [("darwin", 2048), ("linux", 2097152), ("win32", None)]
)
def test_peak_rss_units(monkeypatch, system, expected):
    monkeypatch.setattr("telecom_churn.profiling.sys.platform", system)
    monkeypatch.setitem(
        sys.modules,
        "resource",
        SimpleNamespace(
            RUSAGE_SELF=0,
            getrusage=lambda _: SimpleNamespace(ru_maxrss=2048),
        ),
    )
    assert process_peak_rss_bytes() == expected


def test_profile_uses_explicit_memory_scope():
    report = RunProfile().snapshot(100)
    assert report["elapsed_seconds"] > 0
    assert report["rows_per_second"] > 0
    assert report["memory_scope"] == "process_lifetime_high_water_mark"
