"""Isolated, auditable experiments that never promote a production model."""

import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from telecom_churn.modeling import write_json
from telecom_churn.profiling import execution_environment, sha256_file


def _save_manifest(path: Path, manifest: dict):
    temporary = path.with_suffix(".tmp")
    write_json(temporary, manifest)
    os.replace(temporary, path)


def _run_stage(command: list[str], log_path: Path) -> dict:
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            return_code = process.wait()
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
    return {
        "command": command,
        "elapsed_seconds": time.perf_counter() - started,
        "return_code": return_code,
        "log": str(log_path),
    }


def render_report(manifest: dict, metadata: dict, feature_metadata: dict) -> str:
    lines = [
        "# Churn experiment report",
        "",
        f"Run: `{manifest['run_id']}`",
        f"Selected model: `{metadata['selected_algorithm']}` (validation AP)",
        "",
        "## Held-out test results",
        "",
        "| Model | ROC AUC | Average precision | Precision@K | Recall@K | Lift@K |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, metrics in metadata["test_comparison"].items():
        values = [
            metrics[key]
            for key in (
                "roc_auc",
                "average_precision",
                "precision_at_k",
                "recall_at_k",
                "lift_at_k",
            )
        ]
        formatted = [f"{value:.6f}" if value is not None else "N/A" for value in values]
        lines.append(f"| {name} | " + " | ".join(formatted) + " |")
    metrics = metadata["test_metrics"]
    delta = metadata["baseline_comparison"]["test_deltas"]["average_precision"]
    lines.extend(
        [
            "",
            f"Top fraction: {metrics['top_fraction']:.1%}; K={metrics['top_k']:,}; "
            f"test snapshots={metrics['rows']:,}; positives={metrics['positives']:,}.",
            f"Selected minus logistic AP: {delta['absolute']:+.6f} (absolute).",
            "",
            "## Runtime",
            "",
            "| Stage | Subprocess wall seconds | Output rows | Process peak RSS (MiB) |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for name, profile in (
        ("build-features", feature_metadata["runtime_profile"]),
        ("train", metadata["runtime_profile"]),
    ):
        peak = profile["process_peak_rss_bytes"]
        memory = f"{peak / 1024**2:.2f}" if peak is not None else "unavailable"
        lines.append(
            f"| {name} | {manifest['stages'][name]['elapsed_seconds']:.3f} | "
            f"{profile['rows']:,} | {memory} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Selection and thresholds use validation data only. Test comparisons are frozen-model diagnostics.",
            "- Top K ranks pooled test snapshots, not unique customers. Monthly results are in model metadata.",
            "- Repeated customer snapshots are correlated; these results do not include confidence intervals.",
            "- RSS is the process lifetime resident-memory high-water mark, including imports and native libraries.",
            "- Each stage runs in a fresh process. Windows RSS is unavailable with this profiler.",
            "- Training rows count the input feature table; wall time includes input loading and artifact writes.",
            "- One local run is not a production capacity or API latency benchmark; OS file caches are not flushed.",
            "- Bundled/fixture data is synthetic; offline ranking metrics do not establish retention or revenue gains.",
            "- Exact commands, input hashes, environment and logs are recorded in manifest.json.",
            "",
        ]
    )
    return "\n".join(lines)


def run_benchmark(
    raw_dir: Path,
    output: Path,
    start: str,
    end: str,
    data_end: str,
    validation_start: str,
    test_start: str,
    algorithm: str,
    seed: int,
    top_fraction: float,
) -> Path:
    if not raw_dir.is_dir():
        raise ValueError(f"Raw data directory does not exist: {raw_dir}")
    if not 0 < top_fraction < 0.5:
        raise ValueError("top_fraction must be between 0 and 0.5")
    raw_dir = raw_dir.resolve()
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8]
    run_dir = output.resolve() / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    features = run_dir / "features.csv"
    artifacts = run_dir / "artifacts"
    manifest_path = run_dir / "manifest.json"
    manifest = {
        "report_schema_version": 1,
        "run_id": run_id,
        "started_at": datetime.now(UTC).isoformat(),
        "status": "running",
        "raw_dir": str(raw_dir),
        "environment": execution_environment(),
        "parameters": {
            "start": start,
            "end": end,
            "data_end_exclusive": data_end,
            "validation_start": validation_start,
            "test_start": test_start,
            "algorithm": algorithm,
            "seed": seed,
            "top_fraction": top_fraction,
        },
        "stages": {},
    }
    _save_manifest(manifest_path, manifest)
    commands = {
        "build-features": [
            "build-features",
            "--raw-dir",
            str(raw_dir),
            "--output",
            str(features),
            "--start",
            start,
            "--end",
            end,
            "--data-end",
            data_end,
        ],
        "train": [
            "train",
            "--features",
            str(features),
            "--artifacts",
            str(artifacts),
            "--validation-start",
            validation_start,
            "--test-start",
            test_start,
            "--algorithm",
            algorithm,
            "--seed",
            str(seed),
            "--top-fraction",
            str(top_fraction),
        ],
    }
    try:
        # Stream input hashing so the benchmark parent does not load large files into memory.
        manifest["raw_files"] = {
            str(path.relative_to(raw_dir)): {
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in sorted(raw_dir.rglob("*"))
            if path.is_file()
            and (path.name.endswith((".csv", ".csv.gz")) or path.name == "metadata.json")
        }
        for name, args in commands.items():
            command = [sys.executable, "-m", "telecom_churn.cli", *args]
            manifest["active_stage"] = name
            manifest["stages"][name] = {"command": command, "status": "running"}
            _save_manifest(manifest_path, manifest)
            result = _run_stage(command, run_dir / f"{name}.log")
            manifest["stages"][name] = result
            _save_manifest(manifest_path, manifest)
            if result["return_code"] != 0:
                raise RuntimeError(f"{name} failed; inspect {result['log']}")
        version = json.loads((artifacts / "latest.json").read_text())["model_version"]
        model_metadata = artifacts / version / "metadata.json"
        metadata = json.loads(model_metadata.read_text())
        feature_metadata = json.loads(features.with_suffix(".metadata.json").read_text())
        manifest.update(
            {
                "model_version": version,
                "model_metadata": str(model_metadata),
                "feature_sha256": sha256_file(features),
                "model_sha256": metadata["model_sha256"],
                "feature_profile": feature_metadata["runtime_profile"],
                "training_profile": metadata["runtime_profile"],
            }
        )
        (run_dir / "report.md").write_text(
            render_report(manifest, metadata, feature_metadata), encoding="utf-8"
        )
        manifest["status"] = "complete"
        manifest.pop("active_stage", None)
    except (Exception, KeyboardInterrupt) as exc:
        manifest["status"] = "cancelled" if isinstance(exc, KeyboardInterrupt) else "failed"
        manifest["error"] = str(exc)
        raise
    finally:
        manifest["finished_at"] = datetime.now(UTC).isoformat()
        _save_manifest(manifest_path, manifest)
    return run_dir
