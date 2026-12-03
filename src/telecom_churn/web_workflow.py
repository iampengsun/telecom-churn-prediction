"""Local browser jobs for building training data and fitting a model."""

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from ipaddress import ip_address
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Annotated, Literal
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from telecom_churn.features import build_dataset, feature_metadata
from telecom_churn.modeling import load_model, train
from telecom_churn.schema import validate_features

logger = logging.getLogger(__name__)


class BuildRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: date = date(2025, 1, 1)
    end: date = date(2025, 12, 1)
    data_end: date = date(2026, 2, 1)


Algorithm = Literal[
    "logistic", "hist_gradient_boosting", "lightgbm", "random_forest", "xgboost", "catboost"
]


class TrainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    validation_start: date = date(2025, 8, 1)
    test_start: date = date(2025, 10, 1)
    algorithm: Algorithm | Annotated[list[Algorithm], Field(min_length=1, max_length=6)] = (
        "lightgbm"
    )
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    top_fraction: float = Field(default=0.1, gt=0, lt=0.5)


def workflow_router(app, authenticate, model_path: Path, data_dir: Path, requires_key: bool):
    router = APIRouter(prefix="/api/v1/workflow", dependencies=[Depends(authenticate)])
    raw_dir = data_dir / "bundled"
    dataset = data_dir / "web-features.zip"
    cli_dataset = data_dir / "features.csv"
    latest = None
    lock = Lock()

    def authorize_job(request: Request):
        if requires_key:
            return
        peer = request.client.host if request.client else ""
        try:
            loopback = ip_address(peer).is_loopback
        except ValueError:
            loopback = False
        if not loopback or request.url.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise HTTPException(403, "无密钥的后台任务只允许从本机访问")

    def availability():
        can_train = not (model_path.is_file() or (model_path / "model.joblib").is_file())
        return {
            "enabled": True,
            "can_build": raw_dir.is_dir(),
            "can_train": can_train,
            "feature_source": (
                "web" if dataset.is_file() else "cli" if cli_dataset.is_file() else None
            ),
        }

    def execute(action, payload):
        if action == "features":
            params = payload.model_dump(mode="json")
            manifest = raw_dir / "metadata.json"
            if manifest.is_file():
                coverage = json.loads(manifest.read_text(encoding="utf-8")).get(
                    "data_end_exclusive"
                )
                if coverage and params["data_end"] > coverage:
                    raise ValueError(f"数据截止日期不能晚于源数据覆盖日期 {coverage}")
            metadata = feature_metadata(raw_dir, **params, labeled=True)
            frame = build_dataset(raw_dir, **params)
            metadata["rows"] = len(frame)
            with TemporaryDirectory(dir=data_dir) as folder:
                staged = Path(folder) / dataset.name
                with ZipFile(staged, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
                    with archive.open("features.csv", "w", force_zip64=True) as output:
                        frame.to_csv(output, index=False)
                    archive.writestr("metadata.json", json.dumps(metadata, ensure_ascii=False))
                staged.replace(dataset)
            return {"rows": len(frame)}

        if dataset.is_file():
            with ZipFile(dataset) as archive, archive.open("features.csv") as source:
                frame = pd.read_csv(source, dtype={"customer_id": str})
                metadata = json.loads(archive.read("metadata.json"))
        else:
            frame = pd.read_csv(cli_dataset, dtype={"customer_id": str})
            sidecar = cli_dataset.with_suffix(".metadata.json")
            metadata = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else None
        output = train(
            validate_features(frame, labeled=True),
            model_path,
            **payload.model_dump(mode="json"),
            source_metadata=metadata,
            compare_baseline=False,
        )
        bundle = load_model(output)
        app.state.bundle = bundle
        return {"model_version": bundle["metadata"]["model_version"]}

    def run(job, payload):
        try:
            result = execute(job["action"], payload)
            outcome = {"status": "succeeded", "result": result}
        except ValueError as exc:
            logger.exception("workflow_job_failed job_id=%s", job["id"])
            outcome = {"status": "failed", "error": str(exc)}
        except Exception:
            logger.exception("workflow_job_failed job_id=%s", job["id"])
            outcome = {"status": "failed", "error": "任务失败，请查看服务日志。"}
        with lock:
            job.update(outcome, finished_at=datetime.now(UTC).isoformat())

    def submit(action, payload):
        nonlocal latest
        with lock:
            if latest and latest["status"] == "running":
                raise HTTPException(409, "已有后台任务运行中")
            settings = availability()
            if action == "features" and not settings["can_build"]:
                raise HTTPException(409, "原始数据目录不可用")
            if action == "train" and not (settings["can_train"] and settings["feature_source"]):
                raise HTTPException(409, "需要可用的训练特征和模型产物目录")
            job = {
                "id": uuid4().hex,
                "action": action,
                "status": "running",
                "started_at": datetime.now(UTC).isoformat(),
            }
            executor: ThreadPoolExecutor = app.state.workflow_executor
            executor.submit(run, job, payload)
            latest = job
            return job.copy()

    @router.get("")
    def status():
        with lock:
            return {**availability(), "job": latest.copy() if latest else None}

    @router.post("/features", status_code=202, dependencies=[Depends(authorize_job)])
    def build(payload: BuildRequest):
        return submit("features", payload)

    @router.post("/train", status_code=202, dependencies=[Depends(authorize_job)])
    def fit(payload: TrainRequest):
        return submit("train", payload)

    return router
