"""Browser reports using the same scoring and evaluation functions as the CLI."""

import io
import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
import psycopg
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from telecom_churn.metrics import classification_metrics
from telecom_churn.outcomes import evaluate_outcomes, load_outcome_events
from telecom_churn.schema import Prediction, validate_features
from telecom_churn.scoring import retention_list, score_customers


class Evaluation(BaseModel):
    features: str = Field(min_length=1, max_length=10_000_000)
    top_fraction: float = Field(default=0.1, gt=0, le=1)


class Retention(BaseModel):
    scores: list[Prediction] = Field(min_length=1, max_length=1000)
    eligibility: str = Field(min_length=1, max_length=2_000_000)
    capacity: int = Field(default=100, ge=1)
    cooldown_days: int = Field(default=14, ge=0)


class Outcomes(BaseModel):
    data_end: date


def reports_router(authenticate, get_bundle, data_dir: Path, database_url: str | None):
    router = APIRouter(prefix="/api/v1", dependencies=[Depends(authenticate)])

    @router.post("/evaluate")
    def evaluate(body: Evaluation, bundle=Depends(get_bundle)):
        try:
            frame = validate_features(
                pd.read_csv(io.StringIO(body.features), dtype={"customer_id": str}), labeled=True
            )
            scores = score_customers(frame, bundle)
            meta = bundle["metadata"]
            metrics = classification_metrics(
                frame["churn"], scores["risk_score"], meta["thresholds"]["high"], body.top_fraction
            )
            return {"model_version": meta["model_version"], "metrics": metrics}
        except (ValueError, KeyError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @router.post("/retention-list")
    def retention(body: Retention):
        scores = pd.DataFrame([row.model_dump(mode="json") for row in body.scores])
        try:
            eligibility = pd.read_csv(io.StringIO(body.eligibility), dtype={"customer_id": str})
            result = retention_list(scores, eligibility, body.capacity, body.cooldown_days)
        except (ValueError, KeyError) as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"rows": len(result), "csv": result.to_csv(index=False)}

    @router.post("/evaluate-outcomes")
    def outcomes(body: Outcomes):
        if not database_url:
            raise HTTPException(409, "请先配置历史评分数据库")
        source = data_dir / "bundled"
        try:
            manifest = json.loads((source / "metadata.json").read_text())
            coverage = manifest.get("data_end_exclusive")
            if coverage and body.data_end.isoformat() > coverage:
                raise ValueError(f"数据截止日期不能晚于 {coverage}")
            report, _ = evaluate_outcomes(database_url, load_outcome_events(source), body.data_end)
            return report
        except FileNotFoundError as exc:
            raise HTTPException(409, "历史事件数据不可用") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except psycopg.Error as exc:
            raise HTTPException(503, "历史评分数据库不可用") from exc

    @router.post("/demo")
    def demo():
        sample = Path(os.getenv("CHURN_SAMPLE_PATH", "tests/data")).resolve()
        if not sample.is_dir():
            raise HTTPException(409, "演示样本不可用")
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "data").mkdir()
            (root / "data/bundled").symlink_to(sample, target_is_directory=True)
            subprocess.run(
                [sys.executable, "-m", "telecom_churn.cli", "demo"],
                cwd=root,
                check=True,
                timeout=180,
            )
            buffer = io.BytesIO()
            with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
                for path in sorted((root / "reports").glob("*")):
                    archive.write(path, path.relative_to(root))
                for name in ("request.json", "latest.csv", "eligibility.csv", "features.csv"):
                    archive.write(root / "data" / name, name)
            return Response(buffer.getvalue(), media_type="application/zip")

    return router
