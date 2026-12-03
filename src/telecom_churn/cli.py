import json
import logging
from datetime import date
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from telecom_churn.features import build_dataset, feature_metadata
from telecom_churn.metrics import classification_metrics
from telecom_churn.modeling import load_model, train, write_json
from telecom_churn.monitoring import drift_report
from telecom_churn.outcomes import evaluate_outcomes, load_outcome_events, record_predictions
from telecom_churn.schema import validate_features
from telecom_churn.scoring import retention_list, score_customers

app = typer.Typer(
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    help="Telecom churn training, scoring and monitoring.",
)


# 读取客户编号为字符串的CSV，然后执行统一特征校验。
def read_features(path: Path, labeled: bool = False) -> pd.DataFrame:
    return validate_features(pd.read_csv(path, dtype={"customer_id": str}), labeled=labeled)


# 把风险信号列表序列化为JSON字符串，再保存CSV。
def save_csv(frame: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    out = frame.copy()
    if "risk_signals" in out:
        # 把每个风险信号列表编码成JSON字符串，避免CSV丢失列表结构。
        out["risk_signals"] = out["risk_signals"].map(
            lambda value: json.dumps(value, ensure_ascii=False)
        )
    out.to_csv(path, index=False)


# 同时保存数据来源及构建参数。
@app.command("build-features")
def build_features(
    output: Path = Path("data/features.csv"),
    start: str = "2025-01-01",
    end: str = "2025-12-01",
    data_end: str | None = None,
    labeled: bool = True,
):
    frame = build_dataset(Path("data/bundled"), start, end, data_end, labeled)
    save_csv(frame, output)
    metadata = feature_metadata(Path("data/bundled"), start, end, data_end, labeled)
    metadata["rows"] = len(frame)
    write_json(output.with_suffix(".metadata.json"), metadata)
    # 向终端显示执行结果或输出路径。
    typer.echo(f"{output}: {len(frame)} rows")


# 从特征文件及其元数据发起训练，并打印新模型版本目录。
@app.command("train")
def train_model(
    features: Path = Path("data/features.csv"),
    artifacts: Path = Path("artifacts"),
    validation_start: str = "2025-08-01",
    test_start: str = "2025-10-01",
    algorithm: str = "lightgbm",
    seed: int = 42,
    top_fraction: float = 0.1,
):
    """Compare candidates on validation data and evaluate the selected model on test data."""
    # 把特征CSV后缀改成.metadata.json，找到配套来源记录。
    metadata_path = features.with_suffix(".metadata.json")
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else None
    output = train(
        read_features(features, True),
        artifacts,
        validation_start,
        test_start,
        algorithm,
        seed,
        top_fraction,
        metadata,
    )
    typer.echo(str(output))


# 批量评分入口，将客户风险结果写入指定文件。
@app.command("score")
def score(
    features: Annotated[Path, typer.Option()],
    output: Path = Path("reports/scores.csv"),
    model: Path = Path("artifacts"),
    database_url: Annotated[str | None, typer.Option(envvar="CHURN_DATABASE_URL")] = None,
):
    frame = read_features(features)
    bundle = load_model(model)
    scores = score_customers(frame, bundle)
    if database_url:
        record_predictions(database_url, scores, frame, bundle["metadata"]["thresholds"]["high"])
    save_csv(scores, output)
    typer.echo(str(output))


@app.command("evaluate-outcomes")
def outcome_report(
    data_end: Annotated[
        str, typer.Option(help="Exclusive date through which events are complete.")
    ],
    database_url: Annotated[str, typer.Option(envvar="CHURN_DATABASE_URL")],
    events: Path = Path("data/bundled"),
    output: Path = Path("reports/outcomes.json"),
    labels_output: Path | None = None,
    top_fraction: float = 0.1,
):
    """Evaluate saved predictions once their outcome windows have matured."""
    try:
        cutoff = date.fromisoformat(data_end)
    except ValueError as exc:
        raise typer.BadParameter("Use YYYY-MM-DD for --data-end") from exc
    if cutoff.isoformat() != data_end:
        raise typer.BadParameter("Use YYYY-MM-DD for --data-end")
    outputs = [output.resolve()]
    if labels_output is not None:
        outputs.append(labels_output.resolve())
    if len(outputs) != len(set(outputs)) or events.resolve() in outputs:
        raise typer.BadParameter("Use separate paths for inputs and outputs")
    report, labels = evaluate_outcomes(
        database_url, load_outcome_events(events), cutoff, top_fraction
    )
    if labels_output is not None:
        save_csv(labels, labels_output)
    write_json(output, report)
    typer.echo(str(output))


# 用已有模型评估带成熟标签的数据，不重新训练模型。
@app.command("evaluate")
def evaluate(
    features: Annotated[Path, typer.Option()],
    output: Path = Path("reports/evaluation.json"),
    model: Path = Path("artifacts"),
    top_fraction: float = 0.1,
):
    frame = read_features(features, True)
    bundle = load_model(model)
    scored = score_customers(frame, bundle)
    report = classification_metrics(
        frame["churn"], scored["risk_score"], bundle["metadata"]["thresholds"]["high"], top_fraction
    )
    write_json(output, {"model_version": bundle["metadata"]["model_version"], "metrics": report})
    typer.echo(str(output))


# 用模型保存的训练参考分布生成当前批次的漂移报告。
@app.command("monitor")
def monitor(
    features: Annotated[Path, typer.Option()],
    output: Path = Path("reports/drift.json"),
    model: Path = Path("artifacts"),
):
    bundle = load_model(model)
    report = drift_report(read_features(features), bundle["reference"])
    report["model_version"] = bundle["metadata"]["model_version"]
    write_json(output, report)
    typer.echo(str(output))


# 读取评分及联系资格，导出受容量限制的挽留名单。
@app.command("retention-list")
def export_retention(
    scores: Annotated[Path, typer.Option()],
    eligibility: Annotated[Path, typer.Option()],
    capacity: int = 100,
    output: Path = Path("reports/retention.csv"),
    cooldown_days: int = 14,
):
    scored = pd.read_csv(scores, dtype={"customer_id": str})
    scored["risk_signals"] = scored["risk_signals"].map(json.loads)
    allowed = pd.read_csv(eligibility, dtype={"customer_id": str})
    save_csv(retention_list(scored, allowed, capacity, cooldown_days), output)
    typer.echo(str(output))


# 串联固定数据的特征构建、训练、最新评分、监控和名单导出，不生成原始数据。
@app.command("demo")
def demo(seed: int = 42, algorithm: str = "lightgbm"):
    """Run the integrated data, training, scoring and monitoring workflow."""
    build_features(data_end="2026-02-01")
    train_model(algorithm=algorithm, seed=seed)
    build_features(
        output=Path("data/latest.csv"), start="2026-01-01", end="2026-01-01", labeled=False
    )
    latest = read_features(Path("data/latest.csv"))
    save_csv(latest, Path("data/latest.csv"))
    payload = latest.head(3).copy()
    payload["snapshot_date"] = payload["snapshot_date"].dt.strftime("%Y-%m-%d")
    payload = payload.drop(columns=["churn", "label_end_date"], errors="ignore")
    write_json(Path("data/request.json"), {"customers": payload.to_dict("records")})
    score(Path("data/latest.csv"))
    monitor(Path("data/latest.csv"))
    eligibility = latest[["customer_id"]].copy()
    eligibility["contact_allowed"] = 1
    eligibility["last_contact_at"] = None
    save_csv(eligibility, Path("data/eligibility.csv"))
    export_retention(Path("reports/scores.csv"), Path("data/eligibility.csv"))


# 启动Uvicorn，由应用工厂创建API服务。
@app.command("serve")
def serve(host: str = "127.0.0.1", port: int = 8000):
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    uvicorn.run("telecom_churn.api:create_app", factory=True, host=host, port=port)


if __name__ == "__main__":
    app()
