from datetime import date
from pathlib import Path

import pandas as pd
import psycopg

from telecom_churn.features import TABLE_COLUMNS, churned_customers
from telecom_churn.metrics import classification_metrics
from telecom_churn.schema import CHURN_TYPES, HORIZON_DAYS


def ensure_predictions_table(connection: psycopg.Connection) -> None:
    if connection.execute("SELECT to_regclass('churn_predictions')").fetchone()[0] is not None:
        return
    # Serialize schema creation when scoring requests arrive at the same time.
    connection.execute("SELECT pg_advisory_xact_lock(1453712613)")
    connection.execute("""
        CREATE TABLE IF NOT EXISTS churn_predictions (
            customer_id TEXT NOT NULL,
            snapshot_date DATE NOT NULL,
            model_version TEXT NOT NULL,
            region TEXT NOT NULL,
            risk_score DOUBLE PRECISION NOT NULL,
            high_threshold DOUBLE PRECISION NOT NULL,
            PRIMARY KEY (customer_id, snapshot_date, model_version)
        )
    """)


def record_predictions(
    database_url: str, scores: pd.DataFrame, features: pd.DataFrame, high_threshold: float
) -> None:
    context = features[["customer_id", "snapshot_date", "region"]].copy()
    context["snapshot_date"] = pd.to_datetime(context["snapshot_date"]).dt.strftime("%Y-%m-%d")
    rows = scores.merge(context, on=["customer_id", "snapshot_date"], validate="one_to_one")
    rows["high_threshold"] = high_threshold
    columns = [
        "customer_id",
        "snapshot_date",
        "model_version",
        "region",
        "risk_score",
        "high_threshold",
    ]
    rows["snapshot_date"] = pd.to_datetime(rows["snapshot_date"]).dt.date
    with (
        psycopg.connect(database_url, connect_timeout=5) as connection,
        connection.cursor() as cursor,
    ):
        ensure_predictions_table(connection)
        cursor.executemany(
            """
            INSERT INTO churn_predictions
            (customer_id, snapshot_date, model_version, region, risk_score, high_threshold)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (customer_id, snapshot_date, model_version) DO NOTHING
            """,
            rows[columns].itertuples(index=False, name=None),
        )


def load_outcome_events(source: Path) -> pd.DataFrame:
    paths = [source]
    if source.is_dir():
        partitions = sorted(path for path in source.glob("part-*") if path.is_dir())
        paths = []
        for folder in partitions or [source]:
            csv_path = folder / "events.csv"
            paths.append(csv_path if csv_path.is_file() else folder / "events.csv.gz")
    columns = TABLE_COLUMNS["events"]
    events = pd.concat(
        [
            pd.read_csv(path, usecols=columns, dtype={"customer_id": str}, keep_default_na=False)
            for path in paths
        ],
        ignore_index=True,
    )
    events["event_at"] = pd.to_datetime(events["event_at"], format="%Y-%m-%d", errors="raise")
    if events[columns].isna().any().any() or events["customer_id"].str.strip().eq("").any():
        raise ValueError("Outcome events require customer_id, event_at and event_type")
    if not events["event_type"].isin(CHURN_TYPES | {"involuntary_close"}).all():
        raise ValueError("Outcome events contain an unknown event_type")
    return events


def evaluate_outcomes(
    database_url: str, events: pd.DataFrame, data_end: date, top_fraction: float = 0.1
) -> tuple[dict, pd.DataFrame]:
    if not 0 < top_fraction <= 1:
        raise ValueError("top_fraction must be in (0, 1]")
    with psycopg.connect(database_url, connect_timeout=5) as connection:
        ensure_predictions_table(connection)
        result = connection.execute(
            """
            SELECT customer_id, snapshot_date, model_version, region, risk_score, high_threshold
            FROM churn_predictions
            ORDER BY snapshot_date, customer_id, model_version
            """
        )
        rows = pd.DataFrame.from_records(
            result.fetchall(), columns=[col.name for col in result.description]
        )
    rows["snapshot_date"] = pd.to_datetime(rows["snapshot_date"])
    rows["label_end_date"] = rows["snapshot_date"] + pd.Timedelta(days=HORIZON_DAYS)
    rows["churn"] = pd.Series(pd.NA, index=rows.index, dtype="Int8")
    mature = rows["label_end_date"] <= pd.Timestamp(data_end)
    events = events.loc[events["event_at"] < pd.Timestamp(data_end)]
    for cutoff, cohort in rows.loc[mature].groupby("snapshot_date"):
        churned = churned_customers(events, cutoff, cutoff + pd.Timedelta(days=HORIZON_DAYS))
        rows.loc[cohort.index, "churn"] = cohort["customer_id"].isin(churned).astype("Int8")
    rows["label_status"] = mature.map({True: "mature", False: "pending"})

    def metrics(group: pd.DataFrame) -> dict:
        return classification_metrics(
            group["churn"],
            group["risk_score"],
            float(group["high_threshold"].iloc[0]),
            top_fraction,
        )

    models = {}
    for version, group in rows.groupby("model_version"):
        if group["high_threshold"].nunique() != 1:
            raise ValueError(f"Inconsistent high-risk threshold for model {version}")
        labeled = group.loc[group["churn"].notna()]
        models[version] = {
            "predictions": len(group),
            "mature": len(labeled),
            "pending": len(group) - len(labeled),
            "metrics": metrics(labeled) if len(labeled) else None,
            "by_snapshot_date": {
                cutoff.date().isoformat(): metrics(cohort)
                for cutoff, cohort in labeled.groupby("snapshot_date")
            },
            "by_region": {
                region: metrics(segment) for region, segment in labeled.groupby("region")
            },
        }
    return {
        "data_end_exclusive": data_end.isoformat(),
        "horizon_days": HORIZON_DAYS,
        "predictions": len(rows),
        "mature": int(mature.sum()),
        "pending": int((~mature).sum()),
        "models": models,
    }, rows
