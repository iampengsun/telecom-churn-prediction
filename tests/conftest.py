import os
from pathlib import Path
from uuid import uuid4

import pandas as pd
import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from telecom_churn.features import build_dataset
from telecom_churn.modeling import load_model, train


@pytest.fixture
def prediction_database():
    url = os.getenv("CHURN_TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set CHURN_TEST_DATABASE_URL to run PostgreSQL integration tests")
    schema = sql.Identifier(f"churn_test_{uuid4().hex}")
    with psycopg.connect(url, autocommit=True, connect_timeout=5) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(schema))
        try:
            yield make_conninfo(url, options=f"-c search_path={schema.string}")
        finally:
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(schema))


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("raw")
    # 固定的 160 客户样本随仓库保存；测试不再调用数据生成器。
    import shutil

    shutil.copytree(Path(__file__).parent / "data", path, dirs_exist_ok=True)
    return path


@pytest.fixture(scope="session")
def features(raw_dir) -> pd.DataFrame:
    return build_dataset(raw_dir, "2025-01-01", "2025-12-01", "2026-02-01")


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory, features) -> Path:
    return train(features, tmp_path_factory.mktemp("artifacts"), algorithm="logistic")


@pytest.fixture(scope="session")
def bundle(model_dir):
    return load_model(model_dir)


@pytest.fixture
def latest(features):
    return features[features["snapshot_date"] == features["snapshot_date"].max()].copy()


@pytest.fixture
def payload(latest):
    rows = latest.head(3).drop(columns=["churn", "label_end_date"])
    rows["snapshot_date"] = rows["snapshot_date"].dt.strftime("%Y-%m-%d")
    return {"customers": rows.to_dict("records")}
