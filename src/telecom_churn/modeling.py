import hashlib
import importlib.metadata
import json
import os
import platform
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from telecom_churn.metrics import classification_metrics, metric_deltas
from telecom_churn.monitoring import make_reference
from telecom_churn.profiling import RunProfile, execution_environment
from telecom_churn.schema import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    SCHEMA_VERSION,
    validate_features,
)


# 按日期划分训练、验证和测试集，并清除跨越分区的标签窗口。
# snapshot_date: 客户特征的快照日期，即观察客户状态的日期
# label_end_date: 判断客户是否流失的观察窗口结束日期
# validation_start: 验证集开始日期
# test_start: 测试集开始日期
# 我门这里整体的划分规则就是：训练集 | validation_start | 验证集 | test_start | 测试集
def temporal_split(frame: pd.DataFrame, validation_start: str, test_start: str) -> dict:
    # 计算并保存frame；执行统一特征校验，避免离线与在线口径不同。
    frame = validate_features(frame, labeled=True)
    # 把验证和测试起始日解析为可比较的时间戳。
    val_date = pd.Timestamp(validation_start)
    test_date = pd.Timestamp(test_start)

    if val_date >= test_date:
        raise ValueError("validation_start must precede test_start")

    # 选择验证开始前的快照，且要求其开未来标签在验证始前已完全成熟。
    train = frame[(frame["snapshot_date"] < val_date) & (frame["label_end_date"] <= val_date)]
    # 选择验证区间快照，且要求标签在测试开始前已完全成熟。
    validation = frame[
        (frame["snapshot_date"] >= val_date)
        & (frame["snapshot_date"] < test_date)
        & (frame["label_end_date"] <= test_date)
    ]
    # 选取测试起始日及之后的快照，保留作最终独立评估。
    test = frame[frame["snapshot_date"] >= test_date]
    # parts：经过时间边界清除的训练、验证和测试分区。
    parts = {"train": train, "validation": validation, "test": test}
    for name, part in parts.items():
        if part.empty or part["churn"].nunique() != 2:
            raise ValueError(f"{name} partition must contain both target classes")
    return parts


# algorithm表示使用哪一种机器学习算法来创建模，seed随机种子
def make_pipeline(algorithm: str, seed: int) -> Pipeline:
    preprocess = ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "category",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",  # 没有被明确指定进行处理的特征列直接丢弃
        verbose_feature_names_out=False,  # 控制转换后的特征名称是否添加转换器名称作为前缀
    ).set_output(transform="pandas")  # 预处理结果以DataFrame形式输出
    if algorithm == "logistic":
        estimator = LogisticRegression(C=0.5, max_iter=2000, random_state=seed)
    elif algorithm == "hist_gradient_boosting":  # 基于直方图的梯度提升分类器，之前没讲过
        estimator = HistGradientBoostingClassifier(
            max_iter=180,  # 最大迭代次数，即二分类中最多构建180棵提升树
            max_leaf_nodes=15,  # 每棵决策树最多允许15个叶子节点，控制模型复杂度
            learning_rate=0.05,  # 学习率，控制每棵新树对最终预测结果的贡献程度
            l2_regularization=2,  # L2正则化强度，限制叶子节点权重，降低过拟合风险
            early_stopping=False,  # 禁用提前停止，不根据验证表现提前结束训练
            random_state=seed,  # 设置随机种子，使算法中的随机过程具有可复现性
        )
    elif algorithm == "lightgbm":
        estimator = LGBMClassifier(
            n_estimators=180,  # 提升迭代次数，二分类任务中最多构建180棵决策树
            learning_rate=0.04,  # 学习率，控制每棵新树对最终预测结果的贡献程度
            num_leaves=15,  # 每棵决策树最多允许15个叶子节点，控制模型复杂度
            max_depth=5,  # 每棵决策树的最大深度为5，降低过拟合风险
            min_child_samples=30,  # 每个叶子节点至少包含约30个样本，避免过度细分
            reg_lambda=2,  # L2正则化强度，限制叶子节点权重，降低过拟合风险
            verbosity=-1,  # 关闭普通训练日志和警告信息，仅保留错误信息
            n_jobs=2,  # 使用2个CPU线程进行并行训练
            random_state=seed,  # 设置随机种子，使算法中的随机过程具有可复现性
            deterministic=True,  # 启用确定性训练，提高CPU训练结果的稳定性和可复现性
            force_col_wise=True,  # 强制按列构建特征直方图，避免自动选择构建方式，配合确定性训练
        )
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")

    return Pipeline(
        [
            ("preprocess", preprocess),  # 选择数值和分类特征进行处理
            ("classifier", estimator),  # 选择合适的算法，创建其对象
        ]
    )


# 创建父目录并写入可读JSON；拒绝NaN和Infinity等非标准JSON值
# 这里写入的JSON在项目中是模型的元数据
def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


# Select and freeze the model and thresholds on validation data before test diagnostics.
def train(
    frame: pd.DataFrame,
    artifacts: Path,
    validation_start: str = "2025-08-01",
    test_start: str = "2025-10-01",
    algorithm: str = "lightgbm",
    seed: int = 42,
    top_fraction: float = 0.1,  # 我门怎么也要选出10%作为高风险客户
    source_metadata: dict | None = None,
) -> Path:
    profile = RunProfile()
    candidate_profiles = {}
    if not 0 < top_fraction < 0.5:  # 将预测流失风险最高的多少比例的客户划分为高风险客户
        raise ValueError("top_fraction must be between 0 and 0.5")

    # 调用上面的函数拿到训练、验证和测试存入parts
    parts = temporal_split(frame, validation_start, test_start)
    # 分离出训练、验证和测试
    tr, val, test = (parts[n] for n in ["train", "validation", "test"])

    models = {}  # 保存已经训练完成的模型Pipeline对象
    comparison = {}  # 保存各个模型在验证集上的评估指标
    # ⚠️下面的for一般只做两次，一次是逻辑回归，一次是其它模型。当算法本身就选了逻辑回归，它去重复只循环一次。
    for name in dict.fromkeys(
        ["logistic", algorithm]
    ):  # 拿到这些算法分别循环，逻辑回归作为基准算法比较
        pipeline = make_pipeline(name, seed)
        candidate_profile = RunProfile()
        pipeline.fit(tr[FEATURES], tr["churn"])  # 第一个参数是特征，第二个参数是是否流失了
        scores = pipeline.predict_proba(val[FEATURES])[:, 1]
        # 取验证分数的1-top_fraction分位数，作为候选高风险阈值。
        threshold = float(np.quantile(scores, 1 - top_fraction))
        # 保存当前候选的验证指标，用于按AP选择模型。
        comparison[name] = classification_metrics(val["churn"], scores, threshold, top_fraction)
        # 缓存已经训练好的完整管道，后续直接取获胜者。
        models[name] = pipeline
        candidate_profiles[name] = candidate_profile.snapshot(len(tr))
    # winner：验证集 Average Precision 最大的候选模型名。
    winner = max(comparison, key=lambda name: comparison[name]["average_precision"])
    model = models[winner]

    # high：验证集分数确定的高风险阈值。
    high = comparison[winner]["threshold"]
    # medium：验证集分数中由中位数(0.5)确定的中风险阈值
    medium = float(np.quantile(model.predict_proba(val[FEATURES])[:, 1], 0.5))

    # test_scores：最终模型对独立测试集的正类分数。
    test_scores = model.predict_proba(test[FEATURES])[:, 1]
    # test_metrics：独立测试集的评估指标。
    test_metrics = classification_metrics(test["churn"], test_scores, high, top_fraction)
    # Test results are diagnostics only: selection and thresholds are already frozen.
    test_comparison = {}
    for name, candidate in models.items():
        scores = test_scores if name == winner else candidate.predict_proba(test[FEATURES])[:, 1]
        test_comparison[name] = classification_metrics(
            test["churn"], scores, comparison[name]["threshold"], top_fraction
        )

    # importance：在验证集上打乱特征得到的置换重要性。
    importance = permutation_importance(
        model,
        val[FEATURES],
        val["churn"],
        scoring="average_precision",
        n_repeats=3,
        random_state=seed,
        n_jobs=1,
    )

    # 计算并保存version，这里的version是按右侧表达式完成取列、计算或结果构造的
    version = datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8]
    output = artifacts / version
    output.mkdir(parents=True, exist_ok=False)

    # fingerprint：排序后训练输入内容的SHA-256指纹。
    fingerprint = hashlib.sha256(
        pd.util.hash_pandas_object(
            frame.sort_values(["snapshot_date", "customer_id"])[
                ["customer_id", "snapshot_date", *FEATURES, "churn"]
            ],
            index=False,
        ).values.tobytes()
    ).hexdigest()

    # 下面用来确定项目中所用软件的额版本
    # 这个versions里面类似于{"pandas":"1.23", "numpy":"2.26"......}
    versions = {  # versions训练时实际安装的关键依赖版本。
        name: importlib.metadata.version(name)
        for name in ["pandas", "numpy", "scikit-learn", "joblib"]
    }
    if "lightgbm" in models:  # 仅在实际训练LightGBM时记录其安装版本。
        versions["lightgbm"] = importlib.metadata.version("lightgbm")

    metadata = {
        "model_version": version,
        "schema_version": SCHEMA_VERSION,
        "selected_algorithm": winner,
        "created_at": datetime.now(UTC).isoformat(),
        "seed": seed,
        "features": FEATURES,
        "thresholds": {"high": high, "medium": medium},
        "selection_metric": "validation_average_precision",
        "validation_comparison": comparison,
        "test_metrics": test_metrics,
        "test_comparison": test_comparison,
        "baseline_comparison": {
            "baseline": "logistic",
            "selected": winner,
            "validation_deltas": metric_deltas(comparison[winner], comparison["logistic"]),
            "test_deltas": metric_deltas(test_metrics, test_comparison["logistic"]),
        },
        "evaluation_protocol": {
            "selection_partition": "validation",
            "test_used_for_selection": False,
            "validation_start": validation_start,
            "test_start": test_start,
            "top_fraction": top_fraction,
            "top_k_scope": "pooled_test_snapshots; monthly metrics rank within each month",
            "tie_break": "stable_input_order",
            "test_comparison_purpose": "frozen_candidate_diagnostics_only",
        },
        "execution_environment": execution_environment(),
        "candidate_profiles": candidate_profiles,
        "test_by_month": {
            str(date.date()): classification_metrics(
                group["churn"], model.predict_proba(group[FEATURES])[:, 1], high, top_fraction
            )
            for date, group in test.groupby("snapshot_date")
        },
        "partitions": {
            name: {
                "rows": len(p),
                "start": str(p["snapshot_date"].min().date()),
                "end": str(p["snapshot_date"].max().date()),
                "positives": int(p["churn"].sum()),
            }
            for name, p in parts.items()
        },
        "purged_rows": len(frame) - sum(len(p) for p in parts.values()),
        "data_fingerprint": fingerprint,
        "data_source": source_metadata or {"source": "external_feature_table"},
        "python_version": platform.python_version(),
        "dependencies": versions,
        "permutation_importance": sorted(
            [
                {"feature": col, "mean": float(mean), "std": float(std)}
                for col, mean, std in zip(
                    FEATURES, importance.importances_mean, importance.importances_std, strict=True
                )
            ],
            key=lambda row: row["mean"],
            reverse=True,
        ),
    }

    # bundle是模型管道、元数据和训练参考分布组成的字典
    # model.joblib是模型的名字，我门这个项目靠版本作为父文件夹，多次模型放在不同的version文件夹下
    bundle = {"model": model, "metadata": metadata, "reference": make_reference(tr)}
    model_path = output / "model.joblib"
    joblib.dump(bundle, model_path)

    # 对模型文件字节计算SHA-256；加载时重算防止损坏
    metadata["model_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()

    # scored_test：保留真实标签以便复核的测试预测明细。
    scored_test = test[["customer_id", "snapshot_date", "churn"]].copy()
    # 把测试集正类分数加入预测明细，便于逐条复核。
    scored_test["risk_score"] = test_scores
    # 将当前表格持久化为CSV
    scored_test.to_csv(output / "test_predictions.csv", index=False)

    metadata["runtime_profile"] = profile.snapshot(len(frame))
    write_json(output / "metadata.json", metadata)

    # pointer原子更新当前版本时使用的临时指针文件
    # 项目每次训练模型，都会生成一个独立的版本目录，而不是覆盖原来的模型。
    # 所以为了程序不会每次都去遍历所有文件夹来寻找最新模型，只需要读取latest.json。
    pointer = artifacts / f".latest-{uuid4().hex}.tmp"
    write_json(pointer, {"model_version": version})
    # 在所有模型文件写入成功后，原子替换当前版本指针。
    os.replace(pointer, artifacts / "latest.json")

    return output


def resolve_model(path: Path) -> Path:
    # 模型的真正位置
    if path.is_file():
        if path.suffix != ".joblib":
            raise ValueError("Expected a model.joblib file or artifact directory")
        return path

    if (path / "model.joblib").is_file():
        return path / "model.joblib"

    pointer = json.loads((path / "latest.json").read_text(encoding="utf-8"))
    version = pointer["model_version"]

    if not isinstance(version, str) or Path(version).name != version or version in {".", ".."}:
        raise ValueError("Invalid model version pointer")

    return path / version / "model.joblib"


# 检查模型校验和与特征版本，再从可信目录载入模型。
def load_model(path: Path) -> dict:
    model_path = resolve_model(path)
    metadata = json.loads(model_path.with_name("metadata.json").read_text(encoding="utf-8"))

    if hashlib.sha256(model_path.read_bytes()).hexdigest() != metadata["model_sha256"]:
        raise ValueError("Model artifact checksum mismatch")
    if metadata["schema_version"] != SCHEMA_VERSION or metadata["features"] != FEATURES:
        raise ValueError("Model feature schema does not match the application")

    bundle = joblib.load(model_path)  # 这里只是读模型本身

    if bundle["metadata"]["model_version"] != metadata["model_version"]:
        raise ValueError("Model version mismatch")
    bundle["metadata"] = metadata  # 将模型的元数据也读进来

    return bundle
