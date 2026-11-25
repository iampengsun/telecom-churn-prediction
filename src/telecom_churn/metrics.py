import math

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)


# score是模型预测每位客户流失的概率，threshold是分类阈值，top_fraction是选择高风险客户的比例
# threshold决定哪些客户被模型判断为会流失，不限制预测为流失的人数。
# top_fraction决定企业优先关注多少高风险客户，不管这些客户的概率是否达到threshold。
# threshold用于评价分类决策，top_fraction则更贴近实际业务
def classification_metrics(y, score, threshold: float, top_fraction: float = 0.1) -> dict:
    # 把标签y和风险分数分别转为整数数组和浮点数组
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)

    if y.ndim != 1 or score.ndim != 1:
        raise ValueError("Labels and scores must be one-dimensional")
    if len(y) == 0 or len(y) != len(score):  # y的整体长度和分数长度，这俩都是列表
        raise ValueError("Labels and scores must have equal nonzero lengths")

    if not 0 < top_fraction <= 1:
        raise ValueError("top_fraction must be in (0, 1]")

    if not np.isfinite(score).all() or ((score < 0) | (score > 1)).any():
        raise ValueError("Scores must be finite values in [0, 1]")

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must be binary")

    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be a finite value in [0, 1]")
    y = y.astype(int)

    # k：按照预测流失概率从高到低排序后，选取的前k个客户。
    k = max(1, math.ceil(len(y) * top_fraction))

    # order风险分数: 从高到低排列的前 K 个样本下标。
    order = np.argsort(-score, kind="stable")[:k]

    # 实际流失的客户数量
    positives = int(y.sum())

    # 客户流失率：实际流失客户占全部客户的比例
    base_rate = float(y.mean())

    # precision_k前K位客户中实际流失的比例。
    precision_k = float(y[order].mean())

    # predicted依据固定阈值得到的二分类预测。
    predicted = score >= threshold

    # two_classes当前样本是否同时包含正负类。
    two_classes = len(np.unique(y)) == 2

    return {
        "rows": len(y),  # 总样本数
        "positives": positives,  # 实际流失的客户数量
        "churn_rate": base_rate,  # 客户流失率：实际流失客户占全部客户的比例。
        "roc_auc": float(roc_auc_score(y, score)) if two_classes else None,
        # Average Precision（AP）：衡量模型在不同召回率下的查准率表现，越高越好。
        "average_precision": float(average_precision_score(y, score)) if positives else None,
        # Brier Score：预测流失概率与真实结果之间的平均平方误差，越小越好。
        "brier_score": float(brier_score_loss(y, score)),
        "threshold": threshold,  # 分类阈值：预测流失概率达到该值时，将客户判定为流失。
        # Precision：预测为流失的客户中，真正流失的比例。
        "precision": float(precision_score(y, predicted, zero_division=0)),
        # Recall：所有实际流失客户中，被模型成功识别的比例。
        "recall": float(recall_score(y, predicted, zero_division=0)),
        # 混淆矩阵
        "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
        # Top K：按照预测流失概率从高到低排序后，选取的前K个客户。
        "top_k": k,
        # Top Fraction：Top K客户占全部客户的比例。
        "top_fraction": top_fraction,
        # Precision@K：预测流失概率最高的K个客户中，实际流失客户的比例。
        "precision_at_k": precision_k,
        # Recall@K：所有实际流失客户中，被预测概率最高的K个客户覆盖的比例。
        "recall_at_k": float(y[order].sum() / positives) if positives else None,
        # Lift@K（提升倍数）：Top K客户的实际流失率是整体流失率的多少倍。
        "lift_at_k": precision_k / base_rate if positives else None,
    }


def metric_deltas(selected: dict, baseline: dict) -> dict:
    """Signed differences on the same population; negative Brier changes are better."""
    result = {}
    for name in (
        "roc_auc",
        "average_precision",
        "brier_score",
        "precision_at_k",
        "recall_at_k",
        "lift_at_k",
    ):
        value, reference = selected[name], baseline[name]
        result[name] = {
            "absolute": value - reference if value is not None and reference is not None else None,
            "relative": (value - reference) / reference
            if value is not None and reference not in (None, 0)
            else None,
        }
    return result
