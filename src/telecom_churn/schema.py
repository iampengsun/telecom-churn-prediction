from datetime import date
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

# SCHEMA_VERSION：特征契约版本，加载旧模型时用于一致性检查。
SCHEMA_VERSION = "1.0"
# HORIZON_DAYS：未来流失观察窗口天数。
HORIZON_DAYS = 30
# NUMERIC_FEATURES：参与训练的数值特征名单。
NUMERIC_FEATURES = [
    "tenure_days",
    "monthly_fee",
    "contract_days_remaining",
    "usage_mb_30d",
    "usage_mb_90d",
    "usage_trend",
    "call_minutes_30d",
    "active_days_30d",
    "complaints_30d",
    "complaints_90d",
    "overdue_invoices",
    "bill_amount_90d",
]
# CATEGORICAL_FEATURES：需要独热编码的类别特征名单。
CATEGORICAL_FEATURES = ["plan_type", "region"]
# FEATURES：模型输入列的固定顺序。
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
# CHURN_TYPES：算作主动流失的终止事件类型。
CHURN_TYPES = {"voluntary_close", "port_out"}


# 定义单客户特征及每个字段的业务范围
class CustomerSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    # extra="forbid"禁止额外字段，即输入的数据中不能包含模型没有定义的字段, allow_inf_nan=False禁止无穷大和 NaN

    customer_id: str = Field(
        min_length=1, max_length=80, pattern=r"^[A-Za-z0-9_-]+$"
    )  # 客户唯一标识，长度1-80，正则表达式验证
    snapshot_date: date  # 评分时点日期；特征只能使用当日零点之前的信息。
    tenure_days: int = Field(ge=0, le=36500)  # 在网天数，限制在 0–36,500 天。
    monthly_fee: float = Field(ge=0, le=10000)  # 套餐月费，单位元，范围 0–10,000。
    contract_days_remaining: int = Field(ge=0, le=36500)  # 合约剩余天数，已到期为 0，上限 36,500。
    usage_mb_30d: float = Field(ge=0)  # 近 30 天累计流量，单位 MB，不能为负。
    usage_mb_90d: float = Field(ge=0)  # 近 90 天累计流量，单位 MB，不能为负。
    usage_trend: float = Field(
        ge=0, le=3.000001
    )  # 近 30 天流量相对近 90 天月均量的比例，理论范围 0–3。
    call_minutes_30d: float = Field(ge=0, le=43200)  # 近 30 天累计通话分钟数，上限为 30×24×60。
    active_days_30d: int = Field(ge=0, le=30)  # 近 30 天有流量或通话的日期数，范围 0–30。
    complaints_30d: int = Field(ge=0)  # 近 30 天投诉工单数量，非负整数。
    complaints_90d: int = Field(ge=0)  # 近 90 天投诉工单数量，非负整数。
    overdue_invoices: int = Field(ge=0)  # 评分时已逾期且仍未支付的账单数。
    bill_amount_90d: float = Field(ge=0)  # 近 90 天出账金额之和，单位元，不能为负
    plan_type: Literal[
        "basic", "standard", "premium"
    ]  # 套餐类别，仅接受 basic、standard 或 premium。
    region: str = Field(min_length=1, max_length=40)  # 客户所属业务区域，字符串长度 1–40。

    # 防止前面的字段之间产生内部冲突，省略不看也可以
    @model_validator(mode="after")  # 在模型创建过程中，所有字段完成验证之后，再对整个模型进行验证
    def check_windows(self):
        if self.usage_mb_30d > self.usage_mb_90d + 1e-6:
            raise ValueError("usage_mb_30d must not exceed usage_mb_90d")
        expected = self.usage_mb_30d * 3 / self.usage_mb_90d if self.usage_mb_90d else 0.0
        if abs(self.usage_trend - expected) > 1e-5:
            raise ValueError("usage_trend must equal 3 * usage_mb_30d / usage_mb_90d (0 if empty)")
        if self.complaints_30d > self.complaints_90d:
            raise ValueError("complaints_30d must not exceed complaints_90d")
        return self


# 将上一个类封装到一个列表里，定义了一次批量预测请求
# 这里会具体传递一批客户给模型或者工程使用
class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")  # extra="forbid"禁止额外字段
    customers: list[CustomerSnapshot] = Field(min_length=1, max_length=1000)


# 定义接口返回字段
class Prediction(BaseModel):
    customer_id: str  # 客户唯一标识
    snapshot_date: str  # 评分时点日期；特征只能使用当日零点之前的信息。
    risk_score: float  # 模型输出的流失类别分数，用于排序和风险分层。
    risk_level: Literal["high", "medium", "low"]  # 保存阈值划分的高、中、低三种风险等级。
    risk_signals: list[str]  # 规则命中的业务信号列表，可能为空。
    suggested_action: str  # 根据风险等级与业务信号给出的服务动作建议。
    model_version: str  # 生成本条结果时使用的持久化模型版本。


# 统一校验离线表和接口输入；返回转换过日期类型的副本
def validate_features(frame: pd.DataFrame, labeled: bool = False) -> pd.DataFrame:
    required = {"customer_id", "snapshot_date", *FEATURES}  # 当前处理步骤必须具备的字段集合。
    if labeled:
        required |= {"churn", "label_end_date"}
    missing = required - set(frame.columns)  # missing：输入中缺少的字段。

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Feature dataset is empty")

    result = frame.copy()  # 校验和转换后的结果副本
    result["snapshot_date"] = pd.to_datetime(
        result["snapshot_date"], errors="raise"
    )  # 严格解析评分日期，非法日期立即报错。

    if (
        result["snapshot_date"].isna().any()
    ):  # 取出 snapshot_date 这一列，检查是否存在空值；如果存在空值，抛出带具体原因的异常。
        raise ValueError("snapshot_date cannot be null")
    if result.duplicated(["customer_id", "snapshot_date"]).any():
        raise ValueError("Duplicate customer_id / snapshot_date")

    for row in result[["customer_id", "snapshot_date", *FEATURES]].to_dict(
        "records"
    ):  # 调用上面代码中的model_validate完成本步处理
        CustomerSnapshot.model_validate(row)

    if labeled:
        if (
            not result["churn"].isin([0, 1]).all()
        ):  # 检查churn这一列是否全部为0或1，如果存在其他值，就执行if内的代码
            raise ValueError("churn must be 0 or 1")

        result["label_end_date"] = pd.to_datetime(
            result["label_end_date"], errors="raise"
        )  # 将 label_end_date 列转换为日期类型，转换失败则报错。
        expected = result["snapshot_date"] + pd.Timedelta(
            days=HORIZON_DAYS
        )  # 将 label_end_date 列转换为日期类型，转换失败则报错。
        if (
            not result["label_end_date"].eq(expected).all()
        ):  # 检查所有 label_end_date 是否等于预期日期，只要有一个不相等，就进入if。
            raise ValueError("label_end_date must be snapshot_date + 30 days")

    if not np.isfinite(result[NUMERIC_FEATURES].to_numpy(dtype=float)).all():
        # 检查result中所有指定的数值特征，是否全部都是有限数值。如果存在NaN、inf或-inf，就执行if中的代码
        raise ValueError("Numeric features must be finite")

    return result
