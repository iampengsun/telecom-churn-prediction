import numpy as np
import pandas as pd

from telecom_churn.schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES

"""
检查模型实际使用的新客户数据，是否与训练模型时的数据分布发生了明显变化。

这个文件用来监控模型投入使用后，输入数据特征有没有发生变化，从而帮助判断模型是否可能需要重新评估或训练。
比如：某个模型原来学习的数据以长期合约客户为主，现在却出现了大量月付合同客户。这可能意味着模型面临与训练时不同的数据环境，预测效果可能发生变化。
"""


# 把数值数据转换成概率分布。values是某个特征的全部数值，例如客户的月费。edges是划分区间的边界，例如[0, 50, 100, 150]。
def _numeric_distribution(values, edges):
    # 统计每个区间有多少客户
    counts, _ = np.histogram(values, bins=edges)

    # 给每个区间加0.5，避免 PSI 计算出现零概率和无穷对数。
    # 如果某个区间的概率为0，就可能出现除以零或对零取对数的问题。
    # 加.5是一种平滑处理，保证每个区间都有正概率。
    smooth = counts.astype(float) + 0.5

    # 把平滑计数除以总和，返回总概率的分布。
    return smooth / smooth.sum()


# 将类别特征转换成概率分布。
# values 是某个类别特征的全部取值，例如客户的合同类型。
def _categorical_distribution(values):
    # 统计每个类别的占比，并转换成字典。
    return values.value_counts(normalize=True).to_dict()


# 建立训练数据基准（这里的基准就是下面最终返回reference）
# 参数frame表示训练数据集
def make_reference(frame: pd.DataFrame) -> dict:
    reference = {
        "numeric": {},  # 保存数值特征的分布
        "categorical": {},  # 保存类别特征的分布
        "rows": len(frame),  # 保存训练集的总行/样本数
    }

    for column in NUMERIC_FEATURES:
        # values相当于数值特征中某一个特征的全部取值（这些值的类型变成float）
        values = frame[column].to_numpy(dtype=float)

        # 回忆np.linspace，用来生成[0.0, 0.1, 0.2, ..., 0.9, 1.0]
        # 回忆np.quantile，求这11个分位数，也就是从最小值到最大值，每隔10%取一个切分点。
        # 回忆np.unique，删除重复切分点，防止后续直方图出现重复区间边界
        interior = np.unique(np.quantile(values, np.linspace(0, 1, 11)))

        # 回忆np.nextafter：得到比训练集最大值略大的下一个浮点数。
        # 回忆np.r_：用来拼接数组。
        interior = np.unique(np.r_[interior, np.nextafter(interior[-1], np.inf)])

        # 继续拼接，在原始数据分去见的基础上再带上下限和上限
        # 主要是为了那些以前没有但是可能后续出现的特殊取值
        edges = np.r_[-np.inf, interior, np.inf]

        # 保存该特征的分箱点和训练样本占比；等到线上复用同一组区间即可
        reference["numeric"][column] = {
            "cuts": interior.tolist(),  # 分箱
            "proportions": _numeric_distribution(values, edges).tolist(),
        }

    # 下面循环计算类别特征的分布
    # 逐个处理 CATEGORICAL_FEATURES 中的元素，当前值保存为column。
    for column in CATEGORICAL_FEATURES:  # 把各类别出现频率归一化为概率，并保存为字典。
        reference["categorical"][column] = _categorical_distribution(frame[column])

    return reference


# 比较当前数据与训练参考分布，给出逐特征漂移状态。
# frame是模型上线后收到的新客户数据，reference上一个函数算出来的特征
def drift_report(frame: pd.DataFrame, reference: dict) -> dict:
    if frame.empty:
        raise ValueError("Cannot monitor an empty dataset")

    # 最后的结果，之后每一个特征检查完漂移结果后都存入这个列表
    results = []

    # 遍历所有数值特征，对于数值特征而言，新旧数据的变化用PSI来表示
    for column, baseline in reference["numeric"].items():
        # 让新来的数据使用之前训练集已经保存的分箱边界
        actual = _numeric_distribution(
            frame[column].to_numpy(dtype=float), np.r_[-np.inf, baseline["cuts"], np.inf]
        )
        # expected：训练参考分布概率。
        expected = np.asarray(baseline["proportions"])
        # 计算PSI。全称是Population Stability Index（群体稳定性指标）
        psi = float(np.sum((actual - expected) * np.log(actual / expected)))
        # 把当前结果追加到列表，供稍后统一汇总。
        results.append(
            {
                "feature": column,
                "metric": "psi",
                "value": psi,
                "status": "alert" if psi >= 0.25 else "watch" if psi >= 0.1 else "stable",
            }
        )

    # 遍历分类特征，对于分类特征而言，新旧数据的变化用总编差距里来表示
    for column, baseline in reference["categorical"].items():
        # 计算新数据每一个分类特征的分布情况（每一个特征有几类，每类有多少个元素）
        actual = _categorical_distribution(frame[column])

        # 合并当前数据的类别和之前训练集类别，既比较消失类别，也比较新出现类别。
        keys = set(actual) | set(baseline)

        # distance：类别概率分布的总变差距离。
        distance = sum(abs(actual.get(k, 0) - baseline.get(k, 0)) for k in keys) / 2

        # 把当前结果追加到列表，供稍后统一汇总。
        results.append(
            {
                "feature": column,
                "metric": "total_variation",  # 计算的到底是什么指标（本例是总变差距离）
                "value": distance,  # 上一行描述的指标的具体取值
                "unknown_rate": sum(
                    v for k, v in actual.items() if k not in baseline
                ),  # 新数据中出现的特征，但是在baseline中没有的数量
                "status": "alert" if distance >= 0.2 else "watch" if distance >= 0.1 else "stable",
            }
        )

    # 返回样本量、小样本标记、告警数量和逐特征报告。
    return {
        "rows": len(frame),
        "small_sample": len(frame) < 200,
        "alert_count": sum(row["status"] == "alert" for row in results),
        "features": results,
    }
