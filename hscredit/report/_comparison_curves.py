"""从同一批坏样本概率生成模型对比曲线，不重复预测或按阈值逐行扫描。"""

import numpy as np
import pandas as pd

from ..core.binning import OptimalBinning
from ..core.metrics import compute_bin_stats
from ..core.models.losses._loss_math import binary_inputs, selection_count, unit_interval

_CURVES = ("ROC", "KS", "PR", "LIFT", "增益", "校准", "准确率", "精确率", "召回率", "F1")
_MAX_POINTS = 251


def _indices(size, *required, limit=_MAX_POINTS):
    """保留端点和指定的原始折点；只减少绘图点，不改变统计样本。"""
    if size <= limit:
        return np.arange(size)
    keep = [i for i in required if 0 < i < size - 1]
    return np.union1d(np.linspace(0, size - 1, limit - len(keep), dtype=int), np.asarray(keep, dtype=int))


def _pairs(x, y):
    return np.column_stack((x, y)).tolist()


def _calibration(y, probability):
    """与 calibration_plot 共用等宽十箱定义，内部边界归入右箱，忽略空箱。"""
    boundaries = np.linspace(0, 1, 11)[1:-1]
    binner = OptimalBinning(method="uniform", force_numerical=True, n_jobs=1).load({"预测概率": boundaries.tolist()})
    codes = binner.transform(pd.DataFrame({"预测概率": probability}))["预测概率"].to_numpy(dtype=int)
    table = compute_bin_stats(codes, y, round_digits=False)
    table = table.loc[table["样本总数"] > 0].sort_values("分箱")
    mass = np.bincount(codes, weights=probability)[table["分箱"].to_numpy(dtype=int)]
    return _pairs(mass / table["样本总数"].to_numpy(), table["坏样本率"].to_numpy())


def _lift_and_gain(result, count, bad):
    """按名单人数插值，同分组只纳入部分名额时，坏样本也按相同比例计入。"""
    total = int(count[-1])
    peak = 1 + np.argmax(bad[1:] / count[1:])
    quotas = _indices(total + 1, 1, count[peak], limit=_MAX_POINTS - 1)[1:]
    # 以人数生成的 k / n 转成有限小数后可能略大于真实比例，避免反推名额时多取一人。
    ratios = quotas / total
    for i, ratio in enumerate(ratios):
        if selection_count(total, ratio) > quotas[i]:
            ratios[i] = np.nextafter(ratio, 0.0)
    ratios = np.union1d(ratios, [0.1])
    selected = np.array([selection_count(total, ratio) for ratio in ratios])
    captured = np.interp(selected, count, bad)
    result["LIFT"] = _pairs(ratios, (captured / selected) / (bad[-1] / total))
    result["增益"] = [[0.0, 0.0], *_pairs(ratios, captured / bad[-1])]


def _thresholds(result, scores, count, bad, threshold):
    """概率等于阈值时判坏。保留任务阈值及其两侧的真实切换位置。"""
    total, positives = count[-1], bad[-1]
    selected = len(scores) - np.searchsorted(scores[::-1], threshold)
    correct = total - positives - count + 2 * bad
    f1 = 2 * bad / np.maximum(count + positives, 1)
    keep = _indices(len(count), 1, selected, selected + 1, correct.argmax(), f1.argmax(), limit=_MAX_POINTS - 2)
    x = np.union1d(scores[keep[1:] - 1], [0.0, threshold, 1.0])
    idx = len(scores) - np.searchsorted(scores[::-1], x, side="left")
    result["准确率"] = _pairs(x, correct[idx] / total)
    result["精确率"] = _pairs(x, bad[idx] / np.maximum(count[idx], 1))
    result["召回率"] = _pairs(x, bad[idx] / max(positives, 1))
    result["F1"] = _pairs(x, f1[idx])


def _ranked_counts(y, probability):
    """仅排序一次。同分组整体跨过阈值，累计数组的第 0 位是空名单。"""
    order = np.argsort(probability)[::-1]
    ranked = probability[order]
    ends = np.flatnonzero(np.r_[ranked[:-1] != ranked[1:], True])
    return ranked[ends], np.r_[0, ends + 1], np.r_[0, np.cumsum(y[order], dtype=np.int64)[ends]]


def comparison_curves(y, probability, threshold, *, direction="higher_risk"):
    """返回每条曲线的升序横坐标和纵坐标，未定义的曲线返回空列表。

    ROC 和 KS 使用报告风险方向。PR、名单和分类指标沿用坏样本概率口径。
    PR 和四条阈值曲线按区间右端点取值（阶梯图 pre），原始 PR 各段的
    召回率增量乘右端精确率之和即 AP。图例指标应使用未抽点的评估结果。
    """
    result = {name: [] for name in _CURVES}
    if np.size(y) == 0 and np.size(probability) == 0:
        return result
    y, probability = binary_inputs(y, probability, clip=False)
    unit_interval(分类阈值=threshold)
    if direction not in ("higher_risk", "higher_safe"):
        raise ValueError("风险方向必须为 higher_risk 或 higher_safe")
    result["校准"] = _calibration(y, probability)

    scores, count, bad = _ranked_counts(y, probability)
    _thresholds(result, scores, count, bad, threshold)
    if not bad[-1]:
        return result
    _lift_and_gain(result, count, bad)
    first = np.searchsorted(bad, 1)
    keep = _indices(len(count), 1, first - 1, first, np.searchsorted(bad, bad[-1]))
    precision = bad[keep] / np.maximum(count[keep], 1)
    precision[0] = 1.0
    result["PR"] = _pairs(bad[keep] / bad[-1], precision)
    if bad[-1] == count[-1]:
        return result

    if direction == "higher_safe":
        count, bad = count[-1] - count[::-1], bad[-1] - bad[::-1]
    tpr = bad / bad[-1]
    fpr = (count - bad) / (count[-1] - bad[-1])
    gap = np.abs(tpr - fpr)
    keep = _indices(len(count), 1, gap.argmax(), np.searchsorted(count, count[-1] / 10))
    result["ROC"] = _pairs(fpr[keep], tpr[keep])
    result["KS"] = _pairs(count[keep] / count[-1], gap[keep])
    return result
