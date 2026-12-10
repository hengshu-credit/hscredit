"""图模型在同一组监督目标上评估和选模时使用的分类指标。"""

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss

from ....exceptions import ValidationError
from ...metrics.classification import auc, ks
from .._contracts import validate_sample_weight

GRAPH_METRIC_NAMES = {
    "accuracy": "准确率",
    "macro_f1": "宏平均F1",
    "f1": "F1",
    "auc": "AUC",
    "ks": "KS",
    "log_loss": "对数损失",
    "brier": "Brier分数",
}


def normalize_graph_metric(metric):
    """规范化图指标名称，logloss 是 log_loss 的兼容写法。"""
    name = str(metric).strip().lower()
    if name == "logloss":
        return "log_loss"
    if name not in GRAPH_METRIC_NAMES:
        raise ValidationError(f"不支持的图模型指标 {metric!r}，可选 {', '.join(GRAPH_METRIC_NAMES)}")
    return name


def graph_metric_direction(metric):
    """返回选优方向，对数损失和 Brier 分数越小越好。"""
    return "minimize" if normalize_graph_metric(metric) in {"log_loss", "brier"} else "maximize"


def graph_metric_value(metric, labels, probabilities, weights=None):
    """按目标顺序评分，概率列依次对应类别 0 到 C-1。

    二分类 f1 取类别 1 的 F1。多分类 f1 与 macro_f1 均对实际或预测出现的类别取宏平均。
    二分类 Brier 是正类概率的均方误差，多分类 Brier 对每行的所有类别平方误差求和再取均值。
    AUC 与 KS 限于二分类，采用类别 1 的概率。只有单个正权重类别时 KS 为 0，AUC 无法计算。
    """
    name = normalize_graph_metric(metric)
    labels = np.asarray(labels)
    p = np.asarray(probabilities, dtype=float)
    if labels.ndim != 1 or not labels.size or p.ndim != 2 or p.shape[0] != len(labels) or p.shape[1] < 2:
        raise ValidationError("图模型评估需要一维非空标签和与标签等长、至少两列的类别概率矩阵")
    if labels.dtype.kind not in "biuf" or not np.all((labels >= 0) & (labels < p.shape[1]) & (labels == np.floor(labels))):
        raise ValidationError("评估标签必须是与概率列对应的有效类别编号")
    labels = labels.astype(np.intp, copy=False)
    row_sum = p.sum(axis=1, keepdims=True)
    if not np.all((p >= 0) & (p <= 1)) or not np.allclose(row_sum, 1, atol=1e-6, rtol=0):
        raise ValidationError("类别概率须为 0 到 1 之间的有限数，且每行之和为 1")
    weights = validate_sample_weight(weights, len(labels))
    binary = p.shape[1] == 2

    if name == "accuracy":
        return float(accuracy_score(labels, p.argmax(axis=1), sample_weight=weights))
    if name in {"f1", "macro_f1"}:
        average = "binary" if binary and name == "f1" else "macro"
        return float(f1_score(labels, p.argmax(axis=1), average=average, sample_weight=weights, zero_division=0))
    if name in {"auc", "ks"}:
        if not binary:
            raise ValidationError(f"{GRAPH_METRIC_NAMES[name]} 目前仅支持二分类图任务")
        if name == "ks":
            return ks(labels, p[:, 1], sample_weight=weights)
        if len(np.unique(labels if weights is None else labels[weights > 0])) < 2:
            raise ValidationError("计算 AUC 时两个类别均须包含正权重样本")
        return auc(labels, p[:, 1], score_direction="higher_risk", sample_weight=weights)

    p = p / row_sum
    if name == "log_loss":
        return float(log_loss(labels, p, labels=np.arange(p.shape[1]), sample_weight=weights))
    if binary:
        squared_error = (p[:, 1] - labels) ** 2
    else:
        p[np.arange(len(labels)), labels] -= 1
        squared_error = np.sum(p**2, axis=1)
    return float(np.average(squared_error, weights=weights))
