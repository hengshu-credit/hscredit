"""以成对比较、混淆计数和逐行误差核对图模型评估口径。"""

import numpy as np
import pytest

from hscredit import GraphData, GraphSAGE
from hscredit.core.models.graph._metrics import (
    GRAPH_METRIC_NAMES,
    graph_metric_direction,
    graph_metric_value,
    normalize_graph_metric,
)


def test_weighted_binary_metrics_on_selected_targets(monkeypatch):
    graph = GraphData(np.eye(5), [[0, 1], [1, 2]], y=[0, 1, -1, 0, 1])
    model = GraphSAGE()
    positive = np.array([0.2, 0.2, 1.0, 0.8, 0.7])
    monkeypatch.setattr(model, "_require_fitted", lambda: None)
    monkeypatch.setattr(model, "predict_proba", lambda data: np.column_stack([1 - positive, positive]))
    result = model.evaluate(
        graph,
        sample_weight=[1, 2, 100, 3, 4],
        target_mask=[1, 1, 0, 1, 1],
        metrics=[*GRAPH_METRIC_NAMES, "LogLoss"],
    )
    # 正负样本对的权重之和为 6 × 4，得分严格较高的正例贡献 4，同分贡献 2 / 2。
    assert result == pytest.approx(
        {
            "准确率": 5 / 10,
            "F1": 8 / 13,
            "宏平均F1": (8 / 13 + 2 / 7) / 2,
            "AUC": 5 / 24,
            "KS": 3 / 4,
            "对数损失": -(np.log(0.8) + 5 * np.log(0.2) + 4 * np.log(0.7)) / 10,
            "Brier分数": 0.36,
        }
    )


def test_multiclass_metrics_and_direction():
    probabilities = np.array([[0.2, 0.7, 0.1], [0.5, 0.3, 0.2]])
    args = ([1, 2], probabilities, [2, 1])
    expected = {
        "accuracy": 2 / 3,
        "macro_f1": 1 / 3,
        "f1": 1 / 3,
        "log_loss": -(2 * np.log(0.7) + np.log(0.2)) / 3,
        "brier": 0.42,
    }
    for metric, value in expected.items():
        assert graph_metric_value(metric, *args) == pytest.approx(value)
    np.testing.assert_array_equal(probabilities, [[0.2, 0.7, 0.1], [0.5, 0.3, 0.2]])
    for metric in ["auc", "ks"]:
        with pytest.raises(ValueError, match="仅支持二分类"):
            graph_metric_value(metric, *args)
    for metric in GRAPH_METRIC_NAMES:
        assert graph_metric_direction(metric) == ("minimize" if metric in {"log_loss", "brier"} else "maximize")
    assert graph_metric_direction("LogLoss") == "minimize"
    assert normalize_graph_metric(" LogLoss ") == "log_loss"


def test_binary_metrics_with_one_effective_class():
    args = ([0, 1], [[0.9, 0.1], [0.7, 0.3]], [0, 1])
    assert graph_metric_value("ks", *args) == 0
    with pytest.raises(ValueError, match="两个类别均须包含正权重样本"):
        graph_metric_value("auc", *args)
    assert graph_metric_value("logloss", *args) == pytest.approx(-np.log(0.3))


@pytest.mark.parametrize(
    ("labels", "probabilities", "weights", "message"),
    [
        ([0], [[1.2, -0.2]], None, "概率"),
        ([0], [[0.2, 0.2]], None, "概率"),
        ([0, 1], [[1, 0]], None, "等长"),
        ([2], [[0.2, 0.8]], None, "类别编号"),
        ([0], [[0.1, 0.9]], [0], "总和"),
        ([0], [[0.1, 0.9]], [1, 2], "等长"),
    ],
)
def test_invalid_metric_inputs(labels, probabilities, weights, message):
    with pytest.raises(ValueError, match=message):
        graph_metric_value("brier", labels, probabilities, weights)
