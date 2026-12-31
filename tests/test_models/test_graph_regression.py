"""图回归的原始目标、浮点损失、权重与固定验证分区。"""

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone, is_regressor

from hscredit import GCN, GraphData, TemporalGraphBuilder
from hscredit.core.models.graph._metrics import graph_metric_direction


def _graph(task):
    batch = np.repeat(np.arange(5), 2) if task == "graph" else None
    size = 10 if batch is not None else 5
    return GraphData(
        np.arange(2 * size).reshape(size, 2) / 10,
        [np.arange(0, size - 1, 2), np.arange(1, size, 2)],
        y=np.array([-2.25, 0.75, 1.25, 2.75, np.nan]),
        batch=batch,
        train_mask=[1, 1, 0, 0, 0],
        val_mask=[0, 0, 1, 1, 0],
        test_mask=[0, 0, 0, 0, 1],
    )


def _estimator(task="node", **kwargs):
    return GCN(task=task, objective="regression", hidden_dim=4, max_epochs=2, random_state=31, device="cpu", **kwargs)


def test_weighted_regression_metrics_use_only_selected_rows(monkeypatch):
    model = _estimator()
    graph = _graph("node")
    monkeypatch.setattr(model, "_require_fitted", lambda: None)
    monkeypatch.setattr(model, "predict", lambda data: np.array([-1.25, -1.25, 100.0, 100.0, 100.0]))
    result = model.evaluate(graph, sample_weight=[1, 3, 1, 1, 1], target_mask=graph.train_mask)
    # 真实值的加权均值为 0，残差平方和为 13，离均差平方和为 6.75。
    expected = {"均方误差": 13 / 4, "均方根误差": np.sqrt(13 / 4), "平均绝对误差": 7 / 4, "决定系数": 1 - 13 / 6.75}
    assert result == pytest.approx(expected)
    assert np.isnan(model.evaluate(graph, target_mask=[1, 0, 0, 0, 0])["决定系数"])
    with pytest.raises(ValueError, match="有限"):
        model.evaluate(graph)
    with pytest.raises(ValueError, match="总和"):
        model.evaluate(graph, sample_weight=[0, 0, 1, 1, 1], target_mask=graph.train_mask)
    with pytest.raises(ValueError, match="回归"):
        model.evaluate(graph, target_mask=graph.train_mask, metrics=["auc"])


def test_weighted_training_uses_only_selected_continuous_y():
    pytest.importorskip("torch_geometric")
    graph = _graph("node")
    observed = []

    def squared_error(prediction, truth):
        observed.append((prediction.detach().numpy().copy(), truth.detach().numpy().copy()))
        return (prediction - truth) ** 2

    y = [-2.25, 0.75, 1.25, 2.75, None]
    model = _estimator(loss=squared_error).fit(graph, y=y, sample_weight=[1, 4, 0, 0, 0])
    output, labels = observed[0]
    np.testing.assert_array_equal(labels, y[:2])
    expected = ((output[0] + 2.25) ** 2 + 4 * (output[1] - 0.75) ** 2) / 5
    assert model.evals_result_["train"]["损失"][0] == pytest.approx(expected)


@pytest.mark.parametrize("task", ["node", "graph"])
def test_regression_training_preserves_fractional_targets_and_output_type(task):
    pytest.importorskip("torch_geometric")
    graph = _graph(task)
    model = clone(_estimator(task)).fit(graph, sample_weight=[1, 4, 0, 0, 0])
    assert is_regressor(model) and model.objective_ == "regression" and not hasattr(model, "classes_")
    assert model.get_task_head().out_features == 1
    prediction = model.predict(graph)
    assert prediction.shape == (5,) and np.isfinite(prediction).all()
    assert model.best_score_ == pytest.approx(np.mean((prediction[graph.val_mask] - graph.y[graph.val_mask]) ** 2))
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(restored.predict(graph), prediction)
    for method in (model.predict_proba, model.predict_score):
        with pytest.raises(ValueError, match="回归"):
            method(graph)
    model.set_params(objective="binary")
    with pytest.raises(ValueError, match="重新训练"):
        model.predict(graph)


@pytest.mark.parametrize("method, metric", [("grid", None), ("optuna", "r2")])
def test_regression_search_direction_and_validation_weight(method, metric):
    pytest.importorskip("torch_geometric")
    options = {}
    if method == "optuna":
        pytest.importorskip("optuna")
        options.update(n_trials=2, metric=metric)
    graph = _graph("graph")
    best = _estimator("graph", loss="mae").tune(
        graph,
        search_method=method,
        search_space={"hidden_dim": [4, 8]},
        validation_weight=[0, 0, 2, 1, 0],
        **options,
    )
    residual = best.predict(graph)[2:4] - graph.y[2:4]
    squared_sum = 2 * residual[0] ** 2 + residual[1] ** 2
    scores = best.search_results_["验证得分"]
    if metric == "r2":
        assert graph_metric_direction("r2") == "maximize"
        assert best.search_score_ == scores.max() == pytest.approx(1 - squared_sum / 1.5)
    else:
        assert best.search_results_["指标"].tolist() == ["rmse", "rmse"]
        assert best.search_score_ == scores.min() == pytest.approx(np.sqrt(squared_sum / 3))


def test_regression_external_validation_uses_continuous_y_and_score():
    pytest.importorskip("torch_geometric")
    training = _graph("node")
    training.val_mask = None
    independent = _graph("node")
    y = np.array([np.nan, np.nan, -1.5, 0.25, np.nan])
    model = _estimator(loss="huber").fit(training, eval_set=(independent, y))
    error = model.predict(independent)[2:4] - y[2:4]
    assert model.eval_results_.iloc[0]["指标"] == "均方根误差"
    assert model.eval_results_.iloc[0]["数值"] == pytest.approx(np.sqrt(np.mean(error**2)))
    labels = np.arange(5) / 2
    expected = 1 - np.sum((model.predict(training) - labels) ** 2) / np.sum((labels - labels.mean()) ** 2)
    assert model.score(training, labels) == pytest.approx(expected)


def test_user_graph_regression_is_invariant_to_future_feature_and_label_changes():
    pytest.importorskip("torch_geometric")
    data = pd.DataFrame(
        {
            "放款时间": pd.date_range("2025-01-01", periods=8, freq="D"),
            "用户": list("AABBCCDD"),
            "分值": np.arange(8) / 8,
            "金额": np.arange(8) / 3,
        }
    )
    builder = TemporalGraphBuilder(["分值"], user_col="用户", target="金额")
    graph = builder.fit_transform(data)
    train, val, test = graph.time_masks(0.25, 0.25)
    model = _estimator("graph").fit(graph, train_mask=train, val_mask=val)
    assert model.feature_names_in_.tolist() == ["分值"]
    data.loc[data["用户"] == "D", ["分值", "金额"]] = [1000.0, np.nan]
    changed = builder.transform(data)
    other = clone(model).fit(changed, train_mask=train, val_mask=val)
    np.testing.assert_allclose(model.predict(graph)[~test], other.predict(changed)[~test], atol=1e-6)


def test_objective_validation_and_legacy_num_classes_switch():
    model = GCN().set_params(num_classes=3)
    model._validate_options()
    assert model.objective_ == "multiclass"
    for options in ({"objective": "unknown"}, {"objective": "regression", "class_weight": [1, 2]}):
        with pytest.raises(ValueError):
            GCN(**options)._validate_options()
    with pytest.raises(ValueError, match="任务与划分"):
        _estimator().tune(_graph("node"), search_space={"objective": ["binary"]})
