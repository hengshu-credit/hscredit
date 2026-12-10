"""固定监督目标上的图模型搜索与早停。"""

import numpy as np
import pytest

from hscredit import GraphData, GraphSAGE


def _graph():
    return GraphData(
        np.arange(16, dtype=float).reshape(8, 2) / 16,
        [[0, 1, 2, 4], [1, 2, 3, 5]],
        y=[0, 1, 0, 1, 1, 0, -1, -1],
        train_mask=[1, 1, 1, 1, 0, 0, 0, 0],
        val_mask=[0, 0, 0, 0, 1, 1, 0, 0],
        test_mask=[0, 0, 0, 0, 0, 0, 1, 1],
    )


def test_optuna_returns_the_selected_fitted_model_and_public_trial_values():
    pytest.importorskip("optuna")
    pytest.importorskip("torch_geometric")
    graph = _graph()
    estimator = GraphSAGE(hidden_dim=4, max_epochs=2, random_state=31, device="cpu")
    weights = np.array([1, 1, 1, 1, 2, 3, 4, 5])
    space = {"learning_rate": {"type": "float", "low": 0.001, "high": 0.02, "log": True}, "dropout": [0, 0.1]}
    options = dict(search_method="optuna", search_space=space, n_trials=3, metric="brier", validation_weight=weights)
    best = estimator.tune(graph, **options)
    rows = best.search_results_
    assert len(rows) == 3
    assert best.search_method_ == "optuna"
    assert best.best_trial_index_ == best.study_.best_trial.number == rows["验证得分"].argmin()
    assert best.best_params_ == best.study_.best_params
    assert best.fit_revision_ == best.search_fit_revision_
    assert rows["训练轮数"].tolist() == [2, 2, 2]
    valid = np.asarray(graph.val_mask, dtype=bool)
    error = best.predict_proba(graph)[valid, 1] - np.asarray(graph.y)[valid]
    assert best.search_score_ == pytest.approx(np.average(error**2, weights=weights[valid]))
    np.testing.assert_array_equal(rows["验证得分"], estimator.tune(graph, **options).search_results_["验证得分"])


def test_grid_records_first_winner_and_handles_old_estimators():
    pytest.importorskip("torch_geometric")
    model = GraphSAGE(hidden_dim=4, max_epochs=1, device="cpu", random_state=7)
    model.__dict__.pop("early_stopping_min_delta", None)  # 模拟 0.1.7 保存的对象。
    best = model.tune(_graph(), search_space={"hidden_dim": [4, 4]}, metric="ks")
    assert best.search_method_ == "grid"
    assert best.best_trial_index_ == 0
    assert best.search_results_["最佳轮次"].tolist() == [1, 1]


def test_nested_operator_search_preserves_other_settings():
    from hscredit import DUALFormer
    from sklearn.base import clone

    defaults = {"alpha": 0.5, "propagation": "sgc"}
    model = DUALFormer(operator_kwargs=defaults)
    changed = clone(model).set_params(operator_kwargs__alpha=0.7)
    assert changed.get_params()["operator_kwargs__propagation"] == "sgc"
    assert changed.get_params(deep=False)["operator_kwargs"]["alpha"] == 0.7
    assert defaults["alpha"] == model.operator_kwargs["alpha"] == 0.5
    changed.set_params(operator_kwargs__alpha=0.4, operator_kwargs={"local_steps": 3})
    assert changed.operator_kwargs == {"local_steps": 3, "alpha": 0.4}


def test_early_stopping_patience_and_checkpoint_are_distinct():
    pytest.importorskip("torch_geometric")
    model = GraphSAGE(max_epochs=8, hidden_dim=4, early_stopping_rounds=2, early_stopping_min_delta=100, device="cpu", random_state=6)
    graph = _graph()
    model.fit(graph)
    history = model.evals_result_["验证集"]["损失"]
    assert len(history) == 3
    assert model.best_iteration_ == np.argmin(history) + 1
    assert model.best_score_ == min(history)


@pytest.mark.parametrize(
    "options",
    [
        {"search_method": "random"},
        {"search_method": "optuna", "n_trials": 0},
        {"search_method": "optuna", "search_space": {"random_state": [1, 2]}},
        {"search_method": "grid", "n_trials": 3},
    ],
)
def test_invalid_search_configuration_rejected_before_fit(options):
    with pytest.raises(ValueError):
        GraphSAGE().tune(_graph(), **options)
