"""用原始行核算逐轮 KS，并检查续训、验证集和推理时的字段契约。"""

import numpy as np
import pandas as pd
import pytest


def _sample():
    rng = np.random.default_rng(824)
    X = pd.DataFrame(rng.normal(size=(128, 3)), columns=["分数", "金额", "次数"])
    y = (X["分数"] - X["金额"] + rng.normal(size=len(X)) > 0).astype(int).to_numpy()
    return X, y


def _ks(labels, scores, weight):
    """对各个不同阈值独立筛行，按两类各自总权重归一化。"""
    good, bad = weight * (labels == 0), weight * (labels == 1)
    if not good.sum() or not bad.sum():
        return 0.0
    return max(abs(good[scores >= t].sum() / good.sum() - bad[scores >= t].sum() / bad.sum()) for t in np.unique(scores))


@pytest.mark.parametrize("backend", ["xgboost", "lightgbm"])
def test_weighted_ks_matches_predictions_at_every_round(backend):
    pytest.importorskip(backend)
    import hscredit as hc

    X, y = _sample()
    valid, labels = X[80:], y[80:]
    weights = np.resize([0, 1, 3, 1, 19], len(labels))
    params = dict(n_estimators=4, random_state=4, n_jobs=1, validation_fraction=0)
    if backend == "xgboost":
        model = hc.XGBoost(**params).fit(X[:80], y[:80])
        prefix = model.get_booster().num_boosted_rounds()
        margin = np.linspace(-2, 2, len(labels))
        model.fit(
            X[:80],
            y[:80],
            continue_training=True,
            eval_set=(valid, labels),
            eval_metric="ks",
            sample_weight_eval_set=[weights],
            base_margin_eval_set=[margin],
        )
        predictions = [model.predict_proba(valid, iteration_range=(0, prefix + i), base_margin=margin)[:, 1] for i in range(1, 5)]
        key = "validation_0"
    else:
        model = hc.LightGBM(min_child_samples=3, **params).fit(X[:80], y[:80], eval_set=(valid, labels), eval_metric="ks", eval_sample_weight=[weights])
        predictions = [model.predict_proba(valid, num_iteration=i)[:, 1] for i in range(1, 5)]
        key = "valid_0"
    expected = [_ks(labels, scores, weights) for scores in predictions]
    assert expected != [_ks(labels, scores, np.ones_like(weights)) for scores in predictions]
    np.testing.assert_allclose(model.evals_result_[key]["ks"], expected)
    assert model.get_eval_results().set_index("指标").loc["KS", "数值"] == pytest.approx(expected[-1])


def test_catboost_ks_ignores_zero_weight_class():
    pytest.importorskip("catboost")
    from hscredit.core.models.boosting.catboost_model import CatBoostKSMetric

    assert CatBoostKSMetric().evaluate([[0, 1]], [0, 1], [0, 2]) == (0.0, 1.0)


def test_catboost_fit_controls_holdout_and_overrides_native_rounds():
    pytest.importorskip("catboost")
    from hscredit import CatBoost

    X, y = _sample()
    model = CatBoost(iterations=3, random_state=3, n_jobs=1, allow_writing_files=False)
    model.fit(X, y, early_stopping_rounds=1, baseline=np.linspace(-2, 2, len(y)))
    assert len(model._eval_val_indices_) > 0 and "validation" in model.evals_result_
    model.set_params(params={"early_stopping_rounds": 2}).fit(X, y, early_stopping_rounds=None)
    assert not hasattr(model, "_eval_val_indices_")
    assert "early_stopping_rounds" not in model.get_native_params()


@pytest.mark.parametrize("backend", ["lightgbm", "xgboost", "catboost"])
@pytest.mark.parametrize("custom", [True, False])
def test_validation_baseline_used_once_in_curve_predictions_and_final_results(backend, custom):
    native = pytest.importorskip(backend)
    import hscredit as hc
    from scipy.special import expit

    X, y = _sample()
    valid, labels = X[80:], y[80:]
    w = np.resize([0, 1, 3, 1, 19], len(labels))
    margin = np.linspace(-3, 3, len(labels))
    opts = dict(n_estimators=4, random_state=4, n_jobs=1, validation_fraction=0, eval_metric="ks")
    if custom:
        opts["objective"] = hc.WeightedBCELoss(pos_weight=1.4)
    if backend == "lightgbm":
        scale = 1 if custom else 1.7
        model = hc.LightGBM(min_child_samples=3, sigmoid=scale, **opts).fit(X[:80], y[:80], eval_set=(valid, labels), eval_sample_weight=[w], eval_init_score=[margin])
        raw = model.get_booster().predict(valid, raw_score=True)
        expected = expit(scale * (raw + margin))
        actual = model.predict_proba(valid, init_score=margin)[:, 1]
        np.testing.assert_allclose(model.predict(valid, raw_score=True, init_score=margin), raw + margin)
        np.testing.assert_array_equal(model.predict(valid, init_score=margin), expected > 0.5)
        with pytest.raises(ValueError, match="init_score"):
            model.predict_proba(valid, init_score=margin[:-1])
    elif backend == "xgboost":
        model = hc.XGBoost(**opts).fit(X[:80], y[:80], eval_set=(valid, labels), sample_weight_eval_set=[w], base_margin_eval_set=[margin], base_margin=np.zeros(80))
        raw = model.predict(valid, output_margin=True, base_margin=np.zeros(len(valid)))
        expected = expit(raw + margin)
        actual = model.predict_proba(valid, base_margin=margin)[:, 1]
    else:
        pool = native.Pool(valid, label=labels, weight=w, baseline=margin)
        model = hc.CatBoost(allow_writing_files=False, use_best_model=False, **opts).fit(X[:80], y[:80], eval_set=pool, baseline=np.zeros(80))
        raw = model.predict(valid, prediction_type="RawFormulaVal")
        expected = expit(raw + margin)
        actual = model.predict_proba(pool)[:, 1]
    np.testing.assert_allclose(actual, expected, atol=2e-7)
    value = _ks(labels, expected, w)
    curves = next(result for key, result in model.evals_result_.items() if key.startswith("valid"))
    assert curves["ks"][-1] == pytest.approx(value)
    assert model.get_eval_results().set_index("指标").loc["KS", "数值"] == pytest.approx(value)


def test_ngboost_validation_uses_training_schema_and_empty_list_disables_holdout():
    pytest.importorskip("ngboost")
    from hscredit import NGBoost

    X, y = _sample()
    model = NGBoost(n_estimators=3, early_stopping_rounds=2, natural_gradient=False, random_state=5, n_jobs=1)
    valid = X[80:]
    model.fit(X[:80], y[:80], X_val=valid[valid.columns[::-1]], Y_val=y[80:], eval_metric="ks")
    expected = _ks(y[80:], model.predict_proba(valid)[:, 1], np.ones(len(valid)))
    assert model.get_eval_results().set_index("指标").loc["KS", "数值"] == pytest.approx(expected)
    model.fit(X, y, eval_set=[])
    assert not hasattr(model, "_eval_val_indices_")
    assert model.get_eval_results().empty


def test_warm_start_preserves_feature_positions_and_rejects_replacement():
    from hscredit import RandomForest

    X, y = _sample()
    options = dict(warm_start=True, random_state=3, n_jobs=1)
    model = RandomForest(n_estimators=5, **options).fit(X, y)
    model.set_params(n_estimators=9).fit(X[X.columns[::-1]], y)
    expected = RandomForest(n_estimators=9, **options).fit(X, y)
    np.testing.assert_allclose(model.predict_proba(X), expected.predict_proba(X))
    with pytest.raises(ValueError, match="缺少训练字段"):
        model.set_params(n_estimators=10).fit(X.rename(columns={"次数": "次数2"}), y)


def test_graph_rejects_non_binary_masks_and_requires_refit_after_task_change():
    pytest.importorskip("torch_geometric")
    from hscredit import GCN, GraphData

    inputs = dict(x=np.eye(4), edge_index=[[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
    with pytest.raises(ValueError, match="train_mask"):
        GraphData(**inputs, train_mask=[1, 1, 0, np.nan])
    graph = GraphData(**inputs)
    model = GCN(max_epochs=1, validation_fraction=0, device="cpu")
    with pytest.raises(ValueError, match="train_mask"):
        model.fit(graph, train_mask=[0, 1, 2, 3])
    model.fit(graph)
    model.set_params(num_classes=3)
    with pytest.raises(ValueError, match="重新训练"):
        model.predict_proba(graph)


@pytest.mark.parametrize("automatic", [True, False])
def test_resnet_weighted_validation_loss_and_final_ks(automatic):
    pytest.importorskip("torch")
    pytest.importorskip("rtdl_revisiting_models")
    from hscredit import ResNet

    X, y = _sample()
    weight = np.resize([1, 2, 16, 1, 3], len(y))
    model = ResNet(max_epochs=2, batch_size=32, d_block=8, n_blocks=1, early_stopping_rounds=2, random_state=4, device="cpu")
    if automatic:
        model.fit(X, y, sample_weight=weight, eval_metric="ks")
        idx = model._eval_val_indices_
    else:
        idx = np.arange(80, len(X))
        model.fit(
            X[:80],
            y[:80],
            eval_set={"验证": (X.iloc[idx], y[idx])},
            eval_sample_weight={"验证": weight[idx]},
            eval_metric="ks",
        )
    p = model.predict_proba(X.iloc[idx])[:, 1]
    expected = np.average(-y[idx] * np.log(p) - (1 - y[idx]) * np.log1p(-p), weights=weight[idx])
    assert model.best_score_ == pytest.approx(expected, abs=1e-6)
    assert model.get_eval_results().set_index("指标").loc["KS", "数值"] == pytest.approx(_ks(y[idx], p, weight[idx]))


@pytest.mark.parametrize("backend", ["xgboost", "lightgbm"])
@pytest.mark.parametrize("via_params", [False, True])
def test_inference_export_strips_loss_amounts_and_callback_weights(tmp_path, backend, via_params):
    pytest.importorskip(backend)
    import cloudpickle
    import hscredit as hc

    X, y = _sample()
    rng = np.random.default_rng(271)
    amounts = rng.uniform(1e5, 1e8, size=len(y))
    weight = rng.uniform(1, 10, size=len(y))
    loss = hc.AmountWeightedLoss(amounts=amounts)
    config = {"objective": loss, "eval_metric": loss.metric()}
    options = {"params": config} if via_params else config
    cls = hc.XGBoost if backend == "xgboost" else hc.LightGBM
    model = cls(n_estimators=3, random_state=73, early_stopping_rounds=2, n_jobs=1, **options).fit(X, y, sample_weight=weight)
    proba, scores = model.predict_proba(X), model.predict_score(X)
    native = model.get_native_model()
    objective = native.objective
    assert callable(objective)
    restored = cls.load_inference(model.save_inference(tmp_path / "推理制品.pkl"))
    np.testing.assert_allclose(restored.predict_proba(X), proba)
    np.testing.assert_allclose(restored.predict_score(X), scores)
    assert not callable(restored.get_native_model().objective)
    assert not callable(getattr(restored.get_native_model(), "_objective", None))
    assert not callable(getattr(restored.get_native_model(), "eval_metric", None))

    # 分别检查完整数组、自动留出后的训练和验证数组，防止残留在嵌套参数或回调闭包中。
    saved = cloudpickle.dumps(restored)
    for values in (amounts, weight):
        for idx in (np.arange(len(y)), model._eval_train_indices_, model._eval_val_indices_):
            assert values[idx].tobytes() not in saved
    assert model.get_native_model() is native and native.objective is objective
    assert config["objective"] is loss and config["eval_metric"].loss is not None
    assert model.objective is loss
    np.testing.assert_allclose(model.predict_proba(X), proba)
    np.testing.assert_allclose(model.predict_score(X), scores)
