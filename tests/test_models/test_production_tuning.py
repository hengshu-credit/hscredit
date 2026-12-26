"""调参生产回归：候选点、样本隔离、续跑、重训及历史图。"""

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from hscredit import ModelTuner

optuna = pytest.importorskip("optuna")


@pytest.fixture
def data():
    return np.arange(48).reshape(24, 2), np.tile([0, 1], 12)


def _tuner(**kwargs):
    return ModelTuner(
        DummyClassifier(strategy="constant", constant=0),
        metric="brier",
        n_jobs=1,
        random_state=1,
        cv=[([0, 1, 2, 3], [4, 5, 7, 9])],
        **kwargs,
    )


def _fit(tuner, data, **kwargs):
    tuner.fit(*data, n_trials=1, show_progress_bar=False, **kwargs)
    return tuner


def test_manual_points_override_instance_defaults_but_not_fixed_params(data):
    points = [{"constant": 0}, {"constant": 1}]
    # 验证标签为 0,1,1,1，恒预测 0 错三件，恒预测 1 错一件。
    result = _tuner().evaluate_trials(*data, trial_points=points)
    np.testing.assert_allclose(result["BRIER"], [0.75, 0.25])
    fixed = _tuner(fixed_params={"constant": 1}).evaluate_trials(*data, trial_points=points)
    np.testing.assert_allclose(fixed["BRIER"], [0.25, 0.25])
    assert fixed["constant"].tolist() == [1, 1]


def test_reevaluation_with_explicit_labels_uses_cached_features_and_original_folds(data):
    tuner = _fit(_tuner(search_space={}), data)
    result = tuner.evaluate_study_trials(y=1 - data[1])
    assert result.loc[0, "BRIER"] == pytest.approx(0.25)
    assert result.loc[0, "study记录值"] == pytest.approx(0.75)
    assert tuner.evaluate_study_trials().loc[0, "BRIER"] == pytest.approx(0.75)


@pytest.mark.parametrize("name", ["eval_set", "X_val", "model__eval_set", "outer__model__eval_X"])
def test_cv_does_not_accept_full_validation_data_through_fit_params(data, name):
    tuner = _tuner(search_space={}, fit_params={name: [data]})
    with pytest.raises(ValueError, match="eval_set"):
        _fit(tuner, data)
    assert tuner.study_ is None
    with pytest.raises(ValueError, match="eval_set"):
        tuner.evaluate_trials(*data, trial_points=[{}])


def test_zero_weight_training_fold_rejected_before_search_and_reevaluation(data):
    weights = np.r_[np.zeros(4), np.ones(20)]
    tuner = _tuner(search_space={})
    with pytest.raises(ValueError, match="训练集.*sample_weight"):
        _fit(tuner, data, sample_weight=weights)
    assert tuner.study_ is None
    _fit(tuner, data)
    with pytest.raises(ValueError, match="训练集.*sample_weight"):
        tuner.evaluate_study_trials(sample_weight=weights)


def test_single_class_external_validation_can_be_used_for_brier(data):
    tuner = ModelTuner(DummyClassifier(strategy="constant", constant=1), search_space={}, metric="brier")
    _fit(tuner, data, eval_set=(data[0][::2], data[1][::2]))
    assert tuner.best_score_ == 1.0


def test_training_factory_can_return_full_or_fold_specific_weights(data):
    X, y = data
    weights = np.arange(1, len(y) + 1)
    splits = [([7, 2, 5, 0], [4, 1]), ([3, 6, 9, 8], [1, 0])]

    def factory(trial, fold):
        return {"model__sample_weight": weights[splits[1][0]] if fold == 1 else weights}

    tuner = ModelTuner(
        Pipeline([("model", DummyClassifier(strategy="prior"))]),
        search_space={},
        cv=splits,
        metric="brier",
        fit_params_factory=factory,
    )
    _fit(tuner, data, catch=())
    for model, (train, _) in zip(tuner.get_fold_models(), splits):
        expected = np.average(y[train], weights=weights[train])
        np.testing.assert_allclose(model.predict_proba(X)[:, 1], expected)
    np.testing.assert_allclose(tuner.get_best_model().predict_proba(X)[:, 1], np.average(y, weights=weights))


def test_study_cannot_reinterpret_historical_categorical_probabilities(data):
    def space(choices):
        return {"constant": {"type": "categorical", "choices": choices, "prior": [1, 0]}}

    original = _fit(_tuner(search_space=space([1, 0])), data)
    assert original.best_params_["constant"] == 1
    changed = _tuner(search_space=space([0, 1]), study=original.study_)
    with pytest.raises(ValueError, match="Study"):
        _fit(changed, data)
    assert len(original.study_.trials) == 1


def test_study_cannot_change_native_objective_silently(data):
    tuner = _fit(_tuner(search_space={}, trial_objective=lambda trial: 0.25), data)
    tuner.trial_objective = lambda trial: 0.75
    with pytest.raises(ValueError, match="续跑"):
        _fit(tuner, data)
    assert len(tuner.study_.trials) == 1


def test_native_regression_full_refit_disables_internal_holdout_and_uses_best_rounds(data):
    xgb = pytest.importorskip("xgboost")
    tuner = ModelTuner(
        xgb.XGBRegressor(n_estimators=8, early_stopping_rounds=2, n_jobs=1),
        search_space={},
        fit_params={"verbose": False},
        cv=2,
        random_state=1,
        n_jobs=1,
        retention="summary",
    )
    _fit(tuner, data)
    iterations = [fold["最佳迭代"] for fold in tuner.get_trial_result(0)["各折"]]
    model = tuner.get_best_model()
    assert model.get_params()["early_stopping_rounds"] is None
    assert model.get_booster().num_boosted_rounds() == int(np.ceil(np.median(iterations))) + 1
    assert tuner.get_best_model(full_data=False).get_params()["early_stopping_rounds"] == 2


def test_native_ngboost_regression_keeps_early_stop_curves_and_refit_rounds(data):
    import inspect

    ngboost = pytest.importorskip("ngboost")
    if "early_stopping_rounds" not in inspect.signature(ngboost.NGBRegressor).parameters:
        pytest.skip("当前 NGBoost 版本未提供构造参数 early_stopping_rounds")
    model = ngboost.NGBRegressor(n_estimators=5, early_stopping_rounds=2, verbose=False, random_state=1)
    tuner = _fit(ModelTuner(model, search_space={}, cv=2, random_state=1, n_jobs=1), data)
    iterations = [fold.best_val_loss_itr for fold in tuner.get_fold_models()]
    assert [record["最佳迭代"] for record in tuner.get_trial_result(0)["各折"]] == iterations
    assert not tuner.get_learning_curve().empty
    assert tuner.get_best_model().n_estimators == int(np.ceil(np.median(iterations))) + 1


def test_native_catboost_preserves_iteration_alias_on_full_refit(data):
    catboost = pytest.importorskip("catboost")
    model = catboost.CatBoostRegressor(n_estimators=5, early_stopping_rounds=2, verbose=False, allow_writing_files=False)
    tuner = _fit(ModelTuner(model, search_space={}, cv=2, n_jobs=1, random_state=1), data)
    rounds = [estimator.get_best_iteration() for estimator in tuner.get_fold_models()]
    assert tuner.get_best_model().tree_count_ == int(np.ceil(np.median(rounds))) + 1


def test_restored_study_contour_uses_recorded_parameter_names(data):
    pytest.importorskip("plotly")
    tuner = ModelTuner(
        DecisionTreeClassifier,
        search_space={"max_depth": [2, 4], "min_samples_leaf": [1, 2]},
        metric="brier",
        random_state=1,
        n_jobs=1,
        cv=2,
    )
    tuner.enqueue_trials(param_grid={"max_depth": [2, 4], "min_samples_leaf": [1, 2]})
    tuner.fit(*data, n_trials=4, show_progress_bar=False)
    restored = ModelTuner(DecisionTreeClassifier, study=tuner.study_, metric="brier")
    assert restored.plot_contour().data
    assert restored.plot_slice(params=["max_depth"]).data


@pytest.mark.parametrize("invalid", [-1, True, 1, "AUC"])
def test_analysis_rejects_out_of_range_or_noninteger_target(data, invalid):
    tuner = _fit(_tuner(search_space={}), data)
    with pytest.raises(ValueError, match="target"):
        tuner.get_param_importance(target=invalid)
    with pytest.raises(ValueError, match="target"):
        tuner.plot_optimization_history(target=invalid)
