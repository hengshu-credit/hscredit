"""常规调参不触发已弃用的终止分析接口，同时保留真实用户警告。"""

import importlib
from types import SimpleNamespace
import warnings

import numpy as np
import optuna
import pytest
from packaging.version import Version
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification

from hscredit.core.models.tuning import ModelTuner


@pytest.mark.parametrize(("penalty", "ratio"), [("l2", None), ("l1", None), ("elasticnet", 0.4), (None, None), ("none", None)])
def test_logistic_penalty_preserves_native_probabilities_and_clone_params(penalty, ratio):
    """同一组公开参数在新旧 sklearn 中应具有相同的正则化含义。"""
    import sklearn
    from sklearn.base import clone
    from hscredit.core.models import LogisticRegression as RiskLogistic

    X, y = make_classification(n_samples=150, n_features=4, n_redundant=0, random_state=11)
    public_c = 1.0 if penalty in (None, "none") else 0.7
    options = dict(solver="saga", C=public_c, max_iter=1000, random_state=11)
    model = RiskLogistic(**options, calculate_stats=False).set_params(penalty=penalty, l1_ratio=ratio)
    if Version(sklearn.__version__) >= Version("1.8"):
        options["l1_ratio"] = {"l1": 1.0, "l2": 0.0, "elasticnet": ratio, None: 0.0, "none": 0.0}[penalty]
        if penalty in (None, "none"):
            options["C"] = np.inf
    else:
        native_penalty = penalty
        if penalty in (None, "none"):
            native_penalty = None if Version(sklearn.__version__) >= Version("1.2") else "none"
        options.update(penalty=native_penalty, l1_ratio=ratio)
    with warnings.catch_warnings(record=True) as native_warnings:
        expected = LogisticRegression(**options).fit(X, y).predict_proba(X)
    assert all(str(item.message) == "Setting penalty=None will ignore the C and l1_ratio parameters" for item in native_warnings)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fitted = model.fit(X, y)
    assert fitted is model
    assert clone(model).get_params() == model.get_params()
    assert (model.penalty, model.l1_ratio, model.C) == (penalty, ratio, public_c)
    np.testing.assert_allclose(model.predict_proba(X), expected)


def test_native_lightgbm_validation_routing_preserves_pairs_and_weights():
    from hscredit.core.models._workflow import lightgbm_fit_params

    class OldAPI:
        def fit(self, X, y, eval_set=None):
            pass

    class NewAPI:
        def fit(self, X, y, eval_X=None, eval_y=None, eval_set=None):
            pass

    pairs = [(np.array([[1]]), np.array([0])), (np.array([[2]]), np.array([1]))]
    weights = [np.array([0.5]), np.array([2.0])]
    params = {"eval_set": pairs, "eval_sample_weight": weights}
    assert lightgbm_fit_params(OldAPI(), params) is params
    routed = lightgbm_fit_params(NewAPI(), params)
    assert "eval_set" not in routed and params["eval_set"] is pairs
    assert routed["eval_sample_weight"] is weights
    for i, (features, labels) in enumerate(pairs):
        assert routed["eval_X"][i] is features and routed["eval_y"][i] is labels
    with pytest.raises(ValueError, match="不能同时传入"):
        lightgbm_fit_params(NewAPI(), {**params, "eval_X": pairs[0][0]})


def _tuner(**kwargs):
    return ModelTuner(
        # 这里验证 Optuna 和用户回调的警告；避免旧版 sklearn 的 L-BFGS
        # 向新版 SciPy 传入已移除的 iprint 参数，混入与该契约无关的警告。
        LogisticRegression(solver="liblinear", max_iter=200),
        search_space={},
        metric="auc",
        cv=2,
        n_jobs=1,
        random_state=42,
        **kwargs,
    )


@pytest.mark.parametrize("version", ["4.9.0", "4.9.0rc1", "5.0.0", "6.0.0"])
def test_new_optuna_does_not_import_deprecated_terminator(monkeypatch, version):
    monkeypatch.setattr(optuna, "__version__", version)
    original = importlib.import_module

    def no_terminator(name, *args, **kwargs):
        if name == "optuna.terminator":
            raise AssertionError("普通搜索不应调用弃用模块")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", no_terminator)
    X, y = make_classification(n_samples=80, n_features=4, random_state=12)
    tuner = _tuner()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tuner.fit(X, y, n_trials=1, show_progress_bar=False)
    assert not caught, [str(w.message) for w in caught]
    assert tuner.study_.metric_names == ["AUC"]
    trial = tuner.study_.trials[0]
    assert len(trial.user_attrs["各折指标"]) == 2
    assert len(trial.intermediate_values) == 2
    assert len(tuner.get_trial_result(0)["各折"]) == 2


@pytest.mark.parametrize("version,enabled,expected", [("4.8.0", None, True), ("4.8.0", False, False), ("4.9.0", True, True)])
def test_legacy_reporting_uses_public_api_only_when_enabled(monkeypatch, version, enabled, expected):
    calls = []
    original = importlib.import_module

    def stub(name, *args, **kwargs):
        if name == "optuna.terminator":
            return SimpleNamespace(report_cross_validation_scores=lambda trial, scores: calls.append((trial, scores)))
        return original(name, *args, **kwargs)

    monkeypatch.setattr(optuna, "__version__", version)
    monkeypatch.setattr(importlib, "import_module", stub)
    tuner = _tuner(record_terminator_scores=enabled)
    trial = object()
    tuner._report_terminator_scores(trial, [np.float64(0.6), np.float64(0.7)])
    assert bool(calls) is expected
    if expected:
        assert calls == [(trial, [0.6, 0.7])]


def test_metric_naming_does_not_suppress_unrelated_user_warnings():
    X, y = make_classification(n_samples=80, n_features=4, random_state=12)

    def callback(study, trial):
        warnings.warn("用户弃用提醒", FutureWarning)
        warnings.warn("用户实验功能", optuna.exceptions.ExperimentalWarning)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _tuner().fit(X, y, n_trials=1, callbacks=[callback], show_progress_bar=False)
    assert [str(w.message) for w in caught] == ["用户弃用提醒", "用户实验功能"]


def test_existing_study_names_are_not_rewritten_on_resume(monkeypatch):
    X, y = make_classification(n_samples=80, n_features=4, random_state=12)
    tuner = _tuner()
    tuner.fit(X, y, n_trials=1, show_progress_bar=False)

    def fail(names):
        raise AssertionError("无需重复设置相同指标名")

    monkeypatch.setattr(tuner.study_, "set_metric_names", fail)
    tuner.fit(X, y, n_trials=1, show_progress_bar=False)
    assert len(tuner.study_.trials) == 2


def test_explicit_legacy_switch_rejects_ambiguous_values():
    with pytest.raises(ValueError, match="record_terminator_scores"):
        _tuner(record_terminator_scores="auto")


@pytest.mark.parametrize("version,expected", [("1.7.2", 2), ("1.8.0", None), ("1.9.1", None)])
def test_parallel_budget_preserves_logistic_regression_deprecated_default(monkeypatch, version, expected):
    """按版本保留 LR 的 None 默认值，不修改调用者的显式设置。"""
    module = importlib.import_module("hscredit.core.models.tuning.tuning")
    monkeypatch.setattr(module, "installed_version", lambda *args: Version(version))
    obj = _tuner()
    params = {"n_jobs": None}
    obj._inject_model_parallel_budget(params, 2)
    assert params == {"n_jobs": expected}

    explicit = {"n_jobs": 4}
    obj._inject_model_parallel_budget(explicit, 2)
    assert explicit == {"n_jobs": 2 if version == "1.7.2" else 4}


def test_parallel_budget_still_caps_models_with_effective_n_jobs(monkeypatch):
    """新版 sklearn 的其它模型仍使用调参预算，不受 LR 特例影响。"""
    from sklearn.ensemble import RandomForestClassifier

    module = importlib.import_module("hscredit.core.models.tuning.tuning")
    monkeypatch.setattr(module, "installed_version", lambda *args: Version("1.9.1"))
    obj = ModelTuner(RandomForestClassifier, search_space={}, n_jobs=2)
    params = {"n_jobs": -1}
    obj._inject_model_parallel_budget(params, 2)
    assert params == {"n_jobs": 2}


@pytest.mark.parametrize("version,expected", [("1.7.2", False), ("1.8", True), ("1.9.1", True), ("1.10", False)])
def test_logistic_parallel_compatibility_has_explicit_bounds(version, expected):
    from hscredit._compat import needs_logistic_regression_parallel_compat

    assert needs_logistic_regression_parallel_compat(Version(version)) is expected
