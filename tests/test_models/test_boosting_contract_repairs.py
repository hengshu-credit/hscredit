"""Boosting 包装器训练与可选依赖契约回归测试。"""

import importlib.util
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.exceptions import NotFittedError


def _binary_data():
    return make_classification(n_samples=100, n_features=4, random_state=23)


class _ProbabilityFake:
    """补齐真实分类器必备的二维概率接口。"""

    def predict_proba(self, X):
        positive = np.full(len(X), 0.5, dtype=float)
        return np.column_stack([1.0 - positive, positive])


def test_importing_hscredit_does_not_import_shap_eagerly():
    code = "import sys, hscredit; assert 'shap' not in sys.modules"
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_xgboost_without_early_stopping_uses_all_rows_and_forwards_fit_params(monkeypatch):
    from hscredit.core.models.boosting import xgboost_model as module

    class FakeXGBClassifier(_ProbabilityFake):
        instance = None

        def __init__(self, **params):
            type(self).instance = self
            self.params = params
            self.best_iteration = None
            self.best_score = None
            self.evals_result_ = {}

        def fit(self, X, y, **kwargs):
            self.n_rows = len(y)
            self.fit_kwargs = kwargs
            return self

    monkeypatch.setattr(module.xgb, "XGBClassifier", FakeXGBClassifier)
    X, y = _binary_data()

    base_margin = np.zeros(len(y))
    module.XGBoost(validation_fraction=0.2).fit(X, y, base_margin=base_margin)

    fitted = FakeXGBClassifier.instance
    assert fitted.n_rows == len(y)
    assert "eval_set" not in fitted.fit_kwargs
    np.testing.assert_array_equal(fitted.fit_kwargs["base_margin"], base_margin)


def test_xgboost_auto_split_slices_row_fit_params_and_validation_weights(monkeypatch):
    from hscredit.core.models.boosting import xgboost_model as module

    class FakeXGBClassifier(_ProbabilityFake):
        instance = None

        def __init__(self, **params):
            type(self).instance = self
            self.best_iteration = None
            self.best_score = None
            self.evals_result_ = {}

        def fit(self, X, y, **kwargs):
            self.n_rows = len(y)
            self.fit_kwargs = kwargs
            return self

    monkeypatch.setattr(module.xgb, "XGBClassifier", FakeXGBClassifier)
    X, y = _binary_data()
    model = module.XGBoost(validation_fraction=0.2, early_stopping_rounds=2, random_state=23)
    model.fit(X, y, sample_weight=np.arange(1, 101), base_margin=np.arange(100))

    fitted = FakeXGBClassifier.instance
    assert fitted.n_rows == 80
    assert len(fitted.fit_kwargs["base_margin"]) == 80
    assert len(fitted.fit_kwargs["base_margin_eval_set"][0]) == 20
    assert len(fitted.fit_kwargs["sample_weight"]) == 80
    assert len(fitted.fit_kwargs["sample_weight_eval_set"][0]) == 20


def test_xgboost_prediction_reorders_training_fields_and_ignores_extra_fields(monkeypatch):
    from hscredit.core.models.boosting import xgboost_model as module

    class FakeXGBClassifier(_ProbabilityFake):
        def __init__(self, **params):
            self.best_iteration = None
            self.best_score = None
            self.evals_result_ = {}

        def fit(self, X, y, **kwargs):
            return self

        def predict_proba(self, X):
            self.prediction_input = np.asarray(X)
            positive = np.full(len(X), 0.5)
            return np.column_stack([1.0 - positive, positive])

    monkeypatch.setattr(module.xgb, "XGBClassifier", FakeXGBClassifier)
    train = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    model = module.XGBoost(validation_fraction=0).fit(train, np.array([0, 1]))

    prediction = pd.DataFrame({"b": [30.0], "extra": [99.0], "a": [10.0]})
    model.predict_proba(prediction)
    np.testing.assert_array_equal(model._model.prediction_input, [[10.0, 30.0]])

    with pytest.raises(ValueError, match="缺少训练字段.*b"):
        model.predict_proba(pd.DataFrame({"a": [10.0], "extra": [99.0]}))


@pytest.mark.skipif(importlib.util.find_spec("xgboost") is None, reason="XGBoost未安装")
def test_xgboost_ks_metric_is_actually_evaluated():
    from hscredit.core.models import XGBoost

    X, y = _binary_data()
    model = XGBoost(
        n_estimators=2,
        eval_metric="ks",
        validation_fraction=0,
        random_state=23,
    ).fit(X, y, eval_set=[(X, y)])

    assert "ks" in model.evals_result_["validation_0"]


def test_xgboost_predict_rejects_unfitted_model():
    from hscredit.core.models import XGBoost

    with pytest.raises(NotFittedError, match="尚未拟合"):
        XGBoost(n_estimators=1).predict_proba(np.zeros((2, 4)))


@pytest.mark.skipif(importlib.util.find_spec("xgboost") is None, reason="XGBoost未安装")
def test_xgboost_json_round_trip_preserves_probability_scorecard(tmp_path):
    from hscredit.core.models import XGBoost

    X, y = _binary_data()
    X = pd.DataFrame(X, columns=["a", "b", "c", "d"])
    model = XGBoost(
        n_estimators=2,
        validation_fraction=0,
        random_state=23,
        scorecard_params={"pdo": 35, "base_score": 650},
    ).fit(X, y)
    expected = model.predict_score(X.iloc[:5])

    path = tmp_path / "xgb.json"
    model.save(path)
    restored = XGBoost.load(path)

    assert (tmp_path / "xgb.native.score_transformer.joblib").exists()
    assert restored.scorecard_.transformer_ is restored.score_transformer_
    np.testing.assert_array_equal(restored.predict_score(X.iloc[:5]), expected)


def test_lightgbm_without_early_stopping_uses_all_rows_and_forwards_fit_params(monkeypatch):
    try:
        from hscredit.core.models.boosting import lightgbm_model as module
    except Exception as exc:
        pytest.skip(f"当前环境无法导入LightGBM: {exc}")

    class FakeLGBMClassifier(_ProbabilityFake):
        instance = None

        def __init__(self, **params):
            type(self).instance = self
            self.params = params
            self.best_iteration_ = None
            self.best_score_ = None
            self.evals_result_ = {}

        def fit(self, X, y, **kwargs):
            self.n_rows = len(y)
            self.fit_kwargs = kwargs
            return self

    monkeypatch.setattr(module.lgb, "LGBMClassifier", FakeLGBMClassifier)
    X, y = _binary_data()

    module.LightGBM(validation_fraction=0.2).fit(X, y, init_model="sentinel")

    fitted = FakeLGBMClassifier.instance
    assert fitted.n_rows == len(y)
    assert "eval_set" not in fitted.fit_kwargs
    assert fitted.fit_kwargs["init_model"] == "sentinel"


def test_lightgbm_score_transformer_uses_wrapper_margin_normalization(monkeypatch):
    """自定义目标的一维 margin 必须先经 wrapper sigmoid 再拟合评分转换器。"""
    try:
        from hscredit.core.models.boosting import lightgbm_model as module
    except Exception as exc:
        pytest.skip(f"当前环境无法导入LightGBM: {exc}")

    class FakeLGBMClassifier:
        def __init__(self, **params):
            self.best_iteration_ = None
            self.best_score_ = None
            self.evals_result_ = {}

        def fit(self, X, y, **kwargs):
            return self

        def predict_proba(self, X):
            return np.zeros(len(X), dtype=float)

    monkeypatch.setattr(module, "LIGHTGBM_AVAILABLE", True)
    monkeypatch.setattr(module.lgb, "LGBMClassifier", FakeLGBMClassifier)
    X, y = _binary_data()

    model = module.LightGBM(validation_fraction=0).fit(X, y)

    np.testing.assert_allclose(model.score_transformer_.train_proba_, 0.5)


def test_lightgbm_ks_metric_is_forwarded_as_callable(monkeypatch):
    try:
        from hscredit.core.models.boosting import lightgbm_model as module
    except Exception as exc:
        pytest.skip(f"当前环境无法导入LightGBM: {exc}")

    class FakeLGBMClassifier(_ProbabilityFake):
        instance = None

        def __init__(self, **params):
            type(self).instance = self
            self.params = params
            self.best_iteration_ = None
            self.best_score_ = None
            self.evals_result_ = {}

        def fit(self, X, y, **kwargs):
            self.fit_kwargs = kwargs
            return self

    monkeypatch.setattr(module.lgb, "LGBMClassifier", FakeLGBMClassifier)
    X, y = _binary_data()
    module.LightGBM(n_estimators=2, eval_metric=["auc", "ks"], validation_fraction=0).fit(X, y, eval_set=[(X, y)])

    fitted = FakeLGBMClassifier.instance
    assert fitted.params["metric"] == ["auc"]
    assert callable(fitted.fit_kwargs["eval_metric"])


def test_lightgbm_merges_user_callbacks_with_internal_callbacks(monkeypatch):
    try:
        from hscredit.core.models.boosting import lightgbm_model as module
    except Exception as exc:
        pytest.skip(f"当前环境无法导入LightGBM: {exc}")

    class FakeLGBMClassifier(_ProbabilityFake):
        instance = None

        def __init__(self, **params):
            type(self).instance = self
            self.best_iteration_ = None
            self.best_score_ = None
            self.evals_result_ = {}

        def fit(self, X, y, **kwargs):
            self.fit_kwargs = kwargs
            return self

    monkeypatch.setattr(module.lgb, "LGBMClassifier", FakeLGBMClassifier)
    X, y = _binary_data()
    user_callback = object()
    module.LightGBM(
        n_estimators=2,
        early_stopping_rounds=2,
        validation_fraction=0,
    ).fit(X, y, eval_set=[(X, y)], callbacks=[user_callback])

    callbacks = FakeLGBMClassifier.instance.fit_kwargs["callbacks"]
    assert user_callback in callbacks
    assert len(callbacks) >= 2


def test_lightgbm_auto_split_slices_init_score_and_validation_weights(monkeypatch):
    try:
        from hscredit.core.models.boosting import lightgbm_model as module
    except Exception as exc:
        pytest.skip(f"当前环境无法导入LightGBM: {exc}")

    class FakeLGBMClassifier(_ProbabilityFake):
        instance = None

        def __init__(self, **params):
            type(self).instance = self
            self.best_iteration_ = None
            self.best_score_ = None
            self.evals_result_ = {}

        def fit(self, X, y, **kwargs):
            self.n_rows = len(y)
            self.fit_kwargs = kwargs
            return self

    monkeypatch.setattr(module.lgb, "LGBMClassifier", FakeLGBMClassifier)
    X, y = _binary_data()
    module.LightGBM(validation_fraction=0.2, early_stopping_rounds=2, random_state=23).fit(X, y, sample_weight=np.arange(1, 101), init_score=np.arange(100))

    fitted = FakeLGBMClassifier.instance
    assert fitted.n_rows == 80
    assert len(fitted.fit_kwargs["init_score"]) == 80
    assert len(fitted.fit_kwargs["eval_init_score"][0]) == 20
    assert len(fitted.fit_kwargs["sample_weight"]) == 80
    assert len(fitted.fit_kwargs["eval_sample_weight"][0]) == 20


@pytest.mark.skipif(importlib.util.find_spec("lightgbm") is None, reason="LightGBM未安装")
def test_lightgbm_ks_metric_is_actually_evaluated():
    from hscredit.core.models import LightGBM

    X, y = _binary_data()
    model = LightGBM(
        n_estimators=2,
        eval_metric="ks",
        validation_fraction=0,
        random_state=23,
    ).fit(X, y, eval_set=[(X, y)])

    assert any("ks" in metrics for metrics in model.evals_result_.values())


def test_catboost_without_early_stopping_uses_all_rows_and_forwards_fit_params(monkeypatch):
    from hscredit.core.models.boosting import catboost_model as module

    class FakeCatBoostClassifier(_ProbabilityFake):
        instance = None

        def __init__(self, **params):
            type(self).instance = self
            self.params = params

        def fit(self, X, y, **kwargs):
            self.n_rows = len(y)
            self.fit_kwargs = kwargs
            return self

        def get_best_iteration(self):
            return None

        def get_best_score(self):
            return None

        def get_evals_result(self):
            return {}

    monkeypatch.setattr(module.cb, "CatBoostClassifier", FakeCatBoostClassifier)
    X, y = _binary_data()

    module.CatBoost(validation_fraction=0.2).fit(X, y, baseline=np.zeros(len(y)))

    fitted = FakeCatBoostClassifier.instance
    assert fitted.n_rows == len(y)
    assert "eval_set" not in fitted.fit_kwargs
    np.testing.assert_array_equal(fitted.fit_kwargs["baseline"], np.zeros(len(y)))


def test_catboost_ks_metric_is_configured_as_custom_metric(monkeypatch):
    from hscredit.core.models.boosting import catboost_model as module

    class FakeCatBoostClassifier(_ProbabilityFake):
        instance = None

        def __init__(self, **params):
            type(self).instance = self
            self.params = params

        def fit(self, X, y, **kwargs):
            return self

        def get_best_iteration(self):
            return None

        def get_best_score(self):
            return None

        def get_evals_result(self):
            return {}

    monkeypatch.setattr(module.cb, "CatBoostClassifier", FakeCatBoostClassifier)
    X, y = _binary_data()
    module.CatBoost(iterations=2, eval_metric=["auc", "ks"], validation_fraction=0).fit(X, y, eval_set=[(X, y)])

    params = FakeCatBoostClassifier.instance.params
    assert params["eval_metric"].__class__.__name__ == "CatBoostKSMetric"
    assert params["custom_metric"] == ["AUC"]


def test_catboost_auto_split_slices_baseline_and_uses_weighted_eval_pool(monkeypatch):
    from hscredit.core.models.boosting import catboost_model as module

    class FakePool:
        def __init__(self, X, y, **kwargs):
            self.X = X
            self.y = y
            self.kwargs = kwargs

        def get_label(self):
            return self.y

        def get_weight(self):
            return self.kwargs.get("weight", [])

        def __len__(self):
            return len(self.y)

    class FakeCatBoostClassifier(_ProbabilityFake):
        instance = None

        def __init__(self, **params):
            type(self).instance = self

        def fit(self, X, y, **kwargs):
            self.n_rows = len(y)
            self.fit_kwargs = kwargs
            return self

        def get_best_iteration(self):
            return None

        def get_best_score(self):
            return {}

        def get_evals_result(self):
            return {}

    monkeypatch.setattr(module.cb, "Pool", FakePool)
    monkeypatch.setattr(module.cb, "CatBoostClassifier", FakeCatBoostClassifier)
    X, y = _binary_data()
    module.CatBoost(validation_fraction=0.2, early_stopping_rounds=2, random_state=23).fit(X, y, sample_weight=np.arange(1, 101), baseline=np.arange(100))

    fitted = FakeCatBoostClassifier.instance
    assert fitted.n_rows == 80
    assert len(fitted.fit_kwargs["baseline"]) == 80
    pool = fitted.fit_kwargs["eval_set"]
    assert len(pool.y) == 20
    assert len(pool.kwargs["baseline"]) == 20
    assert len(pool.kwargs["weight"]) == 20


@pytest.mark.skipif(importlib.util.find_spec("catboost") is None, reason="CatBoost未安装")
def test_catboost_ks_metric_is_actually_evaluated():
    from hscredit.core.models import CatBoost

    X, y = _binary_data()
    model = CatBoost(
        iterations=2,
        eval_metric="ks",
        validation_fraction=0,
        random_state=23,
    ).fit(X, y, eval_set=[(X, y)])

    assert any("ks" in metrics for metrics in model.evals_result_.values())


@pytest.mark.parametrize("config", ["default", "native", "loss"])
def test_ngboost_joblib_round_trip_preserves_predictions_and_parameters(tmp_path, config):
    pytest.importorskip("ngboost")
    import joblib
    from ngboost import NGBClassifier
    from ngboost.distns import Bernoulli
    from sklearn.pipeline import make_pipeline

    from hscredit import FocalLoss, NGBoost

    options = {}
    if config == "native":
        options = {"params": {"Dist": Bernoulli}, "history_policy": "full"}
    elif config == "loss":
        options = {"objective": FocalLoss(gamma=1)}
    X, y = _binary_data()
    pipeline = make_pipeline(NGBoost(n_estimators=3, random_state=23, scorecard_params={"pdo": 35}, **options)).fit(X, y)
    model = pipeline.steps[-1][1]
    path = tmp_path / "model.joblib"
    joblib.dump(pipeline, path)
    restored = joblib.load(path)
    loaded = restored.steps[-1][1]
    np.testing.assert_array_equal(restored.predict_proba(X), pipeline.predict_proba(X))
    np.testing.assert_array_equal(loaded.predict_score(X), model.predict_score(X))
    assert loaded.get_params()["scorecard_params"] is loaded.scorecard_params
    assert loaded.get_native_params()["Base"] is loaded.get_native_model().Base
    rebuilt = NGBClassifier(**loaded.get_native_params()).fit(X, y)
    np.testing.assert_array_equal(rebuilt.predict_proba(X), pipeline.predict_proba(X))
    if config == "native":
        assert loaded.training_history_[-1] is loaded.training_summary_
        assert loaded.training_summary_["实际参数"]["Dist"] is loaded.get_params()["params"]["Dist"]
    # 在独立进程中回读，避免 cloudpickle 的进程内类缓存掩盖续训配置丢失。
    np.savez(tmp_path / "sample.npz", X=X, y=y, probabilities=pipeline.predict_proba(X))
    code = """
import sys
import joblib
import numpy as np
model = joblib.load(sys.argv[1]).steps[-1][1]
with np.load(sys.argv[2]) as data:
    np.testing.assert_array_equal(model.predict_proba(data["X"]), data["probabilities"])
    rounds = len(model.get_native_model().base_models)
    model.fit(data["X"], data["y"], continue_training=True)
    native = model.get_native_model()
    assert len(native.base_models) > rounds
    np.testing.assert_array_equal(native.predict_proba(data["X"], max_iter=rounds), data["probabilities"])
"""
    subprocess.run([sys.executable, "-c", code, str(path), str(tmp_path / "sample.npz")], check=True)


def test_ngboost_forwards_fit_params(monkeypatch):
    try:
        from hscredit.core.models.boosting import ngboost_model as module
    except Exception as exc:
        pytest.skip(f"当前环境无法导入NGBoost: {exc}")

    class FakeNGBClassifier(_ProbabilityFake):
        instance = None

        def __init__(self, **params):
            type(self).instance = self
            self.params = params
            self.best_val_loss_itr = None

        def fit(self, X, y, **kwargs):
            self.n_rows = len(y)
            self.fit_kwargs = kwargs
            return self

    monkeypatch.setattr(module, "NGBClassifier", FakeNGBClassifier)
    X, y = _binary_data()
    sentinel = lambda *args: 0.0
    module.NGBoost(validation_fraction=0).fit(X, y, train_loss_monitor=sentinel)

    fitted = FakeNGBClassifier.instance
    assert fitted.n_rows == len(y)
    assert fitted.fit_kwargs["train_loss_monitor"] is sentinel


@pytest.mark.parametrize(
    "ngboost_version, constructor_handles_early_stopping",
    [("0.3.12", False), ("0.5.10", False), ("0.5.11", True)],
)
def test_ngboost_routes_early_stopping_parameters_by_installed_version(monkeypatch, ngboost_version, constructor_handles_early_stopping):
    """不同版本的分类器应从各自支持的入口接收早停参数。"""
    try:
        from hscredit.core.models.boosting import ngboost_model as module
    except Exception as exc:
        pytest.skip(f"当前环境无法导入NGBoost: {exc}")

    class FakeNGBClassifier(_ProbabilityFake):
        instance = None

        def __init__(self, **params):
            type(self).instance = self
            self.params = params
            self.best_val_loss_itr = None

        def fit(self, X, y, **kwargs):
            self.fit_kwargs = kwargs
            return self

    monkeypatch.setattr(module.ngboost, "__version__", ngboost_version)
    monkeypatch.setattr(module, "NGBClassifier", FakeNGBClassifier)
    X, y = _binary_data()

    module.NGBoost(validation_fraction=0.2, early_stopping_rounds=2, random_state=23).fit(X, y)

    fitted = FakeNGBClassifier.instance
    if constructor_handles_early_stopping:
        assert fitted.params["validation_fraction"] == pytest.approx(0.2)
        assert fitted.params["early_stopping_rounds"] == 2
        assert "early_stopping_rounds" not in fitted.fit_kwargs
    else:
        assert "validation_fraction" not in fitted.params
        assert "early_stopping_rounds" not in fitted.params
        assert fitted.fit_kwargs["early_stopping_rounds"] == 2


@pytest.mark.parametrize(
    "ngboost_version, constructor_handles_early_stopping",
    [("0.5.10", False), ("0.5.11", True)],
)
def test_ngboost_fit_early_stopping_overrides_constructor_across_versions(monkeypatch, ngboost_version, constructor_handles_early_stopping):
    """fit 显式早停值必须在所有版本中覆盖构造器配置。"""
    try:
        from hscredit.core.models.boosting import ngboost_model as module
    except Exception as exc:
        pytest.skip(f"当前环境无法导入NGBoost: {exc}")

    class FakeNGBClassifier(_ProbabilityFake):
        instance = None

        def __init__(self, **params):
            type(self).instance = self
            self.params = params
            self.best_val_loss_itr = None

        def fit(self, X, y, **kwargs):
            self.n_rows = len(y)
            self.fit_kwargs = kwargs
            return self

    monkeypatch.setattr(module.ngboost, "__version__", ngboost_version)
    monkeypatch.setattr(module, "NGBClassifier", FakeNGBClassifier)
    X, y = _binary_data()

    module.NGBoost(validation_fraction=0.2, early_stopping_rounds=2, random_state=23).fit(X, y, early_stopping_rounds=7)

    fitted = FakeNGBClassifier.instance
    assert fitted.n_rows == 80
    if constructor_handles_early_stopping:
        assert fitted.params["early_stopping_rounds"] == 7
        assert "early_stopping_rounds" not in fitted.fit_kwargs
    else:
        assert "early_stopping_rounds" not in fitted.params
        assert fitted.fit_kwargs["early_stopping_rounds"] == 7


@pytest.mark.parametrize(
    "ngboost_version, constructor_handles_early_stopping",
    [("0.5.10", False), ("0.5.11", True)],
)
def test_ngboost_fit_only_early_stopping_creates_validation_split_across_versions(monkeypatch, ngboost_version, constructor_handles_early_stopping):
    """仅在 fit 指定早停时也必须创建统一的内部验证集。"""
    try:
        from hscredit.core.models.boosting import ngboost_model as module
    except Exception as exc:
        pytest.skip(f"当前环境无法导入NGBoost: {exc}")

    class FakeNGBClassifier(_ProbabilityFake):
        instance = None

        def __init__(self, **params):
            type(self).instance = self
            self.params = params
            self.best_val_loss_itr = None

        def fit(self, X, y, **kwargs):
            self.n_rows = len(y)
            self.fit_kwargs = kwargs
            return self

    monkeypatch.setattr(module.ngboost, "__version__", ngboost_version)
    monkeypatch.setattr(module, "NGBClassifier", FakeNGBClassifier)
    X, y = _binary_data()

    module.NGBoost(validation_fraction=0.2, early_stopping_rounds=None, random_state=23).fit(X, y, early_stopping_rounds=7)

    fitted = FakeNGBClassifier.instance
    assert fitted.n_rows == 80
    assert len(fitted.fit_kwargs["Y_val"]) == 20
    if constructor_handles_early_stopping:
        assert fitted.params["early_stopping_rounds"] == 7
        assert "early_stopping_rounds" not in fitted.fit_kwargs
    else:
        assert fitted.fit_kwargs["early_stopping_rounds"] == 7


@pytest.mark.parametrize(
    "ngboost_version, constructor_handles_early_stopping",
    [("0.5.10", False), ("0.5.11", True)],
)
def test_ngboost_disables_early_stopping_without_validation_data_across_versions(monkeypatch, ngboost_version, constructor_handles_early_stopping):
    """没有验证数据时各版本都应使用全量样本并禁用早停。"""
    try:
        from hscredit.core.models.boosting import ngboost_model as module
    except Exception as exc:
        pytest.skip(f"当前环境无法导入NGBoost: {exc}")

    class FakeNGBClassifier(_ProbabilityFake):
        instance = None

        def __init__(self, **params):
            type(self).instance = self
            self.params = params
            self.best_val_loss_itr = None

        def fit(self, X, y, **kwargs):
            self.n_rows = len(y)
            self.fit_kwargs = kwargs
            return self

    monkeypatch.setattr(module.ngboost, "__version__", ngboost_version)
    monkeypatch.setattr(module, "NGBClassifier", FakeNGBClassifier)
    X, y = _binary_data()

    module.NGBoost(validation_fraction=0, early_stopping_rounds=2, random_state=23).fit(X, y, X_val=None, Y_val=None)

    fitted = FakeNGBClassifier.instance
    assert fitted.n_rows == len(y)
    assert "X_val" not in fitted.fit_kwargs
    assert "Y_val" not in fitted.fit_kwargs
    assert "early_stopping_rounds" not in fitted.fit_kwargs
    if constructor_handles_early_stopping:
        assert fitted.params["validation_fraction"] == 0
        assert fitted.params["early_stopping_rounds"] is None
    else:
        assert "early_stopping_rounds" not in fitted.params


@pytest.mark.parametrize(
    "ngboost_version, constructor_handles_early_stopping",
    [("0.5.10", False), ("0.5.11", True)],
)
def test_ngboost_preserves_native_validation_data_and_fit_early_stopping_across_versions(monkeypatch, ngboost_version, constructor_handles_early_stopping):
    """原生验证集参数不能被内部切分覆盖，fit 早停值仍应优先。"""
    try:
        from hscredit.core.models.boosting import ngboost_model as module
    except Exception as exc:
        pytest.skip(f"当前环境无法导入NGBoost: {exc}")

    class FakeNGBClassifier(_ProbabilityFake):
        instance = None

        def __init__(self, **params):
            type(self).instance = self
            self.params = params
            self.best_val_loss_itr = None

        def fit(self, X, y, **kwargs):
            self.n_rows = len(y)
            self.fit_kwargs = kwargs
            return self

    monkeypatch.setattr(module.ngboost, "__version__", ngboost_version)
    monkeypatch.setattr(module, "NGBClassifier", FakeNGBClassifier)
    X, y = _binary_data()
    X_val, y_val = X[:12], y[:12]

    module.NGBoost(validation_fraction=0.2, early_stopping_rounds=2, random_state=23).fit(X, y, X_val=X_val, Y_val=y_val, early_stopping_rounds=7)

    fitted = FakeNGBClassifier.instance
    assert fitted.n_rows == len(y)
    assert fitted.fit_kwargs["X_val"] is X_val
    assert fitted.fit_kwargs["Y_val"] is y_val
    if constructor_handles_early_stopping:
        assert fitted.params["early_stopping_rounds"] == 7
        assert "early_stopping_rounds" not in fitted.fit_kwargs
    else:
        assert fitted.fit_kwargs["early_stopping_rounds"] == 7


@pytest.mark.parametrize(
    "incomplete_validation",
    [
        {"X_val": np.zeros((2, 4))},
        {"Y_val": np.array([0, 1])},
        {"X_val": None, "Y_val": np.array([0, 1])},
        {"X_val": np.zeros((2, 4)), "Y_val": None},
    ],
)
def test_ngboost_rejects_incomplete_native_validation_data(monkeypatch, incomplete_validation):
    """原生验证集的 X_val/Y_val 必须成对提供。"""
    try:
        from hscredit.core.models.boosting import ngboost_model as module
    except Exception as exc:
        pytest.skip(f"当前环境无法导入NGBoost: {exc}")

    X, y = _binary_data()
    with pytest.raises(module.ValidationError, match="X_val.*Y_val.*同时"):
        module.NGBoost(validation_fraction=0, random_state=23).fit(X, y, **incomplete_validation)


def test_ngboost_accepts_backported_constructor_early_stopping_api(monkeypatch):
    """厂商回移新版构造器时应按实际签名兼容，不能只依赖版本字符串。"""
    try:
        from hscredit.core.models.boosting import ngboost_model as module
    except Exception as exc:
        pytest.skip(f"当前环境无法导入NGBoost: {exc}")

    class BackportedNGBClassifier(_ProbabilityFake):
        instance = None

        def __init__(self, validation_fraction=None, early_stopping_rounds=None, **params):
            type(self).instance = self
            self.validation_fraction = validation_fraction
            self.early_stopping_rounds = early_stopping_rounds
            self.best_val_loss_itr = None

        def fit(self, X, y, **kwargs):
            self.fit_kwargs = kwargs
            return self

    monkeypatch.setattr(module.ngboost, "__version__", "vendor-build")
    monkeypatch.setattr(module, "NGBClassifier", BackportedNGBClassifier)
    X, y = _binary_data()

    module.NGBoost(validation_fraction=0.2, early_stopping_rounds=2, random_state=23).fit(X, y)

    fitted = BackportedNGBClassifier.instance
    assert fitted.validation_fraction == pytest.approx(0.2)
    assert fitted.early_stopping_rounds == 2
    assert "early_stopping_rounds" not in fitted.fit_kwargs


@pytest.mark.parametrize(
    "ngboost_version, constructor_handles_early_stopping",
    [("0.3.12", False), ("0.5.11", True)],
)
def test_ngboost_native_params_use_the_same_versioned_early_stopping_route(monkeypatch, ngboost_version, constructor_handles_early_stopping):
    """原生 params 的早停配置必须先归一化，再按版本进入正确入口。"""
    try:
        from hscredit.core.models.boosting import ngboost_model as module
    except Exception as exc:
        pytest.skip(f"当前环境无法导入NGBoost: {exc}")

    class FakeNGBClassifier(_ProbabilityFake):
        instance = None

        def __init__(self, **params):
            type(self).instance = self
            self.params = params
            self.best_val_loss_itr = None

        def fit(self, X, y, **kwargs):
            self.fit_kwargs = kwargs
            return self

    monkeypatch.setattr(module.ngboost, "__version__", ngboost_version)
    monkeypatch.setattr(module, "NGBClassifier", FakeNGBClassifier)
    X, y = _binary_data()
    model = module.NGBoost(
        validation_fraction=0.1,
        early_stopping_rounds=1,
        random_state=23,
        params={"validation_fraction": 0.25, "early_stopping_rounds": 4},
    )

    model.fit(X, y)

    fitted = FakeNGBClassifier.instance
    assert model.validation_fraction == pytest.approx(0.25)
    assert model.early_stopping_rounds == 4
    if constructor_handles_early_stopping:
        assert fitted.params["validation_fraction"] == pytest.approx(0.25)
        assert fitted.params["early_stopping_rounds"] == 4
        assert "early_stopping_rounds" not in fitted.fit_kwargs
    else:
        assert "validation_fraction" not in fitted.params
        assert "early_stopping_rounds" not in fitted.params
        assert fitted.fit_kwargs["early_stopping_rounds"] == 4


def test_ngboost_base_learner_uses_public_random_state(monkeypatch):
    """基学习器必须复用公开随机种子，避免相同参数产生随机分裂差异。"""
    try:
        from hscredit.core.models.boosting import ngboost_model as module
    except Exception as exc:
        pytest.skip(f"当前环境无法导入NGBoost: {exc}")

    class FakeNGBClassifier(_ProbabilityFake):
        instance = None

        def __init__(self, **params):
            type(self).instance = self
            self.params = params
            self.best_val_loss_itr = None

        def fit(self, X, y, **kwargs):
            return self

    monkeypatch.setattr(module, "NGBClassifier", FakeNGBClassifier)
    X, y = _binary_data()

    module.NGBoost(validation_fraction=0, random_state=23).fit(X, y)

    assert FakeNGBClassifier.instance.params["Base"].random_state == 23


def test_ngboost_translates_singular_natural_gradient_error(monkeypatch):
    """自然梯度奇异矩阵应转换成稳定、可操作的中文异常。"""
    try:
        from hscredit.core.models.boosting import ngboost_model as module
        from hscredit.exceptions import ValidationError
    except Exception as exc:
        pytest.skip(f"当前环境无法导入NGBoost: {exc}")

    class SingularNGBClassifier:
        def __init__(self, **params):
            self.best_val_loss_itr = None

        def fit(self, X, y, **kwargs):
            raise np.linalg.LinAlgError("Singular matrix")

    monkeypatch.setattr(module, "NGBClassifier", SingularNGBClassifier)
    X, y = _binary_data()

    with pytest.raises(ValidationError, match="NGBoost训练失败.*自然梯度.*学习率.*叶节点") as error:
        module.NGBoost(validation_fraction=0, random_state=23).fit(X, y)

    assert isinstance(error.value.__cause__, np.linalg.LinAlgError)


@pytest.mark.parametrize(
    "natural_gradient, native_message",
    [(False, "Singular matrix"), (True, "SVD did not converge")],
)
def test_ngboost_preserves_linalg_errors_outside_singular_natural_gradient(monkeypatch, natural_gradient, native_message):
    """非自然梯度或非奇异矩阵错误必须保留底层异常语义。"""
    try:
        from hscredit.core.models.boosting import ngboost_model as module
    except Exception as exc:
        pytest.skip(f"当前环境无法导入NGBoost: {exc}")

    class FailingNGBClassifier:
        def __init__(self, **params):
            self.best_val_loss_itr = None

        def fit(self, X, y, **kwargs):
            raise np.linalg.LinAlgError(native_message)

    monkeypatch.setattr(module, "NGBClassifier", FailingNGBClassifier)
    X, y = _binary_data()

    with pytest.raises(np.linalg.LinAlgError, match=native_message):
        module.NGBoost(
            validation_fraction=0,
            natural_gradient=natural_gradient,
            random_state=23,
        ).fit(X, y)


def test_ngboost_auto_split_preserves_validation_weights(monkeypatch):
    try:
        from hscredit.core.models.boosting import ngboost_model as module
    except Exception as exc:
        pytest.skip(f"当前环境无法导入NGBoost: {exc}")

    class FakeNGBClassifier(_ProbabilityFake):
        instance = None

        def __init__(self, **params):
            type(self).instance = self
            self.best_val_loss_itr = None

        def fit(self, X, y, **kwargs):
            self.n_rows = len(y)
            self.fit_kwargs = kwargs
            return self

    monkeypatch.setattr(module, "NGBClassifier", FakeNGBClassifier)
    X, y = _binary_data()
    module.NGBoost(validation_fraction=0.2, early_stopping_rounds=2, random_state=23).fit(X, y, sample_weight=np.arange(1, 101))

    fitted = FakeNGBClassifier.instance
    assert fitted.n_rows == 80
    assert len(fitted.fit_kwargs["sample_weight"]) == 80
    assert len(fitted.fit_kwargs["val_sample_weight"]) == 20
