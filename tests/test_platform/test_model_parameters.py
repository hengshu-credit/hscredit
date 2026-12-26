"""核对模型参数目录、任务校验、实际构造和拟合的参数绑定。"""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from hscredit.web.analysis import model_fit_options, model_pipeline
from hscredit.web.models import make_model, model_catalog
from hscredit.web.server import JobRequest, validate_job


def _request(key, params, fit=None):
    return JobRequest(kind="model", dataset_id="demo", target="标签", features=["评分"], models=[key], model_params={key: params}, model_fit_params={key: fit or {}}).dict()


@pytest.fixture
def data():
    return pd.DataFrame({"评分": np.arange(100), "标签": np.arange(100) % 3 == 1, "权重": np.arange(100) + 1}).astype({"标签": int})


def test_inherited_model_options_and_native_options_survive_clone(data):
    params = {"n_estimators": 2, "max_history": 7, "bootstrap": False, "max_leaf_nodes": 3}
    validate_job(data, _request("random_forest", params))
    estimator = clone(make_model("random_forest", params, 31)[0])
    estimator.fit(data[["评分"]], data["标签"])
    assert estimator.max_history == 7
    assert estimator._model.max_leaf_nodes == 3
    assert not estimator._model.bootstrap


def test_low_positive_regularization_and_short_iterations_are_valid(data):
    config = _request("logistic", {"C": 1e-7, "max_iter": 5})
    validate_job(data, config)
    estimator, _ = make_model("logistic", config["model_params"]["logistic"], 42)
    assert estimator.max_iter == 5 and estimator.C == 1e-7
    for options in ({"C": 0}, {"C": -1}, {"max_iter": 0}, {"max_iter": 1.5}, {"max_iter": 10001}):
        with pytest.raises(ValueError):
            validate_job(data, _request("logistic", options))


def test_scorecard_weight_is_sliced_and_passed_to_training(data, monkeypatch):
    from hscredit.core.models import ScoreCard

    captured = {}
    fit = {"sample_weight": "权重"}
    validate_job(data, _request("scorecard", {}, fit))
    rows = data.index[1::2]
    pipe = model_pipeline("scorecard", {}, ["评分"], [], 42)
    monkeypatch.setattr(ScoreCard, "fit", lambda self, X, y, **kwargs: captured.update(kwargs))
    pipe.fit(data.loc[rows, ["评分"]], data.loc[rows, "标签"], **model_fit_options(fit, data, rows))
    np.testing.assert_array_equal(captured["sample_weight"], data.loc[rows, "权重"])
    assert captured["input_type"] == "raw"


def test_boosting_native_aliases_and_fit_options_are_bound(data):
    from hscredit.web.flow_training import FoldClassifier

    catalog = model_catalog()
    if catalog["lightgbm"]["available"]:
        params = {"n_estimators": 2, "min_data_in_leaf": 4, "cat_smooth": 6, "verbosity": -1}
        validate_job(data, _request("lightgbm", params, {"verbose": False}))
        estimator, _ = make_model("lightgbm", params, 17)
        estimator.fit(data[["评分"]], data["标签"], verbose=False)
        assert estimator._model.booster_.params["cat_smooth"] == 6
        assert estimator._model.min_child_samples == 4
        recipe = dict(model="lightgbm", settings={**params, "eta": 0.03}, seed=17, regression=False, pending=(), fitted=(), unlabeled=None, pretraining={})
        fold = FoldClassifier(recipe, learning_rate=0.2).fit(data[["评分"]], data["标签"])
        assert fold.model_.named_steps["model"]._model.learning_rate == 0.2
        assert recipe["settings"]["eta"] == 0.03
    if catalog["ngboost"]["available"]:
        params = {"n_estimators": 2, "tol": 0.002}
        validate_job(data, _request("ngboost", params, {"early_stopping_rounds": 2}))
        estimator, _ = make_model("ngboost", params, 17)
        estimator.fit(data[["评分"]], data["标签"])
        assert estimator._model.tol == 0.002
    if catalog["xgboost"]["available"]:
        validate_job(data, _request("xgboost", {"eta": 0.03}))
        with pytest.raises(ValueError, match="learning_rate"):
            validate_job(data, _request("xgboost", {"eta": -1}))


def test_platform_owned_or_invalid_keys_are_not_advertised(data):
    for item in model_catalog().values():
        assert not item["extra_params"].keys() & {"params", "target", "train_dir", "snapshot_file", "input_model", "forcedbins_filename", "machines", "nthread", "num_threads", "allow_writing_files"}
        assert not item["fit_params"].keys() & {"eval_set", "input_type", "init_model", "xgb_model", "callbacks", "plot_file", "snapshot_file", "column_description", "log_cout"}
    with pytest.raises(ValueError, match="wrong_parameter"):
        validate_job(data, _request("random_forest", {"wrong_parameter": True}))
    with pytest.raises(ValueError, match="eval_set"):
        validate_job(data, _request("random_forest", {}, {"eval_set": "样本"}))
