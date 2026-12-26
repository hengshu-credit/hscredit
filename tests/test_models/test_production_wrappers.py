"""组合模型的样本权重、字段和概率矩阵回归。"""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from hscredit import CalibratedModel, ProbabilityCalibrator, ProbabilityScoreCard
from hscredit.core.models.calibration import calibrate_model


@pytest.fixture
def data():
    X = pd.DataFrame({"甲": np.arange(40), "乙": np.arange(40) % 3}, index=np.arange(40)[::-1])
    y = np.tile([0, 1], 20)
    weights = np.where(y == 1, np.arange(len(y)) + 2.0, 1.0)
    return X, y, weights


def _nested(estimator):
    return Pipeline([("缩放", StandardScaler()), ("内部", Pipeline([("模型", estimator)]))])


def _wrapper(kind, estimator):
    if kind == "校准":
        return ProbabilityCalibrator(model=estimator, calib_ratio=0.3, random_state=5)
    return ProbabilityScoreCard(model=estimator, prefit=False)


@pytest.mark.parametrize("kind", ["评分卡", "校准"])
def test_nested_pipeline_routes_training_weight_in_partition_order(data, kind):
    X, y, weight = data
    model = _wrapper(kind, _nested(DummyClassifier(strategy="prior"))).fit(X, y, sample_weight=weight)
    train = np.arange(len(y))
    if kind == "校准":
        train, valid = train_test_split(train, test_size=0.3, stratify=y, random_state=5)
    expected = np.average(y[train], weights=weight[train])
    np.testing.assert_allclose(model.model_.predict_proba(X)[:, 1], expected)
    if kind == "校准":
        expected_brier = np.average((y[valid] - expected) ** 2, weights=weight[valid])
        assert model.calib_metrics_["original"]["brier_score"] == pytest.approx(expected_brier)


def test_nested_pipeline_respects_sklearn_metadata_routing(data):
    from sklearn import config_context, get_config

    if "enable_metadata_routing" not in get_config():
        pytest.skip("当前 sklearn 未提供元数据路由")
    X, y, weight = data
    with config_context(enable_metadata_routing=True):
        estimator = DummyClassifier(strategy="prior").set_fit_request(sample_weight=True)
        pipeline = _nested(estimator)
        pipeline.steps[0][1].set_fit_request(sample_weight=False)
        card = ProbabilityScoreCard(model=pipeline, prefit=False).fit(X, y, sample_weight=weight)
        np.testing.assert_allclose(card.predict_proba(X)[:, 1], np.average(y, weights=weight))


@pytest.mark.parametrize("kind", ["评分卡", "校准"])
def test_nested_pipeline_unsupported_terminal_weight_is_not_dropped(data, kind):
    X, y, weight = data
    model = _wrapper(kind, _nested(KNeighborsClassifier()))
    with pytest.raises(ValueError, match="KNeighborsClassifier.*不支持.*sample_weight"):
        model.fit(X, y, sample_weight=weight)
    assert not model._is_fitted
    model.fit(X, y)
    assert model.predict_proba(X).shape == (len(y), 2)


def test_calibration_split_cannot_have_zero_training_weight(data):
    X, y, weight = data
    model = _wrapper("校准", _nested(DummyClassifier()))
    train, _ = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=5)
    weight[train] = 0
    with pytest.raises(ValueError, match="总和大于0"):
        model.fit(X, y, sample_weight=weight)


def test_weighted_calibration_helper_and_report_use_same_raw_rows(data):
    X, y, weight = data
    model = LogisticRegression().fit(X, y)
    cal = calibrate_model(model, X, y, sample_weight=weight)
    report = cal.report(X, y, sample_weight=weight).set_index("指标")
    for label, key, predictor in [("校准前", "original", model), ("校准后", "calibrated", cal)]:
        brier = np.average((predictor.predict_proba(X)[:, 1] - y) ** 2, weights=weight)
        assert report.loc["Brier分数", label] == pytest.approx(brier)
        assert cal.calib_metrics_[key]["brier_score"] == pytest.approx(brier)


@pytest.mark.parametrize("method", ["report", "plot_reliability_diagram"])
def test_calibration_report_or_plot_rejects_unknown_labels(data, method):
    X, y, _ = data
    cal = calibrate_model(LogisticRegression().fit(X, y), X, y)
    y[0] = 7
    with pytest.raises(ValueError, match="标签"):
        getattr(cal, method)(X, y, **({"show": False} if method.startswith("plot") else {}))


def test_calibrated_inference_aligns_sklearn_serving_columns_and_explicit_first_class(data):
    X, y, _ = data
    model = LogisticRegression().fit(X, y)
    cal = calibrate_model(model, X, y, positive_class=0)
    serving = CalibratedModel(model, cal)
    reordered = X[["乙", "甲"]].assign(额外=1)
    np.testing.assert_allclose(serving.predict_proba(reordered), cal.predict_proba(X))
    with pytest.raises(ValueError, match="甲"):
        serving.predict_proba(X[["乙"]])


@pytest.mark.parametrize("kind", ["评分卡", "校准", "校准组合"])
@pytest.mark.parametrize("values, rows", [([0.6, 0.1], 40), ([0.5, 0.5], 39), ([np.nan, 0.7], 40)])
def test_wrappers_reject_inconsistent_base_probabilities(data, monkeypatch, kind, values, rows):
    X, y, _ = data
    base = LogisticRegression().fit(X, y)
    if kind == "评分卡":
        wrapper = ProbabilityScoreCard(model=base, prefit=True).fit(X, y)
    else:
        cal = calibrate_model(base, X, y)
        wrapper = CalibratedModel(base, cal) if kind == "校准组合" else cal
    monkeypatch.setattr(base, "predict_proba", lambda X: np.tile(values, (rows, 1)))
    with pytest.raises(ValueError, match="概率"):
        wrapper.predict_proba(X)
    if kind == "评分卡":
        with pytest.raises(ValueError, match="概率"):
            wrapper.predict_score(X)


def test_calibration_helper_preserves_target_and_passes_evaluation_options(data):
    X, y, weight = data
    base = LogisticRegression().fit(X, y)
    frame = X.assign(FPD=y)
    cal = calibrate_model(base, frame, target="FPD", eval_set={"验证": frame}, eval_metric="brier", eval_sample_weight=weight)
    assert cal.target == cal.target_ == "FPD"
    result = cal.get_eval_results()
    assert result["数据集"].tolist() == ["验证"]
    assert result.loc[0, "数值"] == pytest.approx(np.average((cal.predict_proba(X)[:, 1] - y) ** 2, weights=weight))


def test_probability_scorecard_report_respects_target_and_explicit_positive_class(data):
    X, y, _ = data
    y = np.where(y, "正常", "逾期")
    y[:8] = "逾期"
    card = ProbabilityScoreCard(model=LogisticRegression(), target="状态", positive_class="逾期").fit(X.assign(状态=y))
    result = card.report(X.assign(状态=y))
    assert result["样本数"].sum() == len(y)
    assert result["坏样本数"].sum() == (y == "逾期").sum()
    explicit = card.report(X.assign(状态=y), y=np.full(len(y), "正常"))
    assert explicit["坏样本数"].sum() == 0
    assert explicit["KS"].eq(0).all()


@pytest.mark.parametrize("method", ["quantile", "uniform"])
def test_scorecard_report_ties_single_class_and_cumulative_ks(method):
    card = ProbabilityScoreCard().fit(proba=[0.05, 0.1, 0.2])
    scores = [500, 500, 500, 500, 500, 600, 600, 700]
    labels = [1, 1, 1, 0, 0, 1, 0, 0]
    table = card.report(scores=scores, y=labels, method=method, max_n_bins=3)
    assert table["样本数"].tolist() == [5, 2, 1]
    assert table["坏样本数"].tolist() == [3, 1, 0]
    assert table["坏样本率"].tolist() == ["60.00%", "50.00%", "0.00%"]
    np.testing.assert_allclose(table["KS"], [abs(3 / 4 - 2 / 4), abs(4 / 4 - 3 / 4), 0.0])
    assert card.report(scores=scores, y=np.ones(8), method=method, max_n_bins=3)["KS"].eq(0).all()
    counts = card.report(scores=scores, method=method, max_n_bins=3)
    pd.testing.assert_frame_equal(counts, table[["评分区间", "样本数"]])


@pytest.mark.parametrize("params", [{"method": "typo"}, {"max_n_bins": True}, {"y": [0, 2]}, {"scores": [600, np.nan]}])
def test_scorecard_report_rejects_invalid_inputs(params):
    card = ProbabilityScoreCard().fit(proba=[0.05, 0.1])
    with pytest.raises(ValueError, match="评分|分箱|标签|max_n_bins|method"):
        card.report(**{"scores": [600, 650], "y": [0, 1], **params})


def test_scorecard_numeric_export_keeps_precision_and_occupied_bin_positions():
    from hscredit import ScoreCard
    from hscredit.core.models.scorecard.model_scorecard import _score_bad_rate_table

    scores = [900, 100, 100, 100, 900, 900, 900]
    labels = [0, 0, 1, 0, 1, 1, 1]
    options = {"method": "uniform", "max_n_bins": 5, "numeric": True}
    table, codes = _score_bad_rate_table(scores, labels, return_codes=True, **options)
    np.testing.assert_array_equal(codes, [1, 0, 0, 0, 1, 1, 1])
    # 高分档风险高，累计从高分档向低分档。两个分档分别有 1/3、3/4 坏样本。
    np.testing.assert_allclose(table["坏样本率"], [1 / 3, 3 / 4])
    np.testing.assert_allclose(table["Odds"], [2, 1 / 3])
    np.testing.assert_allclose(table["累计好样本占比"], [1, 1 / 3])
    np.testing.assert_allclose(table["累计坏样本占比"], [1, 3 / 4])
    np.testing.assert_allclose(table["KS"], [0, 3 / 4 - 1 / 3])
    card = ProbabilityScoreCard().fit(proba=[0.05, 0.1])
    psc = card.score_to_bad_rate_table(scores, labels, **options)
    sc = ScoreCard().score_to_bad_rate_table(scores, labels, **options)
    np.testing.assert_allclose(psc["Odds(好:坏)"], sc["Odds"])
    np.testing.assert_allclose(psc["KS"], sc["KS"])
