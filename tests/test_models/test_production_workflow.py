"""从原始样本验证模型训练、独立评估、报告及推理制品的同一性。"""

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import hscredit as hc
from hscredit.core.rules import Rule


@pytest.fixture
def tied():
    X = pd.DataFrame({"金额": np.zeros(8), "次数": np.zeros(8)})
    y = np.array([0, 1] * 4)
    return X, y


def test_native_decision_on_probability_ties_is_used_everywhere(tied):
    X, y = tied
    w = np.array([1, 3] * 4)
    model = hc.LogisticRegression(calculate_stats=False, target="逾期")
    metrics = ["accuracy", "precision", "recall", "f1", "LIFT@10%", "brier", "auc", "ks", "gini"]
    model.fit(X, y, eval_set=(X, y), eval_metric=metrics, eval_sample_weight=w)
    np.testing.assert_array_equal(model.predict(X), np.zeros(len(X)))
    expected = {"Accuracy": 0.25, "Precision": 0, "Recall": 0, "F1": 0, "LIFT@10%": 1, "Brier": 0.25, "AUC": 0.5, "KS": 0, "Gini": 0}
    assert model.evaluate(X, y, metrics=metrics, sample_weight=w) == pytest.approx(expected)
    assert model.evaluate(X, y, positive_class=0, metrics="recall") == {"Recall": 1}
    assert model.get_eval_results().set_index("指标")["数值"].to_dict() == pytest.approx(expected)
    for datasets in [(X, y), X.assign(逾期=y), {"数据集1": (X, y)}]:
        report = model.model_report(datasets, metrics=metrics, sample_weight=w, show_weighted_metrics=True, n_jobs=1, verbose=False)
        table = report.get_metrics().set_index("统计项")
        assert table["数据集1（加权）"].loc[list(expected)].to_dict() == pytest.approx(expected)
        assert table.loc["Accuracy", "数据集1"] == 0.5
        assert table.loc["坏样本率", "数据集1"] == 0.5


def test_single_class_monitoring_window_and_zero_weight_class(tied):
    X, y = tied
    model = hc.RandomForest(n_estimators=2, random_state=3, n_jobs=1).fit(X, y, eval_set=(X, y * 0))
    values = model.get_eval_results().set_index("指标")["数值"]
    assert values["KS"] == 0 and np.isnan(values["AUC"])
    assert np.isfinite(values["LogLoss"])
    report = model.model_report({"单类": (X, y * 0), "两类": (X, y)}, sample_weight={"单类": np.ones(8), "两类": 1 - y}, show_weighted_metrics=True, verbose=False)
    table = report.get_metrics().set_index("统计项")
    for key in ["单类", "两类（加权）"]:
        assert table.loc["KS", key] == 0 and np.isnan(table.loc["AUC", key])


def test_duplicate_names_cannot_overwrite_metrics_or_datasets(tied):
    X, y = tied
    model = hc.LogisticRegression(calculate_stats=False).fit(X, y)
    for metrics in [["lift", "lift_10"], [hc.get_metric("brier", name="AUC"), "auc"], ["auc", "AUC"]]:
        with pytest.raises(ValueError, match="重复"):
            model.evaluate(X, y, metrics=metrics)
        with pytest.raises(ValueError, match="重复|冲突"):
            model.model_report({"样本": (X, y)}, metrics=metrics, verbose=False)
    with pytest.raises(ValueError, match="重复"):
        model.model_report({1: (X, y), "1": (X, 1 - y)}, verbose=False)
    with pytest.raises(ValueError, match="原始分数"):
        model.model_report((X, y), prediction_kwargs={"raw_score": True}, verbose=False)


def test_probability_metrics_do_not_call_predict(tied, monkeypatch):
    X, y = tied
    model = hc.RandomForest(n_estimators=3, n_jobs=1).fit(X, y)
    monkeypatch.setattr(model, "predict", lambda *args: pytest.fail("概率指标不应触发二次预测"))
    assert model.evaluate(X, y, metrics=" AUC ") == {"AUC": 0.5}


@pytest.mark.parametrize("positive,negative", [(0, 1), ("坏", "好")])
def test_named_positive_class_matches_report_and_score_table(positive, negative):
    from sklearn.linear_model import LogisticRegression

    X = pd.DataFrame({"特征": np.arange(20)})
    y = np.where(X["特征"] < 4, positive, negative)
    model = hc.ProbabilityScoreCard(model=LogisticRegression(), target="标签", positive_class=positive, prefit=False).fit(X, y)
    expected = model.evaluate(X, y, metrics=["auc", "brier"])
    report = model.model_report({"直接": (X, y), "标签列": X.assign(标签=y)}, metrics=["auc", "brier"], verbose=False, n_jobs=1)
    values = report.get_metrics().set_index("统计项")
    for column in ("直接", "标签列"):
        assert values.loc["坏样本率", column] == 0.2
        assert values.loc["Brier", column] == pytest.approx(expected["Brier"])
        assert values.loc["AUC", column] == expected["AUC"] == 1
    assert report._scorecard_bad_rate_table(3)["坏样本数"].sum() == 8


def test_load_checks_requested_estimator_type(tied, tmp_path):
    X, y = tied
    model = hc.RandomForest(n_estimators=3, n_jobs=1).fit(X, y)
    path = model.save(tmp_path / "模型.joblib")
    assert isinstance(hc.BaseRiskModel.load(path), hc.RandomForest)
    with pytest.raises(TypeError, match="ExtraTrees"):
        hc.ExtraTrees.load(path)


def test_excel_keeps_weighted_metric_precision(tmp_path):
    from openpyxl import load_workbook

    X = pd.DataFrame({"特征": np.arange(48)})
    y = np.tile([1, 0, 0, 0], 12)
    weights = np.arange(len(X)) + 1
    model = hc.RandomForest(n_estimators=4, n_jobs=1, random_state=7).fit(X, y)
    report = model.model_report((X, y), metrics=["brier"], sample_weight=weights, show_weighted_metrics=True, n_jobs=1, verbose=False)
    path = tmp_path / "精度.xlsx"
    report.to_excel(path, with_plots=False, mode="strict", include_sample_records=False, max_n_bins=3)
    workbook = load_workbook(path, read_only=True)
    try:
        row = next(row for row in workbook["2-模型性能"].values if "Brier" in row)
        expected = np.average((y - model.predict_proba(X)[:, 1]) ** 2, weights=weights)
        assert row[row.index("Brier") + 2] == pytest.approx(expected, abs=1e-13)
    finally:
        workbook.close()


@pytest.mark.parametrize("kind", ["pipeline", "rules", "calibrator", "calibrated", "scorecard", "round"])
def test_inference_roundtrip_and_nested_training_state(tmp_path, kind):
    X = pd.DataFrame({"分数": np.tile([0, 1, 2, 3], 20), "金额": np.arange(80)})
    y = np.tile([0, 1, 0, 1], 20)
    model = hc.LogisticRegression(calculate_stats=False)
    pipeline = make_pipeline(StandardScaler(), model).fit(X, y)
    if kind == "pipeline":
        wrapper = hc.ProbabilityScoreCard(model=pipeline, prefit=True)
    elif kind == "rules":
        wrapper = hc.RulesClassifier(rules=[Rule("分数 > 0")], n_jobs=1)
    elif kind in ("scorecard", "round"):
        binner = hc.OptimalBinning(method="quantile", max_n_bins=4).fit(X, y)
        X = binner.transform(X, metric="woe")
        wrapper = (hc.ScoreCard if kind == "scorecard" else hc.RoundScoreCard)(binner=binner)
    else:
        wrapper = hc.ProbabilityCalibrator(model=pipeline, calib_ratio=None)
    wrapper.fit(X, y, eval_set=(X, y))
    if kind == "calibrated":
        wrapper = hc.CalibratedModel(pipeline, wrapper)
    model.tuner = {"原始数据": X}
    expected = wrapper.predict_proba(X)
    restored = type(wrapper).load_inference(wrapper.save_inference(tmp_path / f"{kind}.joblib"))
    np.testing.assert_allclose(restored.predict_proba(X), expected)
    assert restored.get_eval_results().empty and restored.get_training_history().empty
    assert not hasattr(restored, "native_params_")
    if kind == "pipeline":
        assert restored.model_.steps[-1][1].tuner is None
        assert restored.model_.steps[-1][1].get_training_history().empty
        assert not hasattr(restored.transformer_, "train_proba_")
    assert model.tuner["原始数据"] is X


@pytest.mark.parametrize("direction", ["ascending", "descending"])
def test_score_reference_and_observed_odds_use_bad_over_good(direction):
    X = pd.DataFrame({"特征": np.tile([0.0, 1.0, 2.0, 3.0], 10)})
    y = np.tile([0, 0, 1, 0], 10)
    card = hc.ScoreCard(direction=direction, lower=0, upper=1000, base_score=600, pdo=50, base_odds=4, rate=2, calculate_stats=False).fit(X, y)
    # 坏好比从 1/4 加倍至 1/2，递减刻度 550 分，递增刻度为镜像后的 450 分。
    score = 550 if direction == "descending" else 450
    scores = [score] * 3
    table = card.score_to_probability_table(scores, y=[1, 0, 0], max_n_bins=3)
    assert table.loc[0, "实际Odds"] == table.loc[0, "理论Odds"] == "0.50"
    assert table.loc[0, "实际逾期率"] == table.loc[0, "理论逾期率"] == "33.33%"
    reference = card.score_odds_reference.set_index("评分")
    assert reference.loc[score, "理论逾期率"] == pytest.approx(1 / 3, abs=1e-6)
    assert card.get_score_reference_by_prob((1 / 3, 1 / 3), 1).loc[0, "评分"] == score
    np.testing.assert_allclose(card.inverse_transform(scores), 1 / 3)
    assert np.isfinite(card.inverse_transform([-1e8, 1e8])).all()
    custom = card.score_to_probability_table([400, 450, 500, 600], method="custom", score_bins=[400, 500, 600], y=[0, 1, 1, 1])
    assert custom["样本数"].tolist() == [2, 2]
    assert custom["坏样本数"].tolist() == [1, 2]
    assert custom["实际Odds"].tolist() == ["1.00", "inf"]
    with pytest.raises(ValueError, match="覆盖"):
        card.score_to_probability_table([400, 600], method="custom", score_bins=[450, 550])
