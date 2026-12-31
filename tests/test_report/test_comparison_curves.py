"""从手算样本、原始行及大表核对模型对比曲线。"""

import json

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from hscredit.core.models.losses.business_metrics import TopKCaptureMetric, TopKLiftMetric
from hscredit.report._comparison_curves import comparison_curves

KEYS = {"ROC", "KS", "PR", "LIFT", "增益", "校准", "准确率", "精确率", "召回率", "F1"}


def test_hand_calculated_ties_and_step_integral():
    labels = [1, 0, 1, 0]
    scores = [0.9, 0.7, 0.7, 0.1]
    curves = comparison_curves(labels, scores, 0.7)
    assert set(curves) == KEYS
    assert curves["ROC"] == [[0, 0], [0, 0.5], [0.5, 1], [1, 1]]
    assert curves["KS"] == [[0, 0], [0.25, 0.5], [0.75, 0.5], [1, 0]]
    assert curves["PR"] == [[0, 1], [0.5, 1], [1, 2 / 3], [1, 0.5]]
    recall, precision = np.asarray(curves["PR"]).T
    assert np.dot(np.diff(recall), precision[1:]) == pytest.approx(5 / 6)
    # 选前 2 人时，0.7 同分的一好一坏各占半个名额，累计捕获 1.5 个坏样本。
    assert dict(curves["LIFT"])[0.5] == 1.5
    assert dict(curves["增益"])[0.5] == 0.75
    assert [dict(curves[key])[0.7] for key in ("准确率", "精确率", "召回率", "F1")] == [0.75, 2 / 3, 1, 0.8]
    assert curves == comparison_curves(labels[::-1], scores[::-1], 0.7)


@pytest.mark.parametrize("direction", ["higher_risk", "higher_safe"])
def test_risk_direction_and_probability_metrics(direction):
    y = np.array([0, 1, 1, 0, 0, 1, 0, 0])
    p = np.array([0.98, 0.2, 0.3, 0.98, 0.5, 0.5, 0.1, 1])
    curves = comparison_curves(y, p, 0.225, direction=direction)
    risk = p if direction == "higher_risk" else -p
    fpr, tpr = np.asarray(curves["ROC"]).T
    assert np.dot(np.diff(fpr), (tpr[1:] + tpr[:-1]) / 2) == pytest.approx(roc_auc_score(y, risk))
    for x, gap in curves["KS"][1:]:
        selected = risk >= np.sort(risk)[-round(x * len(y))]
        assert selected.mean() == pytest.approx(x)
        assert abs(selected[y == 1].mean() - selected[y == 0].mean()) == pytest.approx(gap)
    recall, precision = np.asarray(curves["PR"]).T
    assert np.dot(np.diff(recall), precision[1:]) == pytest.approx(average_precision_score(y, p))
    for threshold, accuracy in curves["准确率"]:
        selected = p >= threshold
        hits = y[selected].sum()
        assert accuracy == pytest.approx((selected == y).mean())
        assert dict(curves["精确率"])[threshold] == pytest.approx(hits / selected.sum())
        assert dict(curves["召回率"])[threshold] == pytest.approx(hits / y.sum())
        assert dict(curves["F1"])[threshold] == pytest.approx(2 * hits / (selected.sum() + y.sum()))


def test_non_integer_quota_with_tied_boundary():
    # 11 人中取前 10% 为 2 人。第二名三人并列，按比例捕获其中的两个坏样本。
    y = [1, 0, 1, 1] + [0] * 7
    p = [1, 0.8, 0.8, 0.8] + [0.2] * 7
    curves = comparison_curves(y, p, 0.5)
    captured = 1 + 2 / 3
    assert dict(curves["LIFT"])[0.1] == pytest.approx((captured / 2) / (3 / 11))
    assert dict(curves["增益"])[0.1] == pytest.approx(captured / 3)
    for ratio, lift in curves["LIFT"]:
        assert lift == pytest.approx(TopKLiftMetric(ratio)(y, p))
        assert dict(curves["增益"])[ratio] == pytest.approx(TopKCaptureMetric(ratio)(y, p))


def test_calibration_and_threshold_endpoints():
    curves = comparison_curves([0, 1, 0, 1, 0], [0, 0.06, 0.1, 0.9, 1], 0.37)
    np.testing.assert_allclose(curves["校准"], [[0.03, 0.5], [0.1, 0], [0.95, 0.5]])
    assert curves["准确率"][0] == [0, 2 / 5]
    assert curves["准确率"][-1] == [1, 2 / 5]
    assert dict(curves["精确率"])[0.37] == 0.5
    assert dict(curves["召回率"])[0.37] == 0.5


def test_empty_single_class_and_constant_scores():
    assert comparison_curves([], [], 0.5) == {k: [] for k in KEYS}
    good_only = comparison_curves([0, 0], [0.4, 0.4], 0.5)
    assert all(good_only[key] == [] for key in ("ROC", "KS", "PR", "LIFT", "增益"))
    assert all(dict(good_only[key])[0.5] == 0 for key in ("精确率", "召回率", "F1"))
    bad_only = comparison_curves([1], [0.0], 0.0)
    assert bad_only["ROC"] == bad_only["KS"] == []
    assert bad_only["校准"] == [[0, 1]]
    assert bad_only["PR"] == [[0, 1], [1, 1]]
    assert bad_only["F1"] == [[0, 1], [1, 0]]
    tied = comparison_curves([1, 0, 1], [0.4] * 3, 1)
    assert tied["ROC"] == [[0, 0], [1, 1]]
    assert tied["KS"] == [[0, 0], [1, 0]]
    assert all(v == pytest.approx(1) for _, v in tied["LIFT"])
    json.dumps([good_only, bad_only, tied], allow_nan=False)


def test_large_curves_preserve_full_sample_landmarks():
    n = 100_003
    # 最大 KS 不在均匀抽点处。
    positives = 7_919
    y = np.arange(n) < positives
    p = np.linspace(0.99, 0.01, n)
    threshold = 0.87654321
    curves = comparison_curves(y, p, threshold)
    for points in curves.values():
        assert 0 < len(points) <= 251
        assert np.all(np.diff(np.asarray(points)[:, 0]) >= 0)
    assert [positives / n, 1.0] in curves["KS"]
    assert [0.0, 1.0] in curves["ROC"]
    assert curves["ROC"][0] == [0, 0] and curves["ROC"][-1] == [1, 1]
    assert dict(curves["增益"])[0.1] == 1
    assert dict(curves["LIFT"])[0.1] == pytest.approx(n / 10_001)
    selected = np.count_nonzero(p >= threshold)
    assert dict(curves["准确率"])[threshold] == pytest.approx(1 - (selected - positives) / n)
    assert dict(curves["精确率"])[threshold] == pytest.approx(positives / selected)
    assert dict(curves["召回率"])[threshold] == 1
    assert dict(curves["F1"])[threshold] == pytest.approx(2 * positives / (positives + selected))
    json.dumps(curves, allow_nan=False)
