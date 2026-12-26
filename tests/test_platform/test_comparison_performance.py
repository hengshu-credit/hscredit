"""验证宽表模型对比中的字段复用、分箱语义与工作簿资源边界。"""

import joblib
import numpy as np
import pandas as pd
import pytest
from openpyxl import Workbook, load_workbook
from sklearn.ensemble import RandomForestClassifier

from hscredit.core.binning import _categorical as categories
from hscredit.web.analysis import _model_preprocessor, model_pipeline
from hscredit.web.experiments import evaluate_model
from hscredit.web.server import JobRequest


def test_model_report_progress_advances_between_and_within_labels():
    from hscredit.web.analysis import _report_callback

    events = []
    for index in range(2):
        notify = _report_callback(lambda position, total, message: events.append((position / total, message)), index, 2, f"标签 {index + 1}/2 · ")
        notify("评估")
        notify("特征分箱", 1, 100)
        notify("特征分箱", 50, 100)
        notify("绘图", 0, 100)
        notify("绘图", 90, 100)
        notify("写入工作簿")
        notify("登记工作簿")
    assert events[0] == (0, "标签 1/2 · 评估")
    assert events[4][1] == "标签 1/2 · 绘图 90/100"
    assert all(left[0] < right[0] for left, right in zip(events, events[1:]))
    assert events[6][0] < 0.5 == events[7][0] and events[-1][0] < 1


@pytest.mark.parametrize("dtype", ["date", "text"])
def test_high_cardinality_does_not_scan_once_per_value(dtype, monkeypatch):
    size = 10000
    sequence = pd.date_range("2020-01-01", periods=size, freq="min") if dtype == "date" else [str(i) for i in range(size)]
    x = pd.Series(sequence, index=np.arange(size) // 2)
    y = pd.Series(np.arange(size) % 2, index=x.index)
    # 唯一类别的坏率恰好是其标签，平局应保持首次出现顺序。
    expected = np.argsort(y.to_numpy(), kind="stable")
    inverse = np.argsort(expected)
    monkeypatch.setattr(categories, "_typed_mask", lambda *args: pytest.fail("禁止逐类别扫描整列"))
    order = categories.resolve_category_order("字段", x, y)
    assert order == x.iloc[expected].tolist()
    encoded = categories.encode_ordered_categories(x, order)
    assert encoded.index.equals(x.index)
    np.testing.assert_array_equal(encoded.to_numpy(), inverse)
    groups = categories.restore_category_groups(order, [2500, 7500])
    np.testing.assert_array_equal(categories.assign_category_groups("字段", x, groups), np.searchsorted([2500, 7500], inverse, side="right"))


def test_type_safe_lookup_for_special_missing_and_unknown():
    series = pd.Series([True, 1, np.int64(1), 1.0, "1", None, np.nan, "", "?", [1]], dtype=object)
    groups = [[True], [1], [1.0], ["1", None], [[1]]]
    bins = categories.assign_category_groups("混合", series, groups, special_codes=[True, "", np.nan])
    np.testing.assert_array_equal(bins, [0, 1, 1, 2, 3, 3, 3, -2, -3, 4])
    assert len(categories.unique_non_missing_typed(series)) == 7


@pytest.mark.parametrize("key", ["lightgbm", "xgboost"])
def test_boosting_column_aliases_survive_export_without_changing_data(tmp_path, key):
    x = pd.DataFrame({"数值 <1": np.arange(100), '渠道"': ["甲:乙", "甲%3A乙", "[一]", "{二}", "a,b"] * 20})
    y = np.arange(len(x)) % 2
    model = model_pipeline(key, {"n_estimators": 2}, ["数值 <1"], ['渠道"'], 42).fit(x, y)
    prepared = model[:-1].transform(x)
    ordinary = _model_preprocessor(["数值 <1"], ['渠道"']).fit_transform(x, y)
    assert prepared.columns.is_unique and not prepared.columns.str.contains(r'[\s\[\]{}":,<>\\]').any()
    np.testing.assert_array_equal(prepared, ordinary)
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    np.testing.assert_array_equal(joblib.load(path).predict_proba(x), model.predict_proba(x))


def test_comparison_reuses_only_same_label_and_keeps_model_rankings(tmp_path, monkeypatch):
    from hscredit.report import model_report as module

    rng = np.random.default_rng(81)
    x = pd.DataFrame(rng.normal(size=(200, 2)), columns=["甲", "乙"])
    labels = {"口径一": (x["甲"] > 0).astype(int), "口径二": (x["乙"] > 0).astype(int)}
    frames = {"训练集": x}
    config = JobRequest(kind="model", dataset_id="sample", features=list(x), workflow=True, model_mode="compare").dict()
    cache = {}
    rendered = []
    original = module._render_feature_plots

    def observe(task):
        rendered.append(task[0])
        return original(task)

    monkeypatch.setattr(module, "_render_feature_plots", observe)
    first_features = []
    for key, y in labels.items():
        model = RandomForestClassifier(n_estimators=10, random_state=42).fit(x, y)
        evaluate_model(model, key, x, y, frames, {"训练集": labels}, config, tmp_path, {}, comparison=cache)
        with open(tmp_path / f"report_{key}.xlsx", "rb") as f:
            book = load_workbook(f, data_only=True)
            sheet = book["3-入模变量分析"]
            assert len(sheet._images) >= 4
            rows = sheet.values
            header = next(row for row in rows if "特征名" in row and "特征重要性%" in row)
            first_features.append(next(rows)[header.index("特征名")])
            book.close()
    assert first_features == ["甲", "乙"]
    assert sorted(rendered) == ["乙", "乙", "甲", "甲"]
    assert len(cache) == 2
    assert cache["口径一", ("训练集",)]["metrics"].loc["甲", "KS"] != cache["口径二", ("训练集",)]["metrics"].loc["甲", "KS"]


def test_sparse_title_layout_keeps_width_without_creating_empty_rectangles():
    from hscredit.excel import ExcelWriter
    from hscredit.report._model_layout import fit_report_titles

    sheet = Workbook().active
    sheet["B2"] = "三、入模变量分析"
    sheet.cell(3, 500, "末列")
    sheet["B4"] = "1、特征明细"
    sheet.cell(10000, 6, "末行")
    ExcelWriter().adjust_columns_width(sheet)
    fit_report_titles(sheet)
    assert len(sheet._cells) < 600
    assert {r.min_row: r.max_col for r in sheet.merged_cells.ranges} == {2: 500, 4: 6}


def test_probability_scorecard_over_budget_still_exports_actual_coefficients(tmp_path):
    from hscredit import LogisticRegression, ProbabilityScoreCard
    from hscredit.report import ModelReport

    rng = np.random.default_rng(8)
    frame = pd.DataFrame(rng.normal(size=(200, 2)), columns=["甲", "乙"])
    y = pd.Series((frame["甲"] + rng.normal(size=200) > 0).astype(int))
    model = ProbabilityScoreCard(model=LogisticRegression(calculate_stats=True, max_dense_bytes=32))
    with pytest.warns(UserWarning, match="超过 max_dense_bytes"):
        model.fit(frame, y)
    assert model.model_.statistics_status_["状态"] == "超出预算"
    report = ModelReport(model, X_train=frame, y_train=y, X_test=frame, y_test=y, n_jobs=1)
    status = report.to_excel(str(tmp_path / "score.xlsx"), mode="strict", return_result=True)
    status.ensure_publishable()
    expected = np.r_[model.model_.intercept_.ravel(), model.model_.coef_.ravel()]
    np.testing.assert_array_equal(report._scorecard_lr_summary()["系数"], expected)
    chart = (tmp_path / "score_assets" / "plot_weights.png").read_bytes()
    book = load_workbook(tmp_path / "score.xlsx")
    try:
        assert any(pic._data() == chart for pic in book["5-模型参数"]._images)
    finally:
        book.close()
