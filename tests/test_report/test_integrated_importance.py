"""整合重要性图复用报告解释结果，TOP32 只限制展示且保持标签对齐。"""

import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression

from hscredit.report import ModelReport
from hscredit.report._shap_importance_report import write_importance
from hscredit.excel import ExcelWriter
from hscredit.core import viz


class NoNativeRegressor(RegressorMixin, BaseEstimator):
    _supports_native_feature_importance = False

    def fit(self, X, y):
        self.feature_names_in_ = X.columns.to_numpy()
        return self

    def predict(self, X):
        return X.select_dtypes("number").sum(axis=1).to_numpy()


def test_auto_shap_uses_full_model_input_and_reuses_explanation(tmp_path, monkeypatch):
    from hscredit.core.models.explainability import ModelExplainer

    X = pd.DataFrame(np.random.default_rng(42).normal(size=(40, 7)), columns=list("甲乙丙丁戊己庚"))
    model = NoNativeRegressor().fit(X, X.sum(axis=1))
    report = ModelReport(model, datasets={"训练": (X.assign(订单号=range(len(X))), model.predict(X))}, features=["庚", "甲"], n_jobs=1)
    calls = []
    explain = ModelExplainer.explain

    def count(explainer, data, **kwargs):
        calls.append(list(data.columns))
        return explain(explainer, data, **kwargs)

    monkeypatch.setattr(ModelExplainer, "explain", count)
    report.get_features_corr()
    report.to_excel(tmp_path / "隐藏重要性.xlsx", show_importance=False, with_plots=False, mode="strict")
    assert not calls
    importance = report.get_feature_importance()
    assert importance.attrs["重要性来源"] == "平均绝对SHAP值"
    result = report.get_model_explanation()["解释结果"]
    assert result.model_output == "prediction" and result.metadata["模型类型"] == type(model).__name__
    assert (len(result.data), result.background_summary["样本数"], result.metadata["最大解释次数"]) == (32, 16, 15)
    np.testing.assert_allclose(result.base_values + result.values.sum(axis=1), model.predict(result.data), atol=1e-10)
    means = pd.Series(np.abs(result.values).mean(axis=0), index=X.columns).loc[["庚", "甲"]]
    np.testing.assert_allclose(importance.loc[means.index, "特征重要性"], means / means.sum())
    shap_table = report.get_shap_importance().set_index("特征")
    assert set(shap_table.index) == set(means.index)
    np.testing.assert_allclose(shap_table.loc[means.index, "SHAP重要性占比"], means / means.sum())
    assert report.to_dict()["特征重要性来源"] == "平均绝对SHAP值"
    assert calls == [X.columns.tolist()]


def test_auto_shap_honors_report_prediction_parameters_and_class_order():
    class ProbabilityModel:
        classes_ = np.array([1, 0])

        def predict_proba(self, X, *, scale):
            p = np.asarray(X["信号"]) * scale
            return np.column_stack([p, 1 - p])

    X = pd.DataFrame({"信号": np.linspace(0, 1, 16), "无关": np.arange(16) % 2})
    report = ModelReport(ProbabilityModel(), X_train=X, y_train=X["信号"] > 0.5, prediction_kwargs={"scale": 0.7}, n_jobs=1)
    result = report.get_model_explanation()["解释结果"]
    assert result.model_output == "probability" and result.target_class == 1
    np.testing.assert_allclose(result.base_values + result.values.sum(axis=1), 0.7 * result.data["信号"], atol=1e-12)
    np.testing.assert_allclose(report.get_feature_importance().loc[["信号", "无关"], "特征重要性"], [1, 0], atol=1e-12)


def test_native_and_explicit_opt_out_skip_shap(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("已有原生重要性或显式关闭时不应运行 SHAP")

    monkeypatch.setattr("hscredit.report.model_report.build_model_explanation", unexpected)
    X = pd.DataFrame({"甲": [0, 1, 0, 1], "乙": [1, 0, 0, 1]})
    y = X["甲"] * 3 + X["乙"]
    native = ModelReport(LinearRegression().fit(X, y), X_train=X, y_train=y, features=["乙", "甲"])
    assert native.explain_config["enabled"] is False
    np.testing.assert_allclose(native.get_feature_importance().loc[["甲", "乙"], "特征重要性"], [0.75, 0.25])
    disabled = ModelReport(NoNativeRegressor().fit(X, y), X_train=X, y_train=y, explain_config={"enabled": False})
    assert not disabled.explain_config["enabled"] and disabled.get_feature_importance().empty
    assert "模型解释" not in disabled.to_dict()


def test_native_importance_must_apply_to_the_original_fields():
    from sklearn.decomposition import PCA
    from sklearn.pipeline import make_pipeline

    X = pd.DataFrame({"甲": [0, 0, 1, 1], "乙": [0, 1, 0, 1]})
    y = 3 * X["甲"] + X["乙"]
    model = make_pipeline(PCA(n_components=2), LinearRegression()).fit(X, y)
    report = ModelReport(model, X_train=X, y_train=y, n_jobs=1)
    assert report._get_raw_feature_importance().isna().all()
    np.testing.assert_allclose(report.get_feature_importance().loc[X.columns, "特征重要性"], [0.75, 0.25])

    class MissingGains(LinearRegression):
        def get_feature_importances(self):
            return [np.nan, np.inf]

    report = ModelReport(MissingGains().fit(X, y), X_train=X, y_train=y, n_jobs=1)
    assert not report.explain_config["enabled"]
    np.testing.assert_allclose(report._get_raw_feature_importance().loc[X.columns], [3, 1])


def test_auto_shap_failure_is_reported_without_assigning_weights(monkeypatch):
    X = pd.DataFrame({"甲": np.arange(8), "乙": np.arange(8) % 2})
    y = X.sum(axis=1)
    report = ModelReport(NoNativeRegressor().fit(X, y), X_train=X, y_train=y, explain_config={"on_explain_error": "ignore"})

    def fail(*args, **kwargs):
        raise ValueError("解释输出不可用")

    monkeypatch.setattr("hscredit.report.model_explanation.ModelExplainer.explain", fail)
    result = report.to_dict()
    assert result["metrics"] and not result["feature_importance"]
    failures = {row["章节"]: row["说明"] for row in result["报告状态"]["章节"] if row["状态"] == "失败"}
    assert failures["特征重要性"] == failures["模型解释"] == "解释输出不可用"


@pytest.mark.parametrize("native", [False, True])
def test_report_integrates_top32_without_reexplaining_or_truncating_table(tmp_path, monkeypatch, native):
    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.normal(size=(45, 40)), columns=[f"变量{i}" for i in range(40)])
    X.index = np.repeat(np.arange(15), 3)  # 标签不能简单按重复索引 reindex。
    y = np.arange(45, dtype=float) + 0.25
    model = (LinearRegression() if native else NoNativeRegressor()).fit(X, y)
    report = ModelReport(
        model,
        datasets={"验证": (X, y)},
        n_jobs=1,
        explain_config={
            "enabled": True,
            "scope": "importance",
            "dataset": "验证",
            "max_samples": 5,
            "max_background": 4,
            "max_evals": 81,
        },
    )
    explanation = report.get_model_explanation()
    expected = explanation["解释结果"]
    import shap

    def fail(*args, **kwargs):
        raise AssertionError("不得重复计算 SHAP")

    monkeypatch.setattr(shap, "Explainer", fail)
    original = viz.plot_model_feature_importance
    seen = []

    def capture(model, data, labels, **kwargs):
        pd.testing.assert_frame_equal(data, expected.data)
        np.testing.assert_allclose(kwargs["shap_values"], expected.values)
        selected = pd.DataFrame({"y": y}, index=X.index).sample(n=5, random_state=42).sort_index()
        np.testing.assert_array_equal(labels, selected.y)
        assert kwargs["importance_source"] == ("raw" if native else "shap")
        assert kwargs["shap_by_label"] is False
        fig = original(model, data, labels, **kwargs)
        axes = {ax.get_label(): ax for ax in fig.axes}
        assert len(axes["SHAP分布"].get_yticklabels()) == 32
        assert len(axes["特征重要性"].patches) == 32
        assert sum(ax.get_label() == "SHAP依赖" for ax in fig.axes) == 10
        means = np.abs(expected.values).mean(axis=0)
        values = report._get_raw_feature_importance().to_numpy() if native else means
        top = np.argsort(-values, kind="stable")[:32][::-1]
        assert [label.get_text() for label in axes["SHAP分布"].get_yticklabels()] == X.columns[top].tolist()
        np.testing.assert_allclose([p.get_width() for p in axes["特征重要性"].patches], values[top])
        seen.append(fig)
        return fig

    monkeypatch.setattr(viz, "plot_model_feature_importance", capture)
    writer = ExcelWriter()
    sheet = writer.get_sheet_by_name("变量分析")
    write_importance(report, writer, sheet, 2, tmp_path / "整合图.xlsx", True)
    assert len(seen) == 1 and len(sheet._images) == 1
    assert len(report.get_shap_importance()) == 40
    writer.workbook.close()


def test_cached_plot_supports_unlabelled_categorical_data_and_rejects_bad_shapes(monkeypatch):
    X = pd.DataFrame({"金额": [1.0, 2.0, np.nan], "类别": pd.Categorical(["甲", "乙", None])})
    values = np.array([[0.2, 0.4], [0.1, -0.2], [0.0, 0.1]])
    fig = viz.plot_model_feature_importance(object(), X, shap_values=values, importance_source="shap", show=False)
    # 旧版 Matplotlib 在首次绘制时才填充分类刻度文本，检查实际渲染结果。
    fig.canvas.draw()
    numeric_axis = next(ax for ax in fig.axes if ax.get_xlabel() == "金额")
    offsets = numeric_axis.collections[0].get_offsets()
    np.testing.assert_allclose(offsets[:2, 0], [1.0, 2.0])
    assert np.ma.getmaskarray(offsets)[2, 0]
    category_axis = next(ax for ax in fig.axes if ax.get_xlabel() == "类别")
    assert "缺失值" in {tick.get_text() for tick in category_axis.get_xticklabels()}
    assert len(next(a for a in fig.axes if a.get_label() == "SHAP分布").get_yticklabels()) == 2
    assert sum(a.get_label() == "SHAP依赖" for a in fig.axes) == 2
    assert not any(a.get_ylabel() == "真实标签" for a in fig.axes)
    plt.close(fig)
    with pytest.raises(ValueError, match="形状"):
        viz.plot_model_feature_importance(object(), X, shap_values=values[:, :1], show=False)
    with pytest.raises(ValueError, match="全部字段"):
        viz.plot_model_feature_importance(object(), X, feature_importance=pd.Series({"金额": 1}), show=False)


def test_native_contribution_uses_all_features_and_thread_local_figure(tmp_path, monkeypatch):
    from hscredit.core.viz.utils import _threaded_agg_rendering

    rng = np.random.default_rng(11)
    X = pd.DataFrame(rng.normal(size=(60, 40)), columns=[f"变量{i}" for i in range(40)])
    y = X.sum(axis=1)
    report = ModelReport(LinearRegression().fit(X, y), datasets={"训练": (X, y)}, n_jobs=1)

    def reject_global_pyplot(*args, **kwargs):
        raise AssertionError("并行报告不能使用全局 pyplot 画布")

    monkeypatch.setattr(plt, "subplots", reject_global_pyplot)
    captured = []

    def verify_curve(figure, path):
        expected = report._get_model_input_table()["特征重要性%"].to_numpy()
        line_axis, bar_axis = figure.axes
        np.testing.assert_allclose(line_axis.lines[0].get_ydata(), expected.cumsum())
        np.testing.assert_allclose([p.get_height() for p in bar_axis.patches], expected)
        assert len(expected) == 40 and expected.sum() == pytest.approx(1)
        assert not bar_axis.texts and not line_axis.texts
        captured.append(path)

    monkeypatch.setattr("hscredit.core.viz.utils.save_figure", verify_curve)
    path = tmp_path / "feature_contribution.png"
    with _threaded_agg_rendering():
        report._save_feature_contribution(report._get_model_input_table(), path, label_max_features=0)
    assert captured == [path]
    assert report._model_explanation_cache is None


@pytest.mark.parametrize("failed_shap", [False, True])
def test_regression_workbook_contains_cumulative_contribution_without_shap(tmp_path, monkeypatch, failed_shap):
    from openpyxl import load_workbook

    rng = np.random.default_rng(22)
    X = pd.DataFrame(rng.normal(size=(35, 2)), columns=["金额", "期限"])
    y = 3 * X["金额"] - X["期限"]
    report = ModelReport(LinearRegression().fit(X, y), datasets={"训练": (X, y)}, n_jobs=1, explain_config={"enabled": failed_shap, "scope": "importance", "on_explain_error": "warn"})
    if failed_shap:
        monkeypatch.setattr(report, "get_model_explanation", lambda: {"失败原因": "解释计算不可用"})
    path = tmp_path / "回归.xlsx"
    result = report.to_excel(path, with_plots=True, mode="best_effort", return_result=True)
    assert result.complete == (not failed_shap)
    book = load_workbook(path)
    sheet = book["3-入模变量分析"]
    image = (tmp_path / "回归_assets/feature_contribution.png").read_bytes()
    assert sum(pic._data() == image for pic in sheet._images) == 1
    header = next(cell for row in sheet for cell in row if cell.value == "累积特征重要性%")
    np.testing.assert_allclose([sheet.cell(header.row + i, header.column).value for i in (1, 2)], [0.75, 1.0])
    book.close()


def test_full_explanation_report_does_not_repeat_global_importance_graph(tmp_path, monkeypatch):
    from sklearn.ensemble import RandomForestClassifier
    from openpyxl import load_workbook

    X = pd.DataFrame({"金额": np.arange(30), "期限": np.arange(30) % 3})
    y = (X["金额"] > 12).astype(int)
    report = ModelReport(
        RandomForestClassifier(n_estimators=3, random_state=7).fit(X, y),
        datasets={"训练": (X, y)},
        n_jobs=1,
        explain_config={
            "enabled": True,
            "max_samples": 6,
            "max_background": 6,
            "n_bootstrap": 2,
            "representative_count": 1,
        },
    )
    path = tmp_path / "完整解释.xlsx"
    result = report.to_excel(path, with_plots=True, mode="strict", return_result=True)
    assert result.complete
    book = load_workbook(path)
    chart = (tmp_path / "完整解释_assets/shap_importance.png").read_bytes()
    assert sum(image._data() == chart for image in book["3-入模变量分析"]._images) == 1
    assert not (tmp_path / "完整解释_assets/feature_contribution.png").exists()
    assert not book["7-模型解释"]._images
    assert not book["5-模型参数"]._images
    link = next(cell for row in book["5-模型参数"] for cell in row if cell.value == "查看特征重要性与 SHAP 图")
    assert link.hyperlink.location == "#'3-入模变量分析'!B5"
    book.close()


@pytest.mark.parametrize("count", [20, 21, 90])
def test_many_features_show_individual_shares_on_separate_scale(count):
    ratios = np.linspace(2, 1, count)
    ratios /= ratios.sum()
    table = pd.DataFrame({"序号": np.arange(1, count + 1), "特征重要性%": ratios, "累积特征重要性%": ratios.cumsum()})
    X = pd.DataFrame({"分数": [1.0, 2.0, 3.0]})
    y = X["分数"] * 2
    report = ModelReport(LinearRegression().fit(X, y), X_train=X, y_train=y)
    figure = report._create_feature_contribution_figure(table)
    try:
        cumulative, bars = figure.axes
        assert cumulative.get_ylim() == pytest.approx((0, 1))
        assert ratios.max() < bars.get_ylim()[1] <= 0.1
        if count == 90:
            assert bars.get_ylim()[1] == pytest.approx(0.05)
        line = cumulative.lines[0]
        legend_line = figure.legends[0].get_lines()[0]
        for artist in (line, legend_line):
            if count <= 20:
                assert artist.get_marker() == "o" and artist.get_markersize() < 4
            else:
                assert artist.get_marker() == "None" and artist.get_linestyle() == "-"
        np.testing.assert_allclose([bar.get_height() for bar in bars.patches], ratios)
        np.testing.assert_allclose(cumulative.lines[0].get_ydata(), ratios.cumsum())
    finally:
        plt.close(figure)


def test_psi_chart_keeps_empty_field_population_and_aligned_targets():
    from types import SimpleNamespace

    from hscredit.report.model_report import _feature_psi_inputs

    train = SimpleNamespace(X=pd.DataFrame({"空字段": [np.nan] * 40}), y=pd.Series([0, 1] * 20))
    test = SimpleNamespace(X=pd.DataFrame({"空字段": [np.nan] * 60}), y=pd.Series([0, 0, 1] * 20))
    expected, actual, labels = _feature_psi_inputs(train, test, "空字段")
    rows = viz.psi_plot(expected, actual, y=labels, plot=False, result=True)
    assert rows["预期样本数"].tolist() == [40] and rows["实际样本数"].tolist() == [60]
    assert rows["预期坏样本率"].iloc[0] == pytest.approx(0.5)
    assert rows["实际坏样本率"].iloc[0] == pytest.approx(1 / 3, abs=0.0001)
    assert rows["总体PSI值"].iloc[0] == 0
