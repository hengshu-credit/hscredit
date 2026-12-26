"""参数目录、手输扩展和最终消费端的契约。"""

import json

import pandas as pd
import pytest

from hscredit.web.parameters import library_options, model_excel_options, parameter_catalog, validate_library_params


def test_custom_parameters_follow_the_installed_signatures(monkeypatch):
    import hscredit.report as report

    def installed(data, *, future_style="简洁", progress_callback=None, save=None, export_path=None, result_callback=None, **kwargs):
        return future_style

    parameter_catalog.cache_clear()
    try:
        monkeypatch.setattr(report, "auto_feature_analysis", installed)
        groups = parameter_catalog()["groups"]
        assert all(group["custom"] for group in groups.values())
        assert groups["feature_report"]["params"]["future_style"]["default"] == "简洁"
        assert not {"save", "progress_callback", "kwargs", "export_path", "result_callback"}.intersection(groups["feature_report"]["params"])
        config = {"kind": "third_party", "library_params": {"feature_report": {"future_style": "详细"}}}
        validate_library_params(config)
        assert installed(None, **library_options(config, "feature_report")) == "详细"
    finally:
        parameter_catalog.cache_clear()


@pytest.mark.parametrize(
    "kind,scope,key",
    [
        ("third_party", "feature_report", "long_format"),
        ("third_party", "feature_report", "output_dir"),
        ("third_party", "feature_report", "progress_callback"),
        ("third_party", "feature_bins", "target"),
        ("third_party", "binning", "max_depth"),
        ("third_party", "excel_writer", "style_excel"),
        ("explore", "summary", "batch_callback"),
        ("explore", "trend_plot", "title"),
        ("explore", "pair_binning", "n_jobs"),
        ("model", "model_report", "datasets"),
        ("model", "model_excel", "transactional"),
        ("model", "roc", "linewidth"),
        ("model", "lift", "marker"),
        ("model", "confusion", "annot"),
        ("model", "roc", "line_stlye"),
        ("model", "tuner", "storage"),
        ("model", "sampler", "seed"),
    ],
)
def test_unconsumed_or_managed_values_are_rejected(kind, scope, key):
    with pytest.raises(ValueError, match=key):
        validate_library_params({"kind": kind, "method": "quantile", "library_params": {scope: {key: 1}}})


def test_chart_style_kwargs_reach_the_actual_renderers():
    from matplotlib import pyplot as plt
    from hscredit.core.viz import confusion_matrix_plot, roc_plot

    config = {"kind": "model", "library_params": {"roc": {"alpha": 0.55, "linestyle": "--", "title": "风险表现"}, "confusion": {"cbar": False, "linewidths": 2}}}
    assert "alpha" not in parameter_catalog()["groups"]["roc"]["params"]
    validate_library_params(config)
    roc = roc_plot([0, 1, 1, 0], [0.1, 0.9, 0.5, 0.3], **library_options(config, "roc"))
    matrix = confusion_matrix_plot([0, 1, 1, 0], [0, 1, 0, 0], **library_options(config, "confusion"))
    try:
        assert roc.axes[0].get_title() == "风险表现"
        assert any(line.get_alpha() == 0.55 and line.get_linestyle() == "--" for line in roc.axes[0].lines)
        assert len(matrix.axes) == 1
        assert matrix.axes[0].collections[0].get_linewidths()[0] == 2
    finally:
        plt.close(roc)
        plt.close(matrix)


def test_model_excel_json_is_converted_without_mutating_request():
    from hscredit.web.execution import selected_columns

    values = {"feature_info": [{"特征名称": "评分", "说明": "基础特征"}], "include_sample_records": True, "loc_cols": ["订单号"]}
    config = {"kind": "model", "features": ["评分"], "max_n_bins": 5, "library_params": {"model_excel": values}}
    before = json.dumps(config)
    validate_library_params(config, columns=["订单号", "评分"])
    assert selected_columns(config) == ["评分", "订单号"]
    assert selected_columns(config, training=False) == ["评分"]
    assert model_excel_options(config)["feature_info"].equals(pd.DataFrame(values["feature_info"]))
    assert json.dumps(config) == before
    with pytest.raises(ValueError, match="订单号"):
        validate_library_params(config, columns=["评分"])
    for value in ("评分", ["订单号", "订单号"]):
        with pytest.raises(ValueError, match="loc_cols"):
            validate_library_params({**config, "library_params": {"model_excel": {**values, "loc_cols": value}}})


def test_nested_and_method_specific_options_are_checked():
    for group, values, key in [
        ("summary", {"bin_params": {"save": "文件"}}, "save"),
        ("summary", {"method": "quantile", "bin_params": {"max_depth": 3}}, "max_depth"),
        ("summary", {"bin_params": {"max_n_bins": 5}, "max_n_bins": 6}, "max_n_bins"),
        ("model_report", {"explain_config": {"data": [1, 2]}}, "data"),
        ("model_excel", {"loc_cols": "订单"}, "include_sample_records"),
    ]:
        with pytest.raises(ValueError, match=key):
            validate_library_params({"kind": "explore" if group == "summary" else "model", "library_params": {group: values}})
    validate_library_params({"kind": "explore", "library_params": {"summary": {"method": "tree", "bin_params": {"max_depth": 3}}}})


def test_explore_summary_bins_and_order_are_used_for_live_and_cached_views(tmp_path):
    from hscredit.web.exploration import explore_dataset, preview_exploration
    from hscredit.web.storage import Workspace

    workspace = Workspace(tmp_path)
    data = pd.DataFrame({"评分": range(100), "排序": [1, 2] * 50, "渠道": ["甲", "乙"] * 50, "标签": [0, 0, 1, 1] * 25, "标签二": [1, 1, 0, 0] * 25})
    dataset = workspace.add_dataset(data, "探索")
    options = {"summary": {"group": "渠道", "bin_params": {"user_splits": {"评分": [25, 75]}, "min_bin_size": 1}}, "trend_plot": {"sort_by": "排序", "show_overall": False}}
    labels = {"targets": ["标签", "标签二"]}
    saved = explore_dataset(workspace, dataset["id"], axes=["评分"], library_params=options, **labels)
    cached = explore_dataset(workspace, dataset["id"], axes=["评分"], library_params=options, **labels)
    preview = preview_exploration(workspace, dataset["id"], 1, ["评分"], None, 10, "M", dict(kind="explore", **labels), library_params=options)
    for view in (saved, cached, preview):
        result = view["binning"]
        panels = result["trend"]["items"][0]["labels"][0]["panels"]
        assert [panel["name"] for panel in panels] == ["甲", "乙"]
        for label in result["multi_label"]["items"][0]["labels"]:
            assert [row["样本总数"] for row in label["rows"] if row["样本总数"]] == [25, 50, 25]


def test_tuner_summary_uses_the_effective_validation_fraction():
    from hscredit.web.flow_training import train

    recipe = dict(model="logistic", settings={}, seed=12, regression=False, pending=(), fitted=(), unlabeled=None, pretraining={}, selector=None)
    tuning = dict(search_space={"C": [0.8]}, metric="auto", cv=None, n_trials=1, sampler="random", tuner_options={"validation_fraction": 0.35, "gc_after_trial": True})
    _, summary = train(pd.DataFrame({"评分": range(100)}), pd.Series([1, 0] * 50, name="标签"), recipe=recipe, fit_params={}, tuning=tuning)
    assert summary["验证集比例"] == 0.35


def test_axis_and_sampler_do_not_silently_ignore_owned_or_inactive_options():
    for values, name in [
        ({"x_params": {"max_depth": 2}, "method_x": "quantile"}, "max_depth"),
        ({"x_params": {"max_n_bins": 3}, "max_n_bins_x": 5}, "max_n_bins"),
        ({"y_params": {"target": "标签"}}, "target"),
    ]:
        with pytest.raises(ValueError, match=name):
            validate_library_params({"kind": "explore", "library_params": {"pair_binning": values}})
    validate_library_params({"kind": "explore", "library_params": {"pair_binning": {"x_params": {"max_depth": 2}, "method_x": "tree"}}})
    for options, name in [
        ({"tuner": {"sampler": "grid"}, "sampler": {"search_space": {"C": [1]}}}, "search_space"),
        ({"tuner": {"sampler": "tpe"}, "sampler": {"constraints_func": 1}}, "constraints_func"),
        ({"tuner": {"validation_fraction": 0.3}}, "validation_fraction"),
    ]:
        with pytest.raises(ValueError, match=name):
            validate_library_params({"kind": "model", "cv": 3, "library_params": options})


def test_workspace_defaults_and_chart_resolution(tmp_path):
    from matplotlib import pyplot as plt
    from PIL import Image

    from hscredit.web.workflows import ReportBundle

    groups = parameter_catalog()["groups"]
    fallback = groups["feature_report"]["params"]["binning_fallback"]
    assert fallback["default"] is True and "默认 False" not in fallback["description"]
    assert groups["ks"]["params"]["curve"]["default"] == "ks"
    assert "默认 'both'" not in groups["ks"]["params"]["curve"]["description"]
    for scope in ["bin_plot", "trend_plot", "pair_plot", "target_plot", "roc", "lift", "ks", "confusion"]:
        assert groups[scope]["params"]["dpi"]["default"] == 110
        assert "240" not in groups[scope]["params"]["dpi"]["description"]
    bundle = ReportBundle(tmp_path)
    bundle.configured_plot("分辨率", {"library_params": {"bin_plot": {"dpi": 130}}}, "bin_plot", plt.figure, figsize=(2, 2))
    with Image.open(tmp_path / bundle.images[0]["file"]) as image:
        assert image.info["dpi"][0] == pytest.approx(130, abs=0.1)


def test_ruleset_extra_features_are_projected_and_checked():
    from hscredit.web.execution import selected_columns

    config = {"kind": "ruleset", "selected_rules": [{"expression": "评分 > 10"}], "library_params": {"swap_report": {"features": ["渠道"]}}}
    assert selected_columns(config) == ["评分", "渠道"]
    with pytest.raises(ValueError, match="渠道"):
        validate_library_params(config, columns=["评分"])


def test_nested_prebinning_and_psi_preserve_declared_owners():
    from hscredit.web.parameters import model_report_options

    for values, name in [
        ({"prebinning_params": {"max_depth": 3}}, "prebinning"),
        ({"prebinning": "quantile", "prebinning_params": {"max_depth": 3}}, "max_depth"),
        ({"prebinning": {"method": "tree", "target": "标签"}}, "target"),
        ({"prebinning": {"method": "tree", "max_depth": 2}, "prebinning_params": {"max_depth": 3}}, "max_depth"),
    ]:
        with pytest.raises(ValueError, match=name):
            validate_library_params({"kind": "third_party", "library_params": {"binning": values}})
    validate_library_params({"kind": "third_party", "library_params": {"binning": {"prebinning": "tree", "prebinning_params": {"max_depth": 3}}}})
    config = {"kind": "model", "min_bin_size": 5, "library_params": {"model_report": {"feature_psi_params": {"include_missing": False}}}}
    validate_library_params(config)
    assert model_report_options(config)["feature_psi_params"] == {"min_bin_size": 5, "include_missing": False}
