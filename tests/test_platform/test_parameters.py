"""验证参数目录、页面任务绑定和底层估计器实际使用的配置。"""

import inspect

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from hscredit.core.binning import OptimalBinning
from hscredit.web.analysis import model_fit_options, model_pipeline
from hscredit.web.models import model_catalog
from hscredit.web.parameters import binning_params, parameter_catalog, validate_library_params
from hscredit.web.server import JobRequest, validate_job


def test_third_party_report_signature_and_job_fields_have_one_owner():
    from hscredit.report import auto_feature_analysis
    from hscredit.web.form_catalog import form_catalog

    catalog = form_catalog(JobRequest)
    fields = set(catalog["forms"]["third_party"]) - set(catalog["forms"]["binning"])
    report = set(parameter_catalog()["groups"]["feature_report"]["params"])
    inputs = {"data", "features", "target", "overdue", "dpds", "overdue_operator", "del_grey", "handle_missing_target"}
    managed = {"save", "output_dir", "progress_callback", "mode", "return_result", "show_progress", "parallel_config", "parallel_backend", "n_jobs"}
    assert fields.isdisjoint(report)
    assert set(inspect.signature(auto_feature_analysis).parameters) == fields | report | inputs | managed | {"writer_params", "bin_params"}
    for keys in catalog["forms"].values():
        assert len(keys) == len(set(keys))
        assert set(keys) <= catalog["fields"].keys()
    assert catalog["fields"]["min_n_bins"]["integer"]
    assert not catalog["fields"]["min_bin_size"].get("integer")


@pytest.mark.parametrize("reference", ["train", "independent"])
def test_model_report_uses_job_bin_size_for_sparse_categories(reference):
    from sklearn.dummy import DummyClassifier

    from hscredit.core.binning._contracts import BinningConstraintViolation
    from hscredit.report import auto_model_report
    from hscredit.web.parameters import model_report_options

    data = pd.DataFrame({"稀疏渠道": ["甲", "乙", "丙"] + [None] * 997})
    labels = np.arange(len(data)) % 2
    model = DummyClassifier(strategy="prior").fit(data, labels)
    inputs = dict(X_train=data, y_train=labels, features=["稀疏渠道"], binning_reference=reference, verbose=False)
    config = JobRequest(kind="model", dataset_id="sample", min_bin_size=1, min_n_bins=1).dict()
    report = auto_model_report(model, **inputs, **model_report_options(config))
    table = report.get_feature_bin_table("稀疏渠道", max_n_bins=5)
    assert table.loc[table["分箱标签"] == "missing", "样本总数"].item() == 997
    assert table.loc[table["分箱标签"] == "合计", "样本总数"].item() == 1000
    assert table.loc[table["分箱标签"] == "合计", "坏样本数"].item() == 500
    # 显式比例与库的既有默认值都应保留原约束，不能静默放宽。
    for options in [model_report_options({**config, "min_bin_size": 0.02}), {"n_jobs": 1}]:
        strict = auto_model_report(model, **inputs, **options)
        with pytest.raises(BinningConstraintViolation, match="min_bin_size"):
            strict.get_feature_bin_table("稀疏渠道", max_n_bins=5)


@pytest.mark.parametrize("reference", ["train", "independent"])
def test_model_score_table_uses_the_same_configured_constraints(reference):
    from sklearn.linear_model import LogisticRegression

    from hscredit.report import auto_model_report
    from hscredit.web.parameters import model_report_options

    data = pd.DataFrame({"稀疏值": [1, 2, 3] + [0] * 997})
    labels = np.arange(len(data)) % 2
    model = LogisticRegression().fit(data, labels)
    options = model_report_options({"min_bin_size": 1, "min_n_bins": 1})
    report = auto_model_report(model, X_train=data, y_train=labels, binning_reference=reference, verbose=False, **options)
    table = report.get_bin_table("train", max_n_bins=5)
    assert sorted(table["样本总数"].iloc[:-1]) == [1, 1, 1, 997]
    assert table["样本总数"].iloc[-1] == 1000
    assert table["坏样本数"].iloc[-1] == 500


def test_sparse_lift_plot_uses_job_constraints_and_raw_group_totals():
    import matplotlib.pyplot as plt

    from hscredit.core.viz import lift_plot
    from hscredit.web.parameters import model_report_options

    scores = np.array([0.1, 0.2, 0.3] + [0.8] * 997)
    labels = np.arange(len(scores)) % 2
    options = model_report_options({"min_bin_size": 1, "min_n_bins": 1})
    fig = lift_plot(labels, scores, n_bins=10, **options["binning_constraints"])
    try:
        line = fig.axes[0].lines[-1]
        np.testing.assert_allclose(line.get_xdata(), [99.7, 99.8, 99.9, 100])
        np.testing.assert_allclose(line.get_ydata(), [499 / 997 / 0.5, 0, 2, 0])
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "scope,name,value",
    [
        ("feature_report", "score_direction", {"评分": "wrong"}),
        ("feature_report", "binning_fallback", "false"),
        ("feature_report", "suffix", 123),
        ("feature_bins", "round_digits", 1),
        ("feature_bins", "return_cols", "坏样本率"),
    ],
)
def test_reject_invalid_third_party_settings(scope, name, value):
    with pytest.raises(ValueError, match=name):
        validate_library_params({"kind": "third_party", "library_params": {scope: {name: value}}})


def test_method_specific_kwargs_and_2d_options():
    catalog = parameter_catalog()
    assert catalog["methods"] == OptimalBinning.VALID_METHODS
    help_text = catalog["groups"]["binning"]["params"]["min_bad_rate"]["description"]
    assert "不参与该约束" in help_text
    assert ":type" not in help_text
    cfg = JobRequest(kind="strategy", dataset_id="demo", workflow=True, strategy_mode="pair", min_n_bins=2, method="tree", library_params={"binning": {"max_depth": 1}, "pair_binning": {"max_n_bins_y": 3}}).dict()
    validate_library_params(cfg)
    binner = OptimalBinning(**binning_params(cfg), n_jobs=1)
    x = pd.DataFrame({"字段": np.arange(120)})
    binner.fit(x, (x["字段"] >= 60).astype(int))
    assert len(binner.splits_["字段"]) == 1
    cfg["method"] = "quantile"
    with pytest.raises(ValueError, match="max_depth"):
        validate_library_params(cfg)


def test_native_forest_settings_survive_clone_and_align_fit_weights():
    catalog = model_catalog()["random_forest"]
    assert {"max_leaf_nodes", "class_weight"} <= catalog["extra_params"].keys()
    assert "sample_weight" in catalog["fit_params"]
    data = pd.DataFrame({"x": np.arange(120), "标签": np.arange(120) % 2, "权重": np.linspace(1, 5, 120)})
    cfg = JobRequest(kind="model", dataset_id="demo", target="标签", features=["x"], models=["random_forest"], model_params={"random_forest": {"n_estimators": 3, "max_leaf_nodes": 2, "bootstrap": False, "class_weight": {"0": 1, "1": 2}}}, model_fit_params={"random_forest": {"sample_weight": "权重"}}).dict()
    validate_job(data, cfg)
    rows = data.index[3::3]
    pipe = clone(model_pipeline("random_forest", cfg["model_params"]["random_forest"], ["x"], [], 42))
    pipe.fit(data.loc[rows, ["x"]], data.loc[rows, "标签"], **model_fit_options(cfg["model_fit_params"]["random_forest"], data, rows))
    trees = pipe.named_steps["model"]._model.estimators_
    assert all(tree.tree_.n_leaves == 2 for tree in trees)
    effective_weights = data.loc[rows, "权重"] * (1 + data.loc[rows, "标签"])
    assert trees[0].tree_.weighted_n_node_samples[0] == pytest.approx(effective_weights.sum())
    cfg["model_fit_params"]["random_forest"] = {"misspelled": 0}
    with pytest.raises(ValueError, match="misspelled"):
        validate_job(data, cfg)


@pytest.mark.parametrize("scope,key", [("feature_report", "save"), ("excel_writer", "style_excel"), ("other", "top_n")])
def test_report_rejects_unbound_parameters(scope, key):
    with pytest.raises(ValueError, match=key if scope != "other" else scope):
        validate_library_params({"kind": "third_party", "library_params": {scope: {key: "x"}}})


def test_summary_parameters_change_cache_and_exported_percentiles(tmp_path):
    from hscredit.web.storage import Workspace
    from hscredit.web.exploration import explore_dataset

    workspace = Workspace(tmp_path)
    data = pd.DataFrame({"分数": np.arange(100)})
    source = workspace.add_dataset(data, "样本")["id"]
    first = explore_dataset(workspace, source, library_params={"summary": {"percentiles": [0.37]}})
    second = explore_dataset(workspace, source, library_params={"summary": {"percentiles": [0.61]}})
    assert first["summary"][0]["Q37"] == pytest.approx(data["分数"].quantile(0.37))
    assert second["summary"][0]["Q61"] == pytest.approx(data["分数"].quantile(0.61))
    assert first["summary"][0]["37%"] == 0.37
    assert second["summary"][0]["61%"] == 0.61
    assert second["summary"][0]["100%"] == 0.39
    assert "Q37" not in second["summary"][0]
    assert "37%" not in second["summary"][0]


def test_sampler_custom_kwargs_use_selected_backend():
    cfg = {"kind": "model", "library_params": {"tuner": {"sampler": "tpe"}, "sampler": {"n_startup_trials": 5}}}
    validate_library_params(cfg)
    cfg["library_params"]["tuner"]["sampler"] = "random"
    with pytest.raises(ValueError, match="n_startup_trials"):
        validate_library_params(cfg)
