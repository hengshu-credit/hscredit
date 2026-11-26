"""验证筛选算子覆盖、训练与评估隔离、分区复用和导出代码重放。"""

import runpy

import numpy as np
import pandas as pd
import pytest

from hscredit.web import flow_selectors as selection
from hscredit.web.flow import FlowGraph, operator_catalog, plan_graph, run_flow
from hscredit.web.flow_operators import bin_features, pair_samples, train_model
from hscredit.web.storage import Workspace


@pytest.fixture(scope="module")
def frame():
    rng = np.random.RandomState(32)
    df = pd.DataFrame(rng.normal(size=(144, 4)), columns=list("abcd"))
    df["标签"] = (df.a + .4 * df.b + rng.normal(size=len(df)) * .5 > 0).astype(int)
    return df


@pytest.mark.parametrize("method", list(selection.SELECTORS))
def test_every_selector_fits_real_class_and_reports(method, frame, tmp_path):
    options = {
        "NullImportanceSelector": {"cv": 2, "n_runs": 1, "estimator_params": {"n_estimators": 8}},
        "BorutaSelector": {"max_iter": 3, "n_estimators": 8},
        "RFESelector": {"n_features_to_select": 2, "estimator": "logistic"},
        "SequentialFeatureSelector": {"n_features_to_select": 2, "cv": 2, "estimator": "logistic"},
        "RegexSelector": {"pattern": "^(a|c)$"},
        "CompositeFeatureSelector": {"strategy": "intersection", "selectors": [
            {"method": "RegexSelector", "options": {"pattern": "[ab]"}}, {"method": "RegexSelector", "options": {"pattern": "[bc]"}}]},
    }.get(method, {})
    result = selection.fit_selector(frame, method=method, target="标签", options=options)
    assert type(result.fitted).__name__ == method
    assert list(result.out) == [*result.fitted.selected_features_, "标签"]
    pd.testing.assert_frame_equal(result.out, frame[result.out.columns])
    summary, details, files = selection.save_selection(result, tmp_path, "n", terminal=True)
    assert not summary.empty and not details.empty and all((tmp_path / f).exists() for f in files)
    if method in {"RegexSelector", "CompositeFeatureSelector"}:
        assert list(result.out) == (["a", "c", "标签"] if method == "RegexSelector" else ["b", "标签"])


def test_paired_selector_never_learns_from_holdout(frame):
    train = frame.iloc[:96].assign(a=1.)
    test = frame.iloc[96:].assign(b=1.)
    samples = pair_samples(train, test, features=["a", "b", "c"], target="标签")
    first = selection.fit_selector(samples, method="VarianceSelector")
    second = selection.fit_selector(first.out, method="RegexSelector", options={"pattern": "^[ab]$"})
    assert second.out.features == ["b"]
    pd.testing.assert_series_equal(second.out.test.b, test.b)
    assert list(selection.apply_selection(second.fitted, test.drop(columns="标签"))) == ["b"]
    artifact = train_model(second.out)
    assert len(artifact.model.predict(test[["b"]])) == len(test)


def test_selector_catalog_and_replay_named_partitions(frame, tmp_path, monkeypatch):
    catalog = operator_catalog()
    assert {op for op, spec in catalog.items() if "selector_options" in spec} == selection.SELECTORS.keys()
    ws = Workspace(tmp_path / "ws")
    ds = ws.add_dataset(frame, "筛选样本")
    def node(key, op, **params):
        return dict(id=key, op=op, params=params, x=0, y=0)
    def edge(source, target, sp="out", tp="in"):
        return dict(source=source, target=target, source_port=sp, target_port=tp)
    graph = FlowGraph(nodes=[node("data", "pandas_frame", dataset_id=ds["id"]), node("split", "split_dataset"),
                             node("fit", "RegexSelector", target="标签", options={"pattern": "^b$"}), node("use", "apply_selection")],
                      edges=[edge("data", "split"), edge("split", "fit", "train"), edge("split", "use", "test", "data"),
                             edge("fit", "use", "fitted", "fitted")])
    output = tmp_path / "run"
    output.mkdir()
    result = run_flow(ws, {"dataset_id": ds["id"], "dataset_revision": 1, "flow_graph": graph.dict()}, output, lambda *_: None)
    assert any("筛选明细" in name for name in result["tables"])
    file = next(f for f in result["artifacts"] if f.startswith("dataset_n4_"))
    subset = pd.read_parquet(output / file)
    assert list(subset) == ["b", "标签"] and 0 < len(subset) < len(frame)
    assert set(subset.b) < set(frame.b)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    replay = runpy.run_path(str(output / "flow.py"))
    pd.testing.assert_frame_equal(subset, pd.read_parquet(replay["output"] / file))
    graph.edges[-1].source_port = "out"
    with pytest.raises(ValueError, match="类型"):
        plan_graph(graph, frame.columns)


def test_reference_and_parameter_validation(frame):
    ref = frame.iloc[80:].drop(columns="标签")
    result = selection.fit_selector(frame.iloc[:80], ref, method="PSISelector", target="标签")
    assert result.fitted.comparison_mode_ == "训练集与OOT"
    with pytest.raises(ValueError, match="目标"):
        selection.fit_selector(ref, method="IVSelector")
    with pytest.raises(ValueError, match="不支持的筛选参数"):
        selection.build_selector("NullSelector", {"unknown": 12})


def test_unsupervised_keeps_rows_with_missing_labels():
    data = pd.DataFrame({"字段": [1, 1, 9], "标签": [1., 0., np.nan]})
    result = selection.fit_selector(data, method="VarianceSelector", target="标签")
    pd.testing.assert_frame_equal(result.out, data)


def test_after_binning_reuses_fit_for_model_and_third_partition(frame, tmp_path):
    samples = pair_samples(frame.iloc[:80], frame.iloc[80:120], features=["a", "b"], target="标签")
    fitted = selection.fit_selector(bin_features(samples), method="RegexSelector", options={"pattern": "^b$"})
    result = selection.fit_selector(fitted.out, method="VarianceSelector")
    raw = frame.iloc[120:]
    third = selection.apply_selection(result.fitted, raw)
    assert list(third) == ["b", "标签"] and third.b.nunique() <= 5
    assert third.index.equals(raw.index)
    model = train_model(result.out).model
    np.testing.assert_allclose(model.predict_proba(raw[["a", "b"]]), model[len(result.out.fitted_steps):].predict_proba(third[["b"]]))
    _, _, files = selection.save_selection(result, tmp_path, "n", terminal=True)
    saved = pd.read_parquet(tmp_path / next(f for f in files if f.endswith("test.parquet")))
    expected = selection.apply_selection(result.fitted, samples.test)
    pd.testing.assert_frame_equal(saved, expected.reset_index(drop=True))
