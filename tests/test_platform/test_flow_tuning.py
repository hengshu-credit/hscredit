"""核对参数目录、可选搜索端口、逐折训练及最佳模型的重放结果。"""

import inspect
import json
import runpy

import joblib
import numpy as np
import pandas as pd
import pytest

from hscredit.web import flow_operators as ops, flow_selectors as selectors
from hscredit.web.flow import DATA_SOURCES, REPORTS, FlowGraph, custom, operator_catalog, operator_family, plan_graph, run_flow
from hscredit.web.storage import Workspace


def test_catalog_parameters_bind_to_python_calls():
    for key, entry in operator_catalog().items():
        args = {**entry["defaults"], **entry.get("fixed", {})}
        if key in DATA_SOURCES:
            assert set(args) == {"dataset_id", "revision", "acquisition"}
            continue
        if key in custom.CONTRACTS:
            assert entry["signature"] == custom.CONTRACTS[key].signature
            continue
        if key in selectors.SELECTORS:
            fn, args["method"] = selectors.fit_selector, key
        elif key == "apply_selection":
            fn = selectors.apply_selection
        else:
            fn = ops.select_fields if key == "read_source" else getattr(ops, operator_family(key))
        args.update({name: None for name in entry["input_parameters"].values() if not name.startswith("*")})
        if key in REPORTS:
            args.update(directory=None, name="n1")
        inspect.signature(fn).bind(**args)


def test_classifier_search_refits_selection_on_each_fold(monkeypatch):
    from hscredit.core.selectors import VarianceSelector

    rng = np.random.RandomState(23)
    df = pd.DataFrame(rng.randn(100, 2), columns=["甲", "乙"])
    df["标签"] = (df["甲"] + df["乙"] > 0).astype(int)
    df["权重"] = np.linspace(0.1, 2, len(df))
    s = ops.pair_samples(df.iloc[:80], df.iloc[80:], target="标签", features=["甲", "乙"])
    calls = []
    original = VarianceSelector.fit

    def observe(self, X, y=None, **kwargs):
        calls.append(tuple(X.index))
        return original(self, X, y, **kwargs)

    monkeypatch.setattr(VarianceSelector, "fit", observe)
    selected = selectors.fit_selector(s, method="VarianceSelector").out
    config = ops.configure_search(search_space={"C": [0.1, 1]}, sampler="grid", n_trials=2, cv=2)
    artifact = ops.train_model(selected, model="logistic", tuning=config, fit_params={"sample_weight": "权重"})
    assert [len(idx) for idx in calls].count(40) == 4
    assert all(set(idx) <= set(s.train.index) for idx in calls)
    assert calls[-1] == tuple(s.train.index)
    assert artifact.tuning["最佳参数"] == {"C": artifact.model.named_steps["model"].C}
    direct = ops.train_model(selected, model="logistic", params=artifact.tuning["最佳参数"], fit_params={"sample_weight": "权重"})
    np.testing.assert_allclose(artifact.model.predict_proba(s.test[s.features]), direct.model.predict_proba(s.test[s.features]))


@pytest.mark.parametrize("holdout", [False, True])
def test_regression_search_graph_validation_execution_and_replay(tmp_path, monkeypatch, holdout):
    rng = np.random.RandomState(42)
    df = pd.DataFrame(rng.randn(120, 2), columns=["甲", "乙"])
    df["金额"] = 3 * df["甲"] - 2 * df["乙"]
    ws = Workspace(tmp_path / "ws")
    asset = ws.add_dataset(df, "回归样本")

    def node(id, op, **params):
        return dict(id=id, op=op, params=params, x=0, y=0)

    def wire(source, target, slot="in", port="out"):
        return dict(source=source, target=target, source_port=port, target_port=slot)

    nodes = [node("s", "pandas_frame", dataset_id=asset["id"]), node("p", "split_random"), node("t", "configure_search", search_space={"alpha": [0.05, 8.0]}, sampler="grid", cv=3, n_trials=2), node("m", "Ridge", target="金额", features=["甲", "乙"], params={"fit_intercept": False}), node("r", "regression_report", metrics=["RMSE", "R²"])]
    edges = [wire("t", "m", "tuning"), wire("s", "p"), wire("p", "m", "test", "test"), wire("p", "m", "train", "train"), wire("m", "r")]
    if holdout:
        nodes[2]["params"].update(cv=None, validation_fraction=0.25, metric="custom", metric_direction="minimize", metric_code="def metric(y_true, y_pred):\n    return abs(y_true-y_pred).mean()")
    graph = FlowGraph(nodes=nodes, edges=edges)
    binding = (asset["id"], 1)
    for invalid, match in [({"search_space": {"C": [1]}}, "搜索参数 C"), ({"metric": "auc"}, "指标"), ({"search_space": {}}, "非空")]:
        bad = graph.copy(deep=True)
        bad.nodes[2].params.update(invalid)
        with pytest.raises(ValueError, match=match):
            plan_graph(bad, set(df), binding, ws)
    out = tmp_path / "run"
    out.mkdir()
    result = run_flow(ws, dict(dataset_id=asset["id"], dataset_revision=1, flow_graph=graph.dict()), out, lambda *_: None)
    record = json.loads(next(out.glob("tuning_*.json")).read_text(encoding="utf-8"))
    assert record["最佳参数"] == {"alpha": 0.05}
    assert record["验证方式"] == ("单次留出" if holdout else "交叉验证")
    assert record["最佳得分"] == min(item["得分"] for item in record["试验"])
    assert {item["参数"]["alpha"] for item in record["试验"]} == {0.05, 8}
    model = joblib.load(next(out.glob("model_*.joblib")))
    prediction = next(out.glob("predictions_*.csv"))
    holdout = pd.read_csv(prediction)
    np.testing.assert_allclose(model.predict(df.loc[holdout["原始行号"], ["甲", "乙"]]), holdout["预测值"])
    assert record["最佳参数"]["alpha"] == model.named_steps["model"].alpha
    assert any("最佳参数" in title for title in result["tables"])
    assert not any("MAE" in row for title, rows in result["tables"].items() if "回归评估指标" in title for row in rows)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    replay = runpy.run_path(str(out / "flow.py"))["output"]
    pd.testing.assert_frame_equal(pd.read_csv(replay / prediction.name), holdout)
    assert json.loads(next(replay.glob("tuning_*.json")).read_text(encoding="utf-8")) == record


def test_hub_sampler_and_custom_metric_holdout(monkeypatch):
    from types import SimpleNamespace
    import optuna

    hub = pytest.importorskip("optunahub")
    calls = []

    def load(package):
        calls.append(package)
        return SimpleNamespace(TestSampler=optuna.samplers.RandomSampler)

    monkeypatch.setattr(hub, "load_module", load)
    config = ops.configure_search(search_space={"alpha": {"type": "lognormal", "mu": 0, "sigma": 0.2}}, cv=None, validation_fraction=0.25, n_trials=2, sampler="hub", hub_package="samplers/test", hub_class="TestSampler", sampler_kwargs={"seed": 14}, metric="custom", metric_direction="minimize", metric_code="def metric(y_true, y_pred):\n    return abs(y_true-y_pred).mean()")
    assert not calls
    frame = pd.DataFrame({"x": np.arange(80.0), "y": np.arange(80.0) * 3})
    out = ops.train_regression(frame.iloc[:60], frame.iloc[60:], target="y", features=["x"], model="Ridge", tuning=config)
    assert calls == ["samplers/test"]
    assert out.tuning["验证集比例"] == 0.25 and "折数" not in out.tuning
    assert out.tuning["优化方向"] == "minimize"
    assert out.tuning["最佳得分"] == min(row["得分"] for row in out.tuning["试验"])


def test_metric_registry_and_custom_validation():
    from hscredit.web.flow_search import resolve_metric
    from hscredit.core.models.losses import get_metric

    params = {"fn_cost": 5, "fp_cost": 1}
    config = ops.configure_search(search_space={"C": [1]}, metric="hscredit:classification_cost", metric_params=params)
    metric = resolve_metric(config, False)
    y = np.array([0, 1, 1])
    p = np.array([0.6, 0.1, 0.8])
    assert metric(y, p) == get_metric("classification_cost", **params)(y, p)
    with pytest.raises(ValueError, match="模型任务"):
        resolve_metric(config, True)
    with pytest.raises(ValueError, match="自定义指标"):
        ops.configure_search(search_space={"C": [1]}, metric="custom", metric_code="raise RuntimeError()")
    with pytest.raises(ValueError, match="包路径"):
        ops.configure_search(search_space={"C": [1]}, sampler="hub", hub_package="../test")
