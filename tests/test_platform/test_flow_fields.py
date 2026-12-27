"""验证标签口径、入模字段和报告专用维度的实际数据及回放。"""

import runpy

import joblib
import numpy as np
import pandas as pd
import pytest

from hscredit.web import flow_operators as ops
from hscredit.web.flow import FlowGraph, operator_catalog, run_flow
from hscredit.web.flow_fields import META
from hscredit.web.storage import Workspace


def test_label_dictionary_primary_missing_and_partition_binding():
    data = pd.DataFrame({"x": [1, 2, 3, 4], "天数": [0, 20, None, 45], "旧标": [1, 0, 1, 0]})
    config = dict(target={"原值": {"field": "旧标"}, "逾期": {"field": "天数", "operator": ">", "value": 30}}, target_order=["原值", "逾期"], primary_index=1)
    kept = ops.define_labels(data, drop_missing=False, **config)
    assert kept.attrs[META]["labels"] == ["逾期", "原值"]
    assert pd.isna(kept.loc[2, "逾期"])
    assert list(ops.define_labels(data, **config).index) == [0, 1, 3]
    assert ops.define_labels(data, handle_missing_target="positive", **config).loc[2, "逾期"] == 1
    samples = ops.define_labels(data, data.copy(), drop_missing=False, **config)
    assert samples.target == "逾期" and samples.features == ["x"]
    assert len(samples.train) == 3 and len(samples.report_train) == len(samples.test) == 4
    with pytest.raises(ValueError, match="缺失"):
        ops.define_labels(data, handle_missing_target="raise", **config)
    ordinary = ops.define_labels(data, target="旧标")
    assert list(ordinary["旧标"]) == [1, 0, 1, 0]
    assert list(data) == ["x", "天数", "旧标"]


def test_field_filter_context_and_regression_report(tmp_path):
    data = pd.DataFrame({"x": np.arange(40.0), "金额": np.arange(40.0) * 3, "日期": pd.date_range("2025-01-01", periods=40), "渠道": ["甲", "乙"] * 20, "授信": np.arange(40.0) * 2, "弃用": np.zeros(40)})
    filtered = ops.field_set(data, mode="exclude", fields=["弃用"], amount="金额", group="渠道", date="日期")
    assert "弃用" not in filtered and "渠道" in filtered
    art = ops.train_regression(filtered[:30], filtered[30:], target="授信", features=[], model="LinearRegression")
    assert art.samples.features == ["x"]
    tables = ops.regression_report(art, tmp_path, "r")
    test = [r for r in tables["回归评估 / 分组"] if r["分区"] == "评估集"]
    assert sum(r["金额合计"] for r in test) == data["金额"][30:].sum()
    assert all(r["MAE"] < 1e-8 for r in test)


def test_labeled_split_selection_model_report_and_replay(tmp_path, monkeypatch):
    rng = np.random.RandomState(23)
    data = pd.DataFrame({"分数": rng.normal(size=200), "弃用": rng.normal(size=200), "MOB6": rng.randint(0, 60, 200), "金额": rng.randint(1000, 10000, 200), "渠道": ["甲渠道", "乙渠道"] * 100, "日期": pd.date_range("2025-01-01", periods=200)})
    data["额度档"] = data["金额"].ge(5000).astype(int)
    ws = Workspace(tmp_path / "workspace")
    ds = ws.add_dataset(data, "验证")

    def node(id, op, **params):
        return dict(id=id, op=op, params=params, x=0, y=0)

    nodes = [node("s", "pandas_frame", dataset_id=ds["id"]), node("y", "define_labels", overdue="MOB6", dpds=[7, 30], overdue_operator=">=", primary_index=1), node("f", "field_set", mode="keep", fields=["分数"], amount="金额", group=["渠道", "额度档"], date="日期", train_roles=["额度档"]), node("p", "split_stratified", stratify="MOB6>=30"), node("v", "VarianceSelector"), node("m", "LogisticRegression"), node("r", "evaluate_report")]
    edges = [dict(source=n["id"], target=nodes[i + 1]["id"], source_port="@samples" if n["id"] == "p" else "out") for i, n in enumerate(nodes[:-1])]
    graph = FlowGraph(nodes=nodes, edges=edges)
    out = tmp_path / "run"
    out.mkdir()
    result = run_flow(ws, dict(dataset_id=ds["id"], dataset_revision=1, flow_graph=graph.dict()), out, lambda *_: None)
    assert list(result["model_features"].values()) == [["分数", "额度档"]]
    groups = pd.read_excel(next(out.glob("report_*.xlsx")), sheet_name="分组样本统计")
    for _, rows_by_group in groups.groupby(["分组字段", "标签"]):
        assert rows_by_group["样本数"].sum() == len(data)
    assert set(groups["分组字段"]) == {"渠道", "额度档"}
    model = joblib.load(next(out.glob("model_*.joblib")))
    path = next(out.glob("predictions_*.csv"))
    rows = pd.read_csv(path)
    original = data.loc[rows["原始行号"]]
    np.testing.assert_array_equal(rows["真实标签"], original.MOB6.ge(30).astype(int))
    np.testing.assert_allclose(rows["正类概率"], model.predict_proba(original[["分数", "额度档"]])[:, 1])
    assert all(any("标签评估 / MOB6>=" + n in k for k in result["tables"]) for n in ["7", "30"])
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    replay = runpy.run_path(str(out / "flow.py"))["output"]
    pd.testing.assert_frame_equal(rows, pd.read_csv(replay / path.name))
    catalog = operator_catalog()
    assert all(catalog[k]["legacy"] for k in ["read_source", "pair_samples"])


@pytest.mark.parametrize("attach", ["split", "model", "frames"])
def test_regression_definition_applies_only_at_connected_consumer(tmp_path, monkeypatch, attach):
    frame = pd.DataFrame({"x": np.arange(80.0), "金额": np.arange(80.0) * 0.75 - 8.125})
    frame.loc[::10, "金额"] = np.nan
    ws = Workspace(tmp_path / "workspace")
    ds = ws.add_dataset(frame, "回归")

    def n(id, op, **params):
        return dict(id=id, op=op, params=params, x=0, y=0)

    def edge(s, t, port="out", slot="in"):
        return dict(source=s, target=t, source_port=port, target_port=slot)

    nodes = [n("s", "pandas_frame", dataset_id=ds["id"]), n("cfg", "label_definition", task_type="regression", target="金额", drop_missing=False), n("p", "split_random"), n("m", "LinearRegression"), n("r", "regression_report"), n("unused", "label_definition")]
    edges = [edge("s", "p"), edge("cfg", "p" if attach == "split" else "m", slot="labels"), edge("m", "r")]
    if attach == "frames":
        edges.extend([edge("p", "m", "train", "train"), edge("p", "m", "test", "test")])
    else:
        edges.append(edge("p", "m", "@samples", "train"))
    out = tmp_path / "run"
    out.mkdir()
    result = run_flow(ws, dict(dataset_id=ds["id"], dataset_revision=1, flow_graph=dict(nodes=nodes, edges=edges)), out, lambda *_: None)
    assert list(result["model_features"].values()) == [["x"]]
    file = next(out.glob("predictions_*.csv"))
    holdout = pd.read_csv(file)
    rows = frame.loc[holdout["原始行号"]]
    assert len(rows) == 24
    np.testing.assert_allclose(holdout["真实值"], rows["金额"], equal_nan=True)
    np.testing.assert_allclose(holdout["预测值"], rows.x * 0.75 - 8.125)
    assert (out / "flow.py").read_text(encoding="utf-8").count("flow.label_definition(") == 1
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    replay = runpy.run_path(str(out / "flow.py"))["output"]
    pd.testing.assert_frame_equal(pd.read_csv(replay / file.name), holdout)


def test_declarative_label_catalog_and_conditional_classification():
    catalog = operator_catalog()
    spec = catalog["label_definition"]
    assert spec["inputs"] == ("frame",) and spec["input_parameters"] == {"in": "frame"} and spec["output"] == "label_config"
    assert catalog["define_labels"]["legacy"]
    rule = ops.label_definition(overdue=["MOB"], dpds=[0, 7], primary_index=1)
    assert not any(isinstance(value, pd.DataFrame) for value in rule.values())
    frame = pd.DataFrame({"x": np.arange(40), "MOB": [0, 3, 10, 15] * 10})
    samples = ops.train_model(frame.iloc[:30], frame.iloc[30:], labels=rule).samples
    assert samples.target == "MOB_7+" and samples.features == ["x"]
    np.testing.assert_array_equal(samples.train[samples.target], frame.MOB.iloc[:30] > 7)
    with pytest.raises(ValueError):
        ops.label_definition(target={"坏": [1, 0, 0]})
    with pytest.raises(ValueError, match="有限数值"):
        ops.train_regression(frame.assign(x="不是数值"), frame, labels=ops.label_definition(task_type="regression", target="x"))


def test_two_dataset_method_ports_and_independent_labels(tmp_path, monkeypatch):
    ws = Workspace(tmp_path / "ws")
    first = pd.DataFrame({"值": [1, 3], "原标": [0, 1], "渠道": [2, 3], "城市": [4, 5], "一方": [9, 9]})
    second = pd.DataFrame({"值": [6, 7, 8], "原标": [1, 0, 0], "渠道": [2, 2, 3], "城市": [5, 4, 5], "另一方": [9, 9, 9]})
    a, b = [ws.add_dataset(df, name)["id"] for df, name in [(first, "一"), (second, "二")]]

    def node(id, op, **params):
        return dict(id=id, op=op, x=0, y=0, params=params)

    def edge(source, target, port="out", slot="in"):
        return dict(source=source, target=target, source_port=port, target_port=slot)

    nodes = [node("a", "pandas_frame", dataset_id=a), node("b", "pandas_frame", dataset_id=b), node("labels", "label_definition", target="原标"), node("fields", "field_set", mode="keep", fields=["值"], group=["渠道", "城市"], train_roles=["城市"]), node("derive", "derive_feature", field_name="平方", expression="值 * 值"), node("reg", "label_definition", task_type="regression", target="平方")]
    edges = [edge("b", "labels", slot="in_2"), edge("a", "labels"), edge("labels", "fields", "data_2", "in_2"), edge("labels", "fields", "data"), edge("fields", "derive", "out_2", "in_2"), edge("fields", "derive"), edge("derive", "reg", "out_2")]
    dest = tmp_path / "run"
    dest.mkdir()
    execution, snapshots = {}, []

    def record_progress(percent, message):
        snapshots.append((execution["current"], set(execution["completed"])))

    result = run_flow(ws, dict(dataset_id=a, dataset_revision=1, flow_graph=dict(nodes=nodes, edges=edges)), dest, record_progress, execution=execution)
    outputs = result["node_outputs"]
    assert set(outputs) == {n["id"] for n in nodes}
    assert outputs["fields"]["files"] == []
    assert len(outputs["fields"]["tables"]) == 2
    for key, port, count in [("labels", "data", 2), ("labels", "data_2", 3), ("fields", "out_2", 3), ("derive", "out", 2)]:
        branch = outputs[key]["ports"][port]
        assert branch["summary"]["行数"] == count
        assert branch["tables"][0] in outputs[key]["tables"]
        assert result["tables"][branch["tables"][0]][0]["行数"] == count
        assert result["tables"][branch["tables"][0]][0]["端口"] == port
    assert outputs["derive"]["files"] == outputs["derive"]["ports"]["out"]["files"]
    assert outputs["derive"]["ports"]["out_2"]["files"] == []
    assert snapshots[-1] == (None, {n["id"] for n in nodes})
    assert sum(current == "fields" for current, _ in snapshots) == 2
    assert all(current not in done for current, done in snapshots)
    assert all(current in snapshots[-1][1] for current, _ in snapshots[:-1])
    files = [f for f in result["artifacts"] if f.endswith(".parquet")]
    assert len(files) == 2
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    replay = runpy.run_path(str(dest / "flow.py"))["output"]
    from hscredit.web.flow_fields import candidate_fields

    for name in files:
        out = pd.read_parquet(dest / name)
        pd.testing.assert_frame_equal(out, pd.read_parquet(replay / name))
        original = first if len(out) == 2 else second
        assert out["平方"].tolist() == (original["值"] ** 2).tolist()
        assert out["原标"].tolist() == original["原标"].tolist()
        assert set(out) == {"值", "原标", "渠道", "城市", "平方"}
        assert "城市" in candidate_fields(out) and "渠道" not in candidate_fields(out)
        assert out.attrs[META]["labels"] == (["原标"] if len(out) == 2 else ["平方"])


def test_processed_port_hints_use_partition_values_and_derived_type(tmp_path):
    from hscredit.web.flow_field_preview import FramePortRequest, port_columns

    ws = Workspace(tmp_path / "ws")
    ds = ws.add_dataset(pd.DataFrame({"金额": [2, 4, 6, 8], "渠道": ["甲", "乙", "甲", "乙"], "删除": [1] * 4}), "节点来源")

    def n(id, op, **params):
        return dict(id=id, op=op, x=0, y=0, params=params)

    nodes = [n("s", "pandas_frame", dataset_id=ds["id"]), n("f", "field_set", mode="keep", fields=["渠道", "金额"]), n("d", "derive_feature", field_name="翻倍", expression="金额 * 2"), n("p", "split_condition", parts=[dict(id="a", name="渠道甲", condition={"type": "group", "op": "AND", "children": [{"type": "leaf", "field": "渠道", "operator": "eq", "value": "甲"}]}), dict(id="b", name="其余")])]
    graph = dict(version=2, nodes=nodes, edges=[dict(source=a, target=b) for a, b in [("s", "f"), ("f", "d"), ("d", "p")]])
    for port, channel, values in [("a", "甲", [4, 12]), ("b", "乙", [8, 16])]:
        columns = port_columns(ws, FramePortRequest(flow_graph=graph, source="p", source_port=port))
        by_name = {c["name"]: c for c in columns}
        assert set(by_name) == {"渠道", "金额", "翻倍"}
        assert by_name["渠道"]["values"] == [{"value": channel}]
        assert by_name["翻倍"]["kind"] == "numeric"
        assert [row["value"] for row in by_name["翻倍"]["values"]] == values


def test_current_canvas_regression_inherits_rule_and_replays(tmp_path, monkeypatch):
    from hscredit.web.flow import plan_graph

    ws = Workspace(tmp_path / "ws")
    frame = pd.DataFrame({"值": np.arange(50, dtype=float), "连续值": np.arange(50, dtype=float) * 2.5})
    ds = ws.add_dataset(frame, "回归")

    def n(id, op, **params):
        return dict(id=id, op=op, x=0, y=0, params=params)

    nodes = [n("s", "pandas_frame", dataset_id=ds["id"]), n("y", "label_definition", target="连续值", task_type="regression"), n("p", "split_random"), n("m", "LinearRegression"), n("r", "regression_report")]
    edges = [dict(source="s", target="y"), dict(source="y", source_port="data", target="p"), dict(source="p", source_port="@samples", target="m", target_port="train"), dict(source="m", target="r")]
    for i in [1, 2]:
        data = pd.DataFrame({"值": np.arange(5.0) + i, "验证金额": (np.arange(5.0) + i) * 2.5 + i})
        source = ws.add_dataset(data, "额外评估" + str(i))
        nodes.extend([n("s" + str(i), "pandas_frame", dataset_id=source["id"]), n("y" + str(i), "label_definition", target="验证金额", task_type="regression")])
        edges.extend([dict(source="s" + str(i), target="y" + str(i)), dict(source="y" + str(i), source_port="data", target="r", target_port="sample")])
    graph = FlowGraph(version=2, nodes=nodes, edges=edges)
    output = tmp_path / "out"
    output.mkdir()
    result = run_flow(ws, dict(dataset_id=ds["id"], dataset_revision=1, flow_graph=graph.dict()), output, lambda *_: None)
    assert list(result["model_features"].values()) == [["值"]]
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    replay = runpy.run_path(str(output / "flow.py"))["output"]
    predictions = next(output.glob("predictions_*.csv"))
    actual = pd.read_csv(predictions)
    native = actual[actual["评估样本"] == "评估集"]
    np.testing.assert_allclose(native["预测值"], native["真实值"])
    for i in [1, 2]:
        part = actual[actual["评估样本"].str.startswith("追加评估样本 " + str(i))]
        assert len(part) == 5
        np.testing.assert_allclose(part["真实值"] - part["预测值"], i)
    pd.testing.assert_frame_equal(actual, pd.read_csv(replay / predictions.name))
    graph.nodes[3].params["target"] = "值"
    with pytest.raises(ValueError, match="标签定义"):
        plan_graph(graph, set(frame), workspace=ws)


@pytest.mark.parametrize(
    "config,target",
    [
        ({"target": "状态", "positive_label": "逾期"}, "状态"),
        ({"target": {"坏样本": {"field": "状态", "operator": "==", "value": "逾期"}}, "label_mode": "dict"}, "坏样本"),
    ],
)
def test_calibration_reuses_training_definition_for_raw_independent_frame(config, target):
    rng = np.random.RandomState(41)
    frame = pd.DataFrame({"值": rng.normal(size=120), "状态": ["正常", "逾期"] * 60})
    definition = ops.label_definition(**config)
    model = ops.train_model(frame.iloc[:60], frame.iloc[60:90], labels=definition)
    calibrated = ops.calibrate_model(model, frame.iloc[90:])
    assert calibrated.samples.target == target
    assert calibrated.samples.features == ["值"]
    assert np.isfinite(calibrated.model.predict_proba(frame[["值"]])).all()
