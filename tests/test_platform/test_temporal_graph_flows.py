"""从订单快照到时序图报告的画布接线、留出及回放检查。"""

import runpy

import numpy as np
import pandas as pd
import pytest

from hscredit.web.flow import FlowGraph, operator_catalog, plan_graph, run_flow
from hscredit.web.flow_graph_learning import split_graph, temporal_graph
from hscredit.web.storage import Workspace


def _orders():
    pos = np.arange(60)
    times = pd.date_range("2025-01-01", periods=len(pos))
    return (
        pd.DataFrame(
            {
                "放款时间": times,
                "申请": times - pd.Timedelta(hours=1),
                "客户编号": pos // 2,
                "评分": np.cos(pos),
                "金额": pos + 1,
                "FPD": (pos // 2) % 2,
                "余额": pos / 20 - 0.25,
                "无关": 1,
            }
        )
        .sample(frac=1, random_state=20)
        .reset_index(drop=True)
    )


def _canvas(asset, objective="classification", user_col=None, *, tuning=True):
    def node(key, op, **params):
        return dict(id=key, op=op, params=params, x=0, y=0)

    nodes = [
        node("source", "pandas_frame", dataset_id=asset["id"]),
        node(
            "builder",
            "temporal_graph",
            target="FPD" if objective == "classification" else "余额",
            features=["评分"],
            user_col=user_col,
            cutoff_col="申请",
            objective=objective,
            report_fields=["金额"],
            max_neighbors=5,
            freq="12h",
        ),
        node("split", "split_graph"),
        node("train", "GCN", params={"max_epochs": 1, "hidden_dim": 4}),
        node("report", "graph_report", with_plots=False, bins=3, weight_col="金额"),
    ]
    edges = [dict(source=a["id"], target=b["id"]) for a, b in zip(nodes, nodes[1:])]
    if tuning:
        nodes.append(node("search", "graph_search", candidates={"learning_rate": [0.01]}))
        edges.insert(0, dict(source="search", target="train", target_port="tuning"))
    return dict(version=2, nodes=nodes, edges=edges)


def test_temporal_operator_preserves_target_rows_and_time_order():
    spec = operator_catalog()["temporal_graph"]
    assert spec["inputs"] == ("frame",) and spec["output"] == "graph_data"
    assert spec["defaults"]["freq"] == "D" and "target" in spec["params"]
    data = _orders()
    asset = temporal_graph(
        data,
        features=["评分"],
        target="余额",
        objective="regression",
        cutoff="2025-02-01",
        user_col="客户编号",
        report_fields=["金额"],
    )
    expected = data[data["放款时间"] < "2025-02-01"].sort_values("放款时间").drop_duplicates("客户编号", keep="last")
    assert asset.task == "graph" and asset.settings["objective"] == "regression"
    np.testing.assert_array_equal(asset.target_frame["源行号"], expected.index)
    np.testing.assert_array_equal(asset.target_frame["金额"], expected["金额"])
    np.testing.assert_allclose(asset.labels, expected["余额"])
    split = split_graph(asset, seed=17)
    assert split.mode == "transductive" and all(g is asset.graph for g in split.graphs.values())
    np.testing.assert_array_equal(np.concatenate(list(split.positions.values())), np.arange(len(expected)))
    with pytest.raises(ValueError, match="按时间"):
        split_graph(asset, mode="inductive")


def _with_label(canvas):
    builder = next(n for n in canvas["nodes"] if n["id"] == "builder")
    params = builder["params"]
    label = dict(target=params.pop("target"), task_type=params.pop("objective"))
    canvas["nodes"].insert(1, dict(id="label", op="label_definition", x=0, y=0, params=label))
    edge = next(e for e in canvas["edges"] if e["source"] == "source")
    edge["target"] = "label"
    canvas["edges"].append(dict(source="label", target="builder", source_port="data"))


def test_temporal_canvas_projects_only_known_graph_inputs(tmp_path):
    data = _orders()
    workspace = Workspace(tmp_path / "workspace")
    canvas = _canvas(workspace.add_dataset(data, "订单"), user_col="客户编号")
    _with_label(canvas)
    canvas["nodes"][1]["params"] = {"label_mode": "overdue", "overdue": ["余额"], "dpds": [0]}
    steps = plan_graph(FlowGraph(**canvas), set(data), workspace=workspace)
    params = {node.op: values for node, values, _, _ in steps}
    assert set(params["pandas_frame"]["projection"]) == {"放款时间", "申请", "客户编号", "余额", "金额", "评分"}
    assert params["temporal_graph"]["target"] == "余额_0+"
    canvas["nodes"][2]["params"]["features"] = ["余额"]
    with pytest.raises(ValueError, match="标签来源"):
        plan_graph(FlowGraph(**canvas), set(data), workspace=workspace)
    canvas["nodes"][2]["params"]["features"] = ["评分"]
    canvas["nodes"].append(dict(id="other", op="exploration_report", x=0, y=0, params={}))
    canvas["edges"].append(dict(source="label", target="other", source_port="data"))
    steps = plan_graph(FlowGraph(**canvas), set(data), workspace=workspace)
    assert "projection" not in steps[0][1]


@pytest.mark.parametrize(
    "key,change,reason",
    [
        ("builder", {"features": ["FPD"]}, "重复"),
        ("builder", {"time_col": "不存在"}, "缺少"),
        ("builder", {"freq": "0D"}, "freq"),
        ("split", {"mode": "inductive"}, "按时间"),
        ("train", {"params": {"normalization": "batch"}}, "归一化"),
        ("train", {"learner": "GraphSAGE"}, "GCN"),
        ("search", {"metric": "mae"}, "分类指标"),
    ],
)
def test_temporal_canvas_rejects_invalid_options(key, change, reason):
    graph = _canvas({"id": "s"})
    step = next(n for n in graph["nodes"] if n["id"] == key)
    if "learner" in change:
        step["op"] = change["learner"]
    else:
        step["params"].update(change)
    with pytest.raises(ValueError, match=reason):
        plan_graph(FlowGraph(**graph), set(_orders()))


@pytest.mark.parametrize("objective", ["classification", "regression"])
@pytest.mark.parametrize("user_col", [None, "客户编号"])
def test_temporal_canvas_model_and_prediction_report(tmp_path, monkeypatch, objective, user_col):
    pytest.importorskip("torch_geometric")
    data = _orders()
    workspace = Workspace(tmp_path / "workspace")
    asset = workspace.add_dataset(data, "订单")
    canvas = _canvas(asset, objective, user_col, tuning=bool(user_col))
    if user_col:
        _with_label(canvas)
    config = dict(dataset_id=asset["id"], dataset_revision=1, flow_graph=canvas)
    result = run_flow(workspace, config, tmp_path, lambda *_: None)
    script = (tmp_path / "flow.py").read_text(encoding="utf8")
    assert "flow.temporal_graph(" in script and "columns=" in script and "无关" not in script
    assert "# 图模型 · GCN" in script
    assert result["node_outputs"]["train"]["files"][0].endswith(".pkl")
    tables = {key.split(" / ")[-1]: rows for key, rows in result["tables"].items()}
    assert tables["时序构图摘要"] and tables["图任务整体效果"]
    assert {r["指标"] for r in tables["验证搜索"]} == {"rmse" if objective == "regression" else "log_loss"}
    assert ("逐类效果" in tables) == (objective == "classification")
    predictions = next(f for f in result["artifacts"] if f.endswith(".csv"))
    details = pd.read_csv(tmp_path / predictions)
    expected = data.sort_values("放款时间")
    if user_col:
        expected = expected.drop_duplicates(user_col, keep="last")
        np.testing.assert_array_equal(details["用户标识"], expected[user_col])
    np.testing.assert_array_equal(details["源行号"], expected.index)
    if objective == "regression":
        np.testing.assert_allclose(details["实际值"], expected["余额"])
        np.testing.assert_allclose(details["残差"], details["预测值"] - expected["余额"].to_numpy())
    if objective == "regression" and user_col:
        monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
        output = runpy.run_path(str(tmp_path / "flow.py"))["output"]
        pd.testing.assert_frame_equal(details, pd.read_csv(output / predictions))
