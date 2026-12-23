"""跨模块画布的端口、标签分母、独立分箱和 Python 回放验证。"""

import runpy

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from hscredit.web import flow_operators as ops
from hscredit.web.flow import FlowGraph, plan_graph, run_flow
from hscredit.web.flow_fields import META
from hscredit.web.storage import Workspace


def test_rule_matrix_reuses_fitted_rules_with_per_sample_labels(tmp_path):
    rng = np.random.RandomState(4)
    x = rng.randn(300)
    train = ops.label_definition(pd.DataFrame({"分数": x, "主标签": (x + rng.randn(300) > 0).astype(int)}), target="主标签")
    outputs = ops.mine_tree_rules(
        train,
        mode="binary",
        tree_edits=[dict(node=0, action="split", feature="分数", threshold=0)],
        min_samples_leaf=5,
        min_lift=1.01,
        top_n=1,
    )
    assert len(outputs["all"].items) >= 2 and len(outputs["out"].items) == 1
    policy = ops.combine_rules(outputs["out"])
    test = ops.label_definition(
        pd.DataFrame({"分数": [-2.0, 0.1, 2.0], "MOB6": [31.0, np.nan, 0.0]}),
        overdue=["MOB6"],
        dpds=[7, 30],
        drop_missing=False,
    )
    oot = ops.label_definition(
        pd.DataFrame({"分数": [3.0, -1.0, 1.0], "MOB1": [16.0, 0.0, 0.0]}),
        overdue=["MOB1"],
        dpds=[3, 15],
        drop_missing=False,
    )
    report = ops.comparison_report(policy, test, oot, directory=tmp_path, name="matrix", input_names=["策略", "测试", "OOT"])
    rows = report["逐规则评估"]
    assert [(r["标签"], r["有效样本数"]) for r in rows] == [(label, count) for frame, count in [(test, 2), (oot, 3)] for label in frame.attrs[META]["labels"]]
    for row, frame in zip(rows, [test, test, oot, oot]):
        valid = frame[row["标签"]].notna()
        mask = outputs["out"].items[0].predict(frame).astype(bool)
        assert row["命中样本数"] == (mask & valid).sum()
        assert row["命中坏样本数"] == frame.loc[mask & valid, row["标签"]].sum()


@pytest.mark.parametrize("shared,custom", [(False, False), (True, False), (True, True)])
def test_third_party_combines_independent_groups_and_replays(tmp_path, monkeypatch, shared, custom):
    w = Workspace(tmp_path / "platform")
    x = np.arange(100)
    ids = [w.add_dataset(pd.DataFrame({"x": x + i * 150, "y": x % 2, "组": np.where(x % 3 == 0, "一组", "二组")}), str(i))["id"] for i in range(2)]

    def node(key, op, **params):
        return dict(id=key, op=op, x=0, y=0, params=params)

    graph = dict(
        version=2,
        nodes=[
            node("src1", "pandas_frame", dataset_id=ids[0]),
            node("src2", "pandas_frame", dataset_id=ids[1]),
            node("labels", "label_definition", target="y"),
            node("batch", "feature_batch_report", features=["x"], group_col="组", pictures=[]),
        ],
        edges=[
            dict(source="src1", target="labels"),
            dict(source="src2", target="labels", target_port="in_2"),
            dict(source="labels", source_port="data_2", target="batch", target_port="sample_10"),
            dict(source="labels", source_port="data", target="batch", target_port="sample_2"),
        ],
    )
    if shared:
        for edge in graph["edges"][-2:]:
            edge["input_order"] = int(edge["target_port"].split("_")[1])
            edge["target_port"] = "sample"
    if custom:
        params = graph["nodes"][-1]["params"]
        params.update(min_n_bins=3, bins=2, min_bin_size=0.05, freq="Q", long_format=True)
        with pytest.raises(ValueError, match="最少分箱数"):
            plan_graph(FlowGraph(**graph), {"x", "y", "组"}, workspace=w)
        params["bins"] = 4
    result = run_flow(w, dict(dataset_id=ids[0], dataset_revision=1, flow_graph=graph), tmp_path, lambda *_: None)
    names = result["node_outputs"]["batch"]["files"]
    entries = next(v for k, v in result["tables"].items() if k.endswith(" / 报告目录"))
    assert [e["样本数"] for e in entries] == [34, 66, 34, 66]
    assert " 2 · " in entries[0]["输入样本"] and " 10 · " in entries[-1]["输入样本"]
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    replay = runpy.run_path(str(tmp_path / "flow.py"))["output"]
    with load_book(tmp_path / names[0]) as actual, load_book(replay / names[0]) as copy:
        assert actual.sheetnames == copy.sheetnames == [e["工作表"] for e in entries]
        for name in actual.sheetnames:
            assert list(actual[name].values) == list(copy[name].values)
        assert list(actual.worksheets[0].values) != list(actual.worksheets[2].values)
    if shared:
        bad_edges = [*graph["edges"], {**graph["edges"][-1], "input_order": 3}]
        with pytest.raises(ValueError, match="输入不能重复"):
            plan_graph(FlowGraph(**{**graph, "edges": bad_edges}), {"x", "y", "组"}, workspace=w)
        bad_edges = [{**edge, "target_port": "model"} if edge["target"] == "batch" else edge for edge in graph["edges"]]
        with pytest.raises(ValueError, match="集合输入端口|端口无效"):
            plan_graph(FlowGraph(**{**graph, "edges": bad_edges}), {"x", "y", "组"}, workspace=w)
        graph["edges"][-1]["input_order"] = 10
    else:
        graph["edges"][-1]["target_port"] = "sample_10"
    with pytest.raises(ValueError, match="端口无效或重复"):
        plan_graph(FlowGraph(**graph), {"x", "y", "组"}, workspace=w)


def load_book(path):
    from contextlib import closing

    return closing(load_workbook(path, read_only=True, data_only=True))


def test_exploration_uses_upstream_projected_fields(tmp_path):
    frame = pd.DataFrame({"x": np.arange(80), "y": [0, 1] * 40})
    derived = ops.derive_feature(frame, field_name="平方", expression="x*x")
    result = ops.exploration_report(derived, derived.iloc[:40], directory=tmp_path, name="eda", features=["x", "平方"], group_col="y")
    assert result["交互概况"][0]["共同有效样本数"] == 80
    assert result["x分布"] and result["平方分布"]
    with load_book(tmp_path / "report_eda.xlsx") as book:
        assert "字段概况" in book.sheetnames and "x × 平方 密度" in book.sheetnames
