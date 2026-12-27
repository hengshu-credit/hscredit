"""验证自定义函数的静态契约、具名连线、任务结果与代码回放。"""

import runpy

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hscredit.web import create_app
from hscredit.web import custom_operators as custom
from hscredit.web.flow import FlowGraph, operator_catalog, plan_graph, run_flow
from hscredit.web.storage import Workspace


def node(op, code, **params):
    return {"id": op, "op": op, "x": 0, "y": 0, "params": {"code": code, **params}}


def wire(source, target, slot, port="out"):
    return {"source": source, "target": target, "target_port": slot, "source_port": port}


def test_every_custom_template_matches_its_declared_ports():
    catalog = operator_catalog()
    for op, contract in custom.CONTRACTS.items():
        entry = catalog[op]
        assert entry["group"] == contract.category and entry["wiring"]
        custom.check_function(op, entry["defaults"]["code"])
        assert [p["id"] for p in entry["input_ports"]] == [p.key for p in contract.inputs]
        assert [p["id"] for p in entry["output_ports"]] == [p.key for p in contract.outputs]


def test_named_ports_and_new_fields_survive_task_and_replay(tmp_path, monkeypatch):
    ws = Workspace(tmp_path / "ws")
    frame = pd.DataFrame({"分数": [2, 3, 5, 7]})
    ds = ws.add_dataset(frame, "样本")
    nodes = [node("custom_source", "def run(frame):\n    return frame.copy()"), node("custom_feature", 'def run(frame):\n    frame["翻倍"] = frame["分数"] * 2\n    return frame', output_columns=["分数", "翻倍"]), node("custom_split", 'def run(frame):\n    return {"train": frame.iloc[:2], "test": frame.iloc[2:]}'), {"id": "merge", "op": "concat_frames", "x": 0, "y": 0, "params": {}}]
    edges = [wire("custom_source", "custom_feature", "frame"), wire("custom_feature", "custom_split", "frame"), wire("custom_split", "merge", "left", "test"), wire("custom_split", "merge", "right", "train")]
    config = {"dataset_id": ds["id"], "dataset_revision": 1, "flow_graph": {"nodes": nodes, "edges": edges}}
    dest = tmp_path / "output"
    dest.mkdir()
    result = run_flow(ws, config, dest, lambda *_: None)
    filename = next(f for f in result["artifacts"] if f.endswith(".parquet"))
    expected = pd.DataFrame({"分数": [5, 7, 2, 3], "翻倍": [10, 14, 4, 6]})
    pd.testing.assert_frame_equal(pd.read_parquet(dest / filename), expected)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    replay = runpy.run_path(str(dest / "flow.py"))["output"]
    pd.testing.assert_frame_equal(pd.read_parquet(replay / filename), expected)
    graph = FlowGraph(**config["flow_graph"])
    graph.edges[-1].source_port = "missing"
    with pytest.raises(ValueError, match="输出端口"):
        plan_graph(graph, set(frame))


def test_preview_does_not_execute_code_and_remote_jobs_cannot_run_it(tmp_path):
    with TestClient(create_app(tmp_path), client=("192.0.2.1", 1234)) as client:
        ds = client.app.state.workspace.add_dataset(pd.DataFrame({"x": [1]}), "测试")
        n = node("custom_source", 'def run(frame):\n    raise RuntimeError("只在运行时执行")')
        config = {"dataset_id": ds["id"], "dataset_revision": 1, "flow_graph": {"nodes": [n], "edges": []}}
        preview = client.post("/api/flow/preview", json=config).json()
        assert not preview["error"]
        job = {"kind": "flow", **config}
        assert client.post("/api/jobs", json=job).status_code == 403
        assert client.post("/api/jobs/batch", json={"config": job, "datasets": [{"id": ds["id"], "revision": 1}]}).status_code == 403
        n["params"]["code"] = "def run(other):\n    return other"
        assert "def run(frame)" in client.post("/api/flow/preview", json=config).json()["error"]


def test_model_pipeline_returns_a_downloadable_custom_report(tmp_path):
    catalog = operator_catalog()
    ws = Workspace(tmp_path / "workspace")
    ds = ws.add_dataset(pd.DataFrame({"x": range(64), "y": [0, 1] * 32}), "分类样本")

    def example(op):
        return node(op, catalog[op]["defaults"]["code"])

    nodes = [example("custom_source"), example("custom_split"), {"op": "pair_samples", "id": "pair", "params": {"target": "y", "features": ["x"]}, "x": 0, "y": 0}, example("custom_classifier"), example("custom_report")]
    edges = [wire("custom_source", "custom_split", "frame"), wire("custom_split", "pair", "train", "train"), wire("custom_split", "pair", "test", "test"), wire("pair", "custom_classifier", "samples"), wire("custom_classifier", "custom_report", "artifact")]
    output = tmp_path / "output"
    output.mkdir()
    result = run_flow(ws, {"dataset_id": ds["id"], "dataset_revision": 1, "flow_graph": {"nodes": nodes, "edges": edges}}, output, lambda *_: None)
    outputs = result["node_outputs"]
    assert outputs["custom_split"]["ports"]["train"]["summary"] == {"行数": 48, "字段数": 2}
    assert outputs["custom_split"]["ports"]["test"]["summary"] == {"行数": 16, "字段数": 2}
    assert outputs["custom_report"]["tables"] == ["n5 / 样本概况"]
    assert outputs["custom_report"]["files"] == ["report_n5.xlsx"]
    assert result["tables"]["n5 / 样本概况"] == [{"训练行数": 48, "评估行数": 16}]
    assert {"model_n4.joblib", "report_n5.xlsx"} <= set(result["artifacts"])
    assert (output / "report_n5.xlsx").is_file()


def test_custom_output_summaries_do_not_expose_parameters_or_rows():
    from types import SimpleNamespace

    from hscredit.web.flow import _node_summary
    from hscredit.web.flow_operators import Artifact, Samples

    config = custom.run_operator("custom_tuning", custom.CONTRACTS["custom_tuning"].template)
    assert _node_summary("custom_tuning", config) == {"搜索维度": 1, "验证方式": "交叉验证"}
    data = pd.DataFrame({"客户标识": [10001, 10002, 10003]})
    model = Artifact(Samples(data[:2], data[2:], ["客户标识"], "额度"), object())
    assert _node_summary("custom_regressor", model) == {"训练样本数": 2, "评估样本数": 1, "输入特征数": 1}
    assert _node_summary("custom_report", {"汇总": [{"名字": "保密"}, {"嵌套": {"分组": [1]}}]}) == {"结果表数": 1}
    selector = SimpleNamespace(fitted=SimpleNamespace(selected_features_=["客户标识"]))
    assert _node_summary("VarianceSelector", selector) == {"选中特征数": 1}


def test_custom_source_uses_task_snapshot_alongside_another_source(tmp_path):
    ws = Workspace(tmp_path / "ws")
    primary = ws.add_dataset(pd.DataFrame({"x": [10]}), "主样本")
    other = ws.add_dataset(pd.DataFrame({"x": [20]}), "对照")
    graph = {"nodes": [node("custom_source", "def run(frame):\n    return frame"), {"id": "other", "op": "pandas_frame", "params": {"dataset_id": other["id"]}, "x": 0, "y": 0}, {"id": "merged", "op": "concat_frames", "params": {}, "x": 0, "y": 0}], "edges": [wire("custom_source", "merged", "left"), wire("other", "merged", "right")]}
    result = run_flow(ws, {"dataset_id": primary["id"], "dataset_revision": 1, "flow_graph": graph}, tmp_path, lambda *_: None)
    file = next(f for f in result["artifacts"] if f.endswith(".parquet"))
    assert pd.read_parquet(tmp_path / file)["x"].tolist() == [10, 20]


@pytest.mark.parametrize(
    "op,code,message",
    [
        ("custom_feature", "def run(frame):\n    return 1", "返回类型"),
        ("custom_feature", "def run(frame):\n    return frame.assign(y=2)", "字段"),
        ("custom_split", 'def run(frame):\n    return {"train":frame}', "输出端口"),
    ],
)
def test_rejects_invalid_result_at_node_boundary(op, code, message):
    with pytest.raises(ValueError, match=message):
        custom.run_operator(op, code, frame=pd.DataFrame({"x": [1]}))
