"""核对页面提交、任务画布落盘、按连线执行和页面结果之间的边界。"""

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hscredit.web import _worker, create_app, flow, task_flow, task_third_party
from hscredit.web.storage import write_json


@pytest.fixture
def queued(tmp_path, monkeypatch):
    with TestClient(create_app(tmp_path)) as client:
        workspace = client.app.state.workspace
        sample = pd.DataFrame({"评分": range(120), "标签": [0, 1, 0, 0, 1] * 24, "逾期": [0, 3, 4, 7, 10] * 24})
        source = workspace.add_dataset(sample, "开发")
        graphs = {}

        def enqueue(identifier):
            directory = workspace.path("jobs", identifier)
            graphs[identifier] = json.loads((directory / task_flow.GRAPH_FILE).read_text(encoding="utf-8"))

        monkeypatch.setattr(client.app.state.jobs, "enqueue", enqueue)
        yield client, workspace, source, graphs


@pytest.mark.parametrize(
    "kind, options, operation, output",
    [
        ("explore", {"targets": ["标签"], "bins": 4}, "explore_binning", "exploration"),
        ("strategy", {"target": "标签", "strategy_mode": "single"}, "strategy_single", "candidates"),
        ("model", {"target": "标签", "models": ["logistic"], "library_params": {"model_excel": {"with_plots": False}}}, "model_candidates", "best_model"),
        ("third_party", {"overdue": ["逾期"], "dpds": [7, 3, 0], "pictures": [], "long_format": True}, "third_party_overdue", "complete"),
    ],
)
def test_pages_execute_saved_graph_and_keep_page_results(queued, monkeypatch, kind, options, operation, output):
    client, workspace, source, graphs = queued
    # 即使旧页面回传了另一张画布，也必须按当前绑定和表单重新生成。
    response = client.post("/api/jobs", json={"kind": kind, "dataset_id": source["id"], "workflow": True, "features": ["评分"], "flow_graph": {"nodes": [], "edges": []}, **options})
    assert response.status_code == 202, response.text
    job = response.json()
    assert job["kind"] == kind and "flow_graph" not in job["config"]
    assert not workspace.list("flows")
    directory = workspace.path("jobs", job["id"])
    graph = graphs[job["id"]]
    nodes = {node["op"]: node["params"] for node in graph["nodes"]}
    assert operation in nodes and list(nodes)[-1] == "task_result"
    assert graph["nodes"][0]["params"]["dataset_revision"] == 1
    if kind == "third_party":
        assert nodes[operation]["dpds"] == [7, 3, 0]
        assert nodes["third_party_report"]["long_format"] and nodes["third_party_report"]["pictures"] == []

    # 画布保存顺序不代表执行顺序。倒序存放节点并保留接线，验证实际按拓扑执行。
    graph["nodes"].reverse()
    write_json(directory / task_flow.GRAPH_FILE, graph)
    original = flow.run_flow
    calls = []

    def observed(ws, config, *args, **kwargs):
        calls.append(config["flow_graph"])
        return original(ws, config, *args, **kwargs)

    monkeypatch.setattr(flow, "run_flow", observed)
    _worker.run(workspace.root, job["id"])
    outcome = json.loads((directory / "outcome.json").read_text(encoding="utf-8"))
    assert calls == [graph]
    assert outcome["ok"], outcome.get("message")
    assert outcome["flow_execution"] == {"current": None, "completed": list(nodes)}
    result = outcome["result"]
    assert result[output] and result["tables"] and "node_outputs" not in result
    assert any(file.endswith(".xlsx") for file in result["artifacts"])
    assert all((directory / file).is_file() for file in result["artifacts"])
    assert not {"flow.py", task_flow.GRAPH_FILE}.intersection(result["artifacts"])


def test_batch_pins_each_source_and_rejects_broken_graph_before_reading(queued, monkeypatch):
    client, workspace, source, graphs = queued
    other = workspace.add_dataset(pd.DataFrame({"评分": [5, 2, 1]}), "留出")
    request = {"config": {"kind": "explore", "dataset_id": source["id"], "feature": "评分"}, "datasets": [{"id": item["id"], "revision": 1} for item in (source, other)]}
    jobs = client.post("/api/jobs/batch", json=request).json()["jobs"]
    for job, asset in zip(jobs, (source, other)):
        graph = graphs[job["id"]]
        assert graph["nodes"][0]["params"]["dataset_id"] == asset["id"]
    assert len(graphs) == 2
    monkeypatch.setattr("hscredit.web.exploration.read_exploration", lambda *a, **kw: pytest.fail("不应开始读取快照"))
    for job, error in zip(jobs, ("循环", "配置")):
        directory = workspace.path("jobs", job["id"])
        graph = graphs[job["id"]]
        if error == "循环":
            graph["edges"].append({"source": "task_result", "target": "explore_snapshot"})
        else:
            graph["nodes"][0]["params"]["dataset_revision"] = 2
        write_json(directory / task_flow.GRAPH_FILE, graph)
        _worker.run(workspace.root, job["id"])
        outcome = json.loads((directory / "outcome.json").read_text(encoding="utf-8"))
        assert not outcome["ok"] and error in outcome["message"]
        assert not (directory / "report.xlsx").exists()


def test_failed_report_preserves_chapter_details_and_stops_downstream(queued, monkeypatch):
    client, workspace, source, _ = queued
    job = client.post("/api/jobs", json={"kind": "third_party", "dataset_id": source["id"], "target": "标签", "features": ["评分"]}).json()

    class Incomplete:
        def status_table(self):
            return pd.DataFrame([{"章节": "分箱", "状态": "失败"}])

    def fail(ctx, sample, params):
        error = ValueError("章节生成失败")
        error.result = Incomplete()
        raise error

    monkeypatch.setitem(task_third_party.OPERATORS, "third_party_report", fail)
    _worker.run(workspace.root, job["id"])
    directory = workspace.path("jobs", job["id"])
    outcome = json.loads((directory / "outcome.json").read_text(encoding="utf-8"))
    assert not outcome["ok"] and "章节生成失败" in outcome["message"]
    assert outcome["flow_execution"] == {"current": "third_party_report", "completed": ["third_party_source", "third_party_target"]}
    assert outcome["result"] == {"tables": {"章节状态": [{"章节": "分箱", "状态": "失败"}]}, "artifacts": [], "complete": False}
    assert not (directory / "report.xlsx").exists()
