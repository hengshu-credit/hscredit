"""从任务管理查看、另存、修改和运行画布，保留历史版本与节点结果边界。"""

import json
import time
from copy import deepcopy

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hscredit.web import create_app
from hscredit.web.storage import write_json
from hscredit.web.task_flow import GRAPH_FILE


@pytest.fixture
def platform(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        workspace = client.app.state.workspace
        data = pd.DataFrame({"评分": range(80), "金额": range(20, 100), "标签": [0, 0, 1, 1] * 20, "渠道": ["甲", "乙"] * 40})
        dataset = workspace.add_dataset(data, "客户样本")
        workspace.replace_dataset(dataset["id"], data.iloc[:40], expected_revision=1, processing={"description": "截取"})
        yield client, workspace, {"dataset_id": dataset["id"], "dataset_revision": 1}


def _wait(client, url):
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        state = client.get(url + "/progress").json()
        if state["status"] in {"成功", "失败", "已停止"}:
            assert state["status"] == "成功", state
            return client.get(url + "/canvas").json()
        time.sleep(0.1)
    pytest.fail("画布运行超时")


def test_inspect_copy_edit_and_run_independent_snapshot(platform):
    client, ws, binding = platform
    job = client.post("/api/jobs", json={**binding, "kind": "explore", "workflow": True, "features": ["评分"], "targets": ["标签"], "bins": 4}).json()
    url = "/api/jobs/" + job["id"]
    canvas = _wait(client, url)
    assert not canvas["reconstructed"]
    graph = canvas["graph"]
    assert graph == json.loads((ws.path("jobs", job["id"]) / GRAPH_FILE).read_text(encoding="utf-8"))
    outputs = canvas["job"]["result"]["node_outputs"]
    assert outputs["explore_snapshot"]["summary"]["行数"] == 80
    assert set(outputs) == {node["id"] for node in graph["nodes"]}
    assert outputs["task_result"]["files"] == ["report.xlsx"]
    assert "tables" not in canvas["job"]["result"]
    assert client.get(url + "/files/task-outputs.json").status_code == 404
    query = {"node_id": "explore_snapshot", "table": outputs["explore_snapshot"]["tables"][0], "limit": 1}
    page = client.get(url + "/node-table", params=query).json()
    assert page["total"] == 4 and page["rows"][0]["字段名"] == "评分"
    assert client.get(url + "/node-table", params={**query, "table": "字段概况"}).status_code == 404
    assert client.get(url + "/node-table", params={"node_id": "explore_summary", "table": "字段概况"}).json()["total"] == 3
    distribution = {"node_id": "explore_interaction", "table": "分布 / 评分"}
    assert client.get(url + "/node-table", params=distribution).json()["total"] == 4
    assert client.get("/api/flows").json() == []
    saved = client.post(url + "/save-flow", json={"name": " 探索副本 "}).json()
    assert saved["job_id"] == job["id"] and saved["name"] == "探索副本"
    assert saved["source"] == {"id": binding["dataset_id"], "revision": 1}
    assert client.post(url + "/save-flow", json={"name": "探索副本"}).status_code == 409
    resource = "/api/flows/" + saved["id"]
    copy = client.get(resource).json()["graph"]
    assert copy == graph
    axis = next(n for n in copy["nodes"] if n["op"] == "explore_interaction")
    axis.update(x=840, y=230, title="调整后分布")
    axis["params"]["bins"] = 8
    preview = client.post("/api/flow/task-preview", json={"flow_graph": copy}).json()
    assert preview["error"] is None and preview["graph"] == copy
    assert client.put(resource, json={"name": saved["name"], "expected_revision": 1, "graph": copy}).json()["revision"] == 2
    assert client.post(resource + "/run?expected_revision=1").status_code == 409
    new = client.post(resource + "/run?expected_revision=2").json()["job"]
    assert new["kind"] == "explore" and new["id"] != job["id"]
    assert "flow_graph" not in new["config"] and new["config"]["bins"] == 8
    rerun = "/api/jobs/" + new["id"]
    assert _wait(client, rerun)["graph"] == copy
    assert client.get(resource).json()["job_id"] == new["id"]
    for address, count in ((url, 4), (rerun, 8)):
        rows = client.get(address).json()["result"]["exploration"]["distribution"]
        assert len(rows) == count and sum(row["样本数"] for row in rows) == 80
    assert client.get(url + "/canvas").json() == canvas


def test_view_and_preview_do_not_parse_large_report(platform, monkeypatch):
    client, ws, binding = platform
    from hscredit.web.task_outputs import OUTPUTS_FILE

    monkeypatch.setattr(client.app.state.jobs, "enqueue", lambda *_: None)
    job = client.post("/api/jobs", json={**binding, "kind": "explore", "feature": "评分"}).json()
    directory = ws.path("jobs", job["id"])
    ws.update("jobs", job["id"], status="成功", artifacts=["report.xlsx"])
    (directory / "result.json").write_text("此路径不应解析完整报告", encoding="utf-8")
    index = {
        "explore_snapshot": {"tables": ["预览"], "files": [], "summary": {"行数": 80}, "ports": {}},
        "task_result": {"tables": ["字段概况"], "files": ["report.xlsx", "未发布.csv"], "summary": {}, "ports": {}},
    }
    write_json(directory / OUTPUTS_FILE, {"node_outputs": index, "tables": {"预览": [{"字段名": "评分"}]}})
    url = "/api/jobs/" + job["id"]
    view = client.get(url + "/canvas").json()
    assert view["job"]["result"]["node_outputs"]["task_result"]["files"] == ["report.xlsx"]
    assert client.get(url + "/node-table", params={"node_id": "explore_snapshot", "table": "预览"}).json()["rows"] == [{"字段名": "评分"}]


@pytest.mark.parametrize(
    "kind,options,step",
    [
        ("model", {"models": ["logistic"], "selector": "iv_batch"}, "model_screen"),
        ("strategy", {"strategy_mode": "binary"}, "strategy_binary"),
        ("third_party", {"target": None, "tag": "金额", "operator": ">", "dpd": 60}, "third_party_overdue"),
        ("ruleset", {"selected_rules": [{"name": "高分", "expression": "评分 > 45"}]}, "ruleset_combine"),
        ("interaction", {}, "interaction_statistics"),
    ],
)
def test_task_templates_round_trip_and_validate_before_enqueue(platform, monkeypatch, kind, options, step):
    client, _, binding = platform
    queued = []
    monkeypatch.setattr(client.app.state.jobs, "enqueue", queued.append)
    original = client.post("/api/jobs", json={**binding, "kind": kind, "workflow": True, "features": ["评分"], "target": "标签", **options})
    assert original.status_code == 202, original.text
    job = original.json()
    url = "/api/jobs/" + job["id"]
    view = client.get(url + "/canvas").json()
    assert view["job"]["result"] == {"node_outputs": {}}
    graph = view["graph"]
    assert step in [n["op"] for n in graph["nodes"]]
    payload = {**binding, "kind": "flow", "flow_graph": graph}
    rerun = client.post("/api/jobs", json=payload)
    assert rerun.status_code == 202, rerun.text
    assert rerun.json()["kind"] == kind
    assert rerun.json()["config"]["features"] == job["config"]["features"]
    saved = client.post(url + "/save-flow", json={"name": "测试流程"}).json()
    assert client.post(f"/api/flows/{saved['id']}/run?expected_revision=1").status_code == 202
    assert client.post("/api/jobs", json={**payload, "dataset_revision": 2}).status_code == 400
    for mutation in ("断线", "外部算子", "越界", "嵌套"):
        changed = deepcopy(graph)
        if mutation == "断线":
            changed["edges"].pop()
        elif mutation == "外部算子":
            changed["nodes"][0]["op"] = "custom_source"
        elif mutation == "越界":
            next(n["params"] for n in changed["nodes"] if "max_n_bins" in n["params"])["max_n_bins"] = -1
        else:
            changed["nodes"][0]["params"]["flow_graph"] = graph
        assert client.post("/api/flow/task-preview", json={"flow_graph": changed}).json()["error"]
        assert client.post("/api/jobs", json={**payload, "flow_graph": changed}).status_code in {400, 403}
    assert len(queued) == 3


def test_legacy_task_read_and_copy_do_not_run_or_change_history(platform, monkeypatch):
    client, ws, binding = platform
    identifier = "f" * 32
    folder = ws.path("jobs", identifier)
    folder.mkdir()
    config = {"kind": "strategy", "workflow": True, "target": "标签", "features": ["评分"], **binding}
    write_json(folder / "metadata.json", {"id": identifier, "kind": "strategy", "status": "成功", **binding, "config": config, "created_at": "2026-10-01", "artifacts": ["report.xlsx"]})
    write_json(folder / "result.json", {"tables": {"训练集 / 评分 / 单变量分箱表": [{"样本总数": 80}]}, "artifacts": ["report.xlsx"]})
    before = {path.name: path.read_bytes() for path in folder.iterdir()}
    monkeypatch.setattr(ws, "read_dataset", lambda *a, **kw: pytest.fail("不应重新读取原始数据"))
    monkeypatch.setattr(client.app.state.jobs, "enqueue", lambda *_: pytest.fail("不应自动提交"))
    url = "/api/jobs/" + identifier
    view = client.get(url + "/canvas").json()
    outputs = view["job"]["result"]["node_outputs"]
    assert view["reconstructed"] and outputs["strategy_features"]["tables"] == ["训练集 / 评分 / 单变量分箱表"]
    assert "strategy_samples" not in outputs
    assert client.post(url + "/save-flow", json={"name": "历史策略"}).status_code == 201
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == before


def test_manual_job_canvas_keeps_native_operators(platform):
    client, _, binding = platform
    nodes = [{"id": "s", "op": "pandas_frame", "params": {"dataset_id": binding["dataset_id"], "revision": 1}, "x": 20, "y": 60}, {"id": "f", "op": "field_set", "params": {"mode": "keep", "fields": ["评分"]}, "x": 300, "y": 60}]
    job = client.post("/api/jobs", json={**binding, "kind": "flow", "flow_graph": {"version": 2, "nodes": nodes, "edges": [{"source": "s", "target": "f"}]}}).json()
    url = "/api/jobs/" + job["id"]
    view = _wait(client, url)
    assert view["graph"] == job["config"]["flow_graph"] and not view["reconstructed"]
    assert view["job"]["result"]["node_outputs"]["f"]["tables"]
    saved = client.post(url + "/save-flow", json={"name": "原生副本"}).json()
    assert client.get("/api/flows/" + saved["id"]).json()["graph"] == view["graph"]
