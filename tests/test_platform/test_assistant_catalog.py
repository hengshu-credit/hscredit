"""无手工引用的真实目录和固定版本路径，避免把样例、配置或日志交给模型。"""

import json
from uuid import uuid4

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from hscredit.web import assistant, create_app
from hscredit.web.assistant_catalog import AssistantCatalog
from hscredit.web.graph_datasets import karate_dataset
from hscredit.web.storage import Workspace, write_json


def test_unbound_chat_reads_directory_but_cannot_bypass_binding(tmp_path):
    with TestClient(create_app(tmp_path, token="a" * 24)) as client:
        info = client.app.state.workspace.add_dataset(pd.DataFrame({"客户": ["不返回明细"]}), "订单样本")
        path = "/api/assistant/chat"
        request = {"tool": {"name": "hscredit_datasets", "arguments": {}}}
        assert client.post(path, json=request).status_code == 401
        client.headers["Authorization"] = "Bearer " + "a" * 24
        response = client.post(path, json=request)
        receipt = json.loads(list(response.iter_lines())[1])
        assert receipt["result"]["数据集"] == [{"名称": "订单样本", "类型": "表格", "数据版本": 1, "样本数": 1, "字段数": 1}]
        assert info["id"] not in response.text and "不返回明细" not in response.text
        assert client.post(path, json={**request, "dataset_id": info["id"], "revision": 1}).status_code == 400
        assert client.post(path, json={"tool": {"name": "hscredit_profile", "arguments": {}}}).status_code == 400


def test_catalog_search_paging_and_version_pin(tmp_path, monkeypatch):
    workspace = Workspace(tmp_path)
    frame = pd.DataFrame({"FPD": [0, 1], "评分": [2, 3]})
    data = workspace.add_dataset(frame, "客户A")
    workspace.add_dataset(frame, "客户AB")
    workspace.add_graph_dataset(karate_dataset(), "示例图")
    workspace.replace_dataset(data["id"], frame.iloc[:1], expected_revision=1, processing={"description": "筛选"})
    monkeypatch.setattr(workspace, "read_snapshot_columns", lambda *_: pytest.fail("查目录不应读取样本"))
    issued = []

    def issue(meta):
        issued.append((meta["id"], meta["revision"]))
        return uuid4().hex

    catalog = AssistantCatalog(workspace, issue)
    first, second = [catalog.call("hscredit_datasets", {"query": "客户a", "kind": "table", "page_size": 1, "page": page}) for page in (1, 2)]
    assert first["匹配数"] == second["匹配数"] == 2 and first["还有更多"] and not second["还有更多"]
    assert len(issued) == 2 and {first["数据集"][0]["名称"], second["数据集"][0]["名称"]} == {"客户A", "客户AB"}
    old = catalog.call("hscredit_datasets", {"query": "客户a", "revision": 1})["数据集"]
    assert len(old) == 1 and old[0]["样本数"] == 2 and issued[-1] == (data["id"], 1)
    graph = catalog.call("hscredit_datasets", {"kind": "graph"})["数据集"][0]
    assert graph["节点数"] == 34 and graph["类型"] == "图" and "字段数" not in graph
    for args in ({"revision": 1}, {"revision": 99, "query": "客户A"}, {"page": True}, {"page_size": 21}, {"dataset_id": data["id"]}, {"reference": old[0]["reference"]}):
        with pytest.raises(ValueError):
            catalog.call("hscredit_datasets", args)


def test_recent_jobs_rebind_only_eligible_snapshots(tmp_path):
    workspace = Workspace(tmp_path)
    source = workspace.add_dataset(pd.DataFrame({"FPD": [0, 1]}), "样本")
    workspace.replace_dataset(source["id"], pd.DataFrame({"FPD": [1]}), expected_revision=1, processing={"description": "筛选"})
    ids = []
    for kind, extra in [("model", {}), ("model", {"test_dataset": {"id": "跨表标识"}}), ("flow", {"flow_graph": {}}), ("ruleset", {})]:
        identifier = uuid4().hex
        ids.append(identifier)
        folder = workspace.path("jobs", identifier)
        folder.mkdir()
        job = {
            "id": identifier,
            "created_at": "2026-12-29T14:00:00",
            "kind": kind,
            "status": "失败",
            "dataset_id": source["id"],
            "dataset_revision": 1,
            "config": {"kind": kind, **extra},
            "message": "本地日志内容",
        }
        write_json(folder / "metadata.json", job)
    catalog = AssistantCatalog(workspace, lambda meta: "引用版本" + str(meta["revision"]))
    reply = catalog.call("hscredit_recent_jobs", {"status": "失败"})
    assert reply["匹配数"] == 4
    assert all(secret not in str(reply) for secret in (source["id"], "跨表标识", "本地日志内容", "flow_graph"))
    assert [row["job_id"] for row in reply["任务"] if "reference" in row] == ids[:1]
    result = catalog.call("hscredit_recent_jobs", {"job_id": ids[0]})["任务"][0]
    assert result["reference"] == "引用版本1"
    assert catalog.call("hscredit_recent_jobs", {"job_id": "f" * 32})["匹配数"] == 0
    with pytest.raises(ValueError):
        catalog.call("hscredit_recent_jobs", {"job_id": "../"})


def test_workspace_preset_permissions_and_schema():
    tools = assistant._workspace_definitions()
    for tool in tools:
        Draft202012Validator.check_schema(tool["inputSchema"])
        assert not tool["inputSchema"]["additionalProperties"]
    by_name = {item["name"]: item["inputSchema"] for item in tools}
    assert len(by_name) == len(tools)
    common = {"hscredit_datasets", "hscredit_recent_jobs", "hscredit_skills", "hscredit_guide", "hscredit_flow_catalog", "hscredit_flow_operator", "hscredit_export_workbook"}
    assert {name for name, schema in by_name.items() if "reference" not in schema.get("required", [])} == common
    assert {"hscredit_submit_job", "hscredit_flow_run", "hscredit_flow_save", "hscredit_export_skill"} <= by_name.keys() - common
    instruction = assistant._instruction({}, workspace=True)
    assert all(name in instruction for name in ("hscredit_datasets", "hscredit_submit_job", "hscredit_flow_run", "hscredit_skills"))
    assert "本轮" in instruction and "同一版本" in instruction
