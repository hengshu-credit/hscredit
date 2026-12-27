"""验证 AI 与画布编辑器共享的草稿、拓扑、运行回执和数据边界。"""

import json
import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from hscredit.web import create_app
from hscredit.web.assistant_flow import AssistantFlows, _safe_metrics
from hscredit.web.assistant_flow_templates import RECIPES
from hscredit.web.graph_datasets import karate_dataset


@pytest.fixture(scope="module")
def canvas(tmp_path_factory):
    rng = np.random.default_rng(25)
    x = rng.normal(size=160)
    frame = pd.DataFrame({"评分": x, "FPD": (x + rng.normal(size=160) > 0).astype(int), "金额": rng.normal(1000, 10, 160), "MOB1": np.arange(160) % 15})
    with TestClient(create_app(tmp_path_factory.mktemp("canvas"))) as client:
        ws = client.app.state.workspace
        ds = ws.add_dataset(frame, "开发样本")
        another = ws.add_dataset(frame, "另一数据集")
        graph = ws.add_graph_dataset(karate_dataset(), "图数据")

        def invoke(action, args, dataset=ds, *, fails=False):
            payload = {"dataset_id": dataset["id"], "revision": 1, "tool": {"name": "hscredit_flow_" + action, "arguments": args}}
            response = client.post("/api/assistant/chat", json=payload)
            assert response.status_code == 200, response.text
            events = [json.loads(line) for line in response.iter_lines()]
            assert [event["type"] for event in events] == ["tool_start", "tool_result", "done"]
            assert events[1]["error"] is fails, events[1]
            return events[1]["result"]

        yield client, invoke, ds, another, graph, frame


def recipe(kind):
    return {"kind": kind, "target": "金额" if kind == "regression" else "FPD", "features": ["评分"]}


def test_discovery_and_native_skill(canvas):
    client = canvas[0]
    info = client.get("/api/assistant").json()
    assert "hsflow" in {skill["name"] for skill in info["skills"]}
    for tool in AssistantFlows.definitions():
        Draft202012Validator.check_schema(tool["inputSchema"])
        assert tool in info["tools"]


@pytest.mark.parametrize("kind", RECIPES)
def test_reusable_templates_validate_before_and_after_round_trip(canvas, kind):
    client, invoke, dataset, _, graph, _ = canvas
    binding = graph if kind == "graph" else dataset
    config = {"kind": "graph"} if kind == "graph" else recipe(kind)
    preview = invoke("template", config, binding)
    raw = preview["graph"]
    assert raw["version"] == 2 and raw["nodes"][0]["params"] == {}
    assert invoke("validate", {"graph": raw}, binding)["执行顺序"] == preview["执行顺序"]
    created = invoke("save", {"name": "模板-" + kind, "template": config}, binding)
    assert created["revision"] == 1 and created["job_id"] is None
    stored = client.get("/api/flows/" + created["flow_id"]).json()
    assert stored["hint"] == {"id": binding["id"], "revision": 1}
    nodes = stored["graph"]["nodes"]
    assert nodes[0]["params"] == {"dataset_id": binding["id"], "revision": 1}
    assert len({(node["x"], node["y"]) for node in nodes}) == len(nodes)
    assert invoke("get", {"flow_id": created["flow_id"]}, binding)["graph"]["edges"] == raw["edges"]
    validation = client.post("/api/flow/preview", json={"dataset_id": binding["id"], "dataset_revision": 1, "flow_graph": stored["graph"]})
    assert validation.status_code == 200 and not validation.json()["error"]


def test_patch_copy_and_version_conflicts(canvas):
    client, invoke, ds, another, *_ = canvas
    created = invoke("save", {"name": "修改前", "template": recipe("classification")})
    binding = {"flow_id": created["flow_id"], "expected_revision": 1}
    edit = {**binding, "changes": {"model": {"params": {"C": 0.5}}}}
    fork = invoke("save", {**edit, "name": "副本"})
    assert fork["flow_id"] != created["flow_id"]
    assert invoke("get", binding)["名称"] == "修改前"
    assert invoke("list", {"query": "修改前"})["画布数"] == 1
    assert invoke("list", {"query": "修改前"}, another)["画布数"] == 0
    invoke("get", binding, another, fails=True)
    changed = invoke("save", {**edit, "name": "修改后", "replace": True})
    assert changed["revision"] == 2 and changed["flow_id"] == created["flow_id"]
    for action, arguments in (("run", binding), ("save", {**edit, "name": "覆盖", "replace": True})):
        assert "版本" in invoke(action, arguments, fails=True)["提示"]
    current = client.get("/api/flows/" + created["flow_id"]).json()
    model = next(n for n in current["graph"]["nodes"] if n["id"] == "model")
    assert model["params"]["params"]["C"] == 0.5
    assert current["revision"] == 2 and not current["job_id"]


def test_rewire_between_nodes_and_use_overdue_label(canvas):
    _, invoke, *_ = canvas
    template = {"kind": "classification", "features": ["评分"], "target": "MOB1", "dpd": 7}
    graph = invoke("template", template)["graph"]
    label = next(n for n in graph["nodes"] if n["op"] == "label_definition")
    assert label["params"]["overdue_operator"] == ">" and label["params"]["dpds"] == [7]
    result = invoke(
        "validate",
        {
            "template": template,
            "remove_edges": [{"source": "split", "source_port": "@samples", "target": "model"}],
            "add_nodes": [{"id": "filter", "op": "IVSelector", "params": {"options": {"threshold": 0.01}}}],
            "add_edges": [{"source": "split", "source_port": "@samples", "target": "filter"}, {"source": "filter", "target": "model"}],
        },
    )
    order = [s["节点"] for s in result["执行顺序"]]
    assert order.index("split") < order.index("filter") < order.index("model")


@pytest.mark.parametrize(
    "change",
    [
        {"changes": {"source": {"dataset_id": "a" * 32}}},
        {"changes": {"source": {"revision": 2}}},
        {"changes": {"source": {"acquisition": {"sql": "select 1"}}}},
        {"changes": {"model": {"params": {"C": -1}}}},
        {"changes": {"label": {"target_code": "print(0)"}}},
        {"changes": {"unknown": {}}},
        {"add_nodes": [{"id": "code", "op": "custom_source", "params": {"code": "print(0)"}}]},
        {"add_edges": [{"source": "label", "target": "model", "source_port": "data"}]},
        {"remove_nodes": ["source"]},
        {"remove_edges": [{"source": "split", "target": "model", "source_port": "错误"}]},
        {"replace": True},
        {"expected_revision": 2},
    ],
)
def test_invalid_graph_never_saved(canvas, change):
    _, invoke, *_ = canvas
    invoke("save", {"template": recipe("classification"), "name": "不应保存", **change}, fails=True)
    assert not invoke("list", {"query": "不应保存"})["画布"]


def test_flow_result_includes_metrics_not_records():
    tables = {
        "n4 / 模型性能": [{"统计项": "AUC", "训练": 0.9, "测试": 0.8}],
        "n5 / 评估集 / 组合命中": [{"分箱": "命中", "样本总数": 12, "客户": "保密"}],
        "n6 / 字段概况": [{"特征名": "评分", "IV": 0.04, "示例": "保密"}],
        "n7 / 难样本": [{"样本数": 1, "客户": "保密"}],
        "n8 / 评分分布": [{"样本总数": 100}],
    }
    rows = _safe_metrics(tables, {"评分"})
    assert len(rows) == 3 and rows[0]["测试"] == 0.8 and rows[1]["分箱"] == "命中" and rows[2]["特征名"] == "评分"
    assert "保密" not in str(rows)


def test_run_creates_real_versioned_job_and_report(canvas):
    client, invoke, ds, another, _, frame = canvas
    flow = invoke("save", {"name": "可执行模型", "template": recipe("classification")})
    binding = {"flow_id": flow["flow_id"], "expected_revision": flow["revision"]}
    invoke("run", binding, another, fails=True)
    job = invoke("run", binding)
    assert job["revision"] == 2 and job["状态"] == "排队中"
    invoke("run", binding, fails=True)
    query = {"job_id": job["job_id"]}
    invoke("result", query, another, fails=True)
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        result = invoke("result", query)
        if result["状态"] in {"成功", "失败"}:
            break
        time.sleep(0.2)
    assert result["状态"] == "成功", result
    assert sum(row["节点"] == "split" for row in result["产出节点"]) == 1
    assert {"xlsx", "joblib", "csv", "py"} <= {name.rsplit(".", 1)[-1] for name in result["制品"]}
    assert {"AUC", "KS"} <= {row["统计项"] for row in result["汇总指标"]}
    directory = client.app.state.workspace.path("jobs", job["job_id"])
    prediction = pd.read_csv(directory / next(f for f in result["制品"] if f.endswith(".csv")))
    assert len(prediction) == len(frame) // 4
    assert prediction["真实标签"].tolist() == frame.loc[prediction["原始行号"], "FPD"].tolist()
    bad = prediction.loc[prediction["真实标签"] == 1, "正类概率"].to_numpy()
    good = prediction.loc[prediction["真实标签"] == 0, "正类概率"].to_numpy()
    differences = bad[:, None] - good
    auc = ((differences > 0).sum() + (differences == 0).sum() / 2) / differences.size
    receipt = next(row["评估集"] for row in result["汇总指标"] if row["统计项"] == "AUC")
    assert receipt == pytest.approx(auc, abs=1e-8)
    assert invoke("get", {"flow_id": flow["flow_id"]})["job_id"] == job["job_id"]
