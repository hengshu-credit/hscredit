"""校验助手对工作台现有建模、报告、无标签探索和技能指南能力的映射。"""

import json
from unittest.mock import Mock

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hscredit.web import create_app
from hscredit.web.assistant_guide import AssistantGuide
from hscredit.web.assistant_skill_sources import SKILL_NAMES


@pytest.fixture
def tools(tmp_path, monkeypatch):
    with TestClient(create_app(tmp_path)) as client:
        workspace = client.app.state.workspace
        enqueue = Mock()
        monkeypatch.setattr(client.app.state.jobs, "enqueue", enqueue)
        frame = pd.DataFrame({"评分": range(80), "分组编号": [i // 2 for i in range(80)], "FPD": [0, 1] * 40, "MOB1": [None, 0, 3, 7, 8] * 16, "放款时间": pd.date_range("2025-01-01", periods=80)})
        dataset = workspace.add_dataset(frame, "测试样本")

        def invoke(action, **arguments):
            binding = {"dataset_id": dataset["id"], "revision": 1}
            response = client.post("/api/assistant/chat", json={**binding, "tool": {"name": "hscredit_" + action, "arguments": arguments}})
            response.raise_for_status()
            receipt = next(item for item in map(json.loads, response.iter_lines()) if item["type"] == "tool_result")
            if receipt["error"]:
                raise ValueError(receipt["result"]["提示"])
            return receipt["result"]

        yield invoke, workspace, enqueue, dataset


def test_grouped_training_and_report_controls_reach_platform(tools):
    invoke, workspace, enqueue, _ = tools
    base = {"target": "FPD", "features": ["评分"]}
    model = {"models": ["svm"], "sample_key": "分组编号", "selector": "iv_batch", "selector_threshold": 0}
    report = {"pictures": [], "dropna": True, "margins": False, "long_format": True}
    for kind, options in (("model", model), ("third_party", report)):
        plan = invoke("plan_job", kind=kind, **base, **options)
        if kind == "model":
            for group in ("训练集", "留出测试集"):
                assert plan[group]["样本数"] == plan[group]["坏样本数"] * 2
        assert all(plan["提交参数"][key] == value for key, value in options.items())
        receipt = invoke("submit_job", **plan["提交参数"])
        enqueue.assert_called_with(receipt["job_id"])
        config = workspace.get("jobs", receipt["job_id"])["config"]
        assert all(config[key] == value for key, value in options.items())
        summary = invoke("job", job_id=receipt["job_id"])
        if kind == "model":
            assert summary["训练参数"]["sample_key"] == "分组编号"
        else:
            assert all(summary["报告参数"][key] == value for key, value in report.items())


def test_exploration_can_omit_target_in_job_and_canvas(tools):
    invoke, workspace, _, _ = tools
    features = ["评分", "放款时间"]
    plan = invoke("plan_job", kind="explore", features=features)
    assert "标签分布" not in plan and plan["样本数"] == 80
    assert plan["提交参数"] == {"kind": "explore", "features": features}
    queued = invoke("submit_job", **plan["提交参数"])
    assert workspace.get("jobs", queued["job_id"])["config"]["targets"] == []
    template = invoke("flow_template", kind="exploration", features=features)
    assert all(node["op"] != "label_definition" for node in template["graph"]["nodes"])
    assert invoke("flow_validate", graph=template["graph"])["校验"] == "通过"


def test_report_plans_all_overdue_thresholds_in_order(tools):
    invoke, workspace, _, _ = tools
    options = {"kind": "third_party", "features": ["评分"], "target": "MOB1", "dpds": [7, 3, 0], "long_format": True}
    plan = invoke("plan_job", **options)
    assert [(item["有效样本"], item["坏样本"]) for item in plan["标签分布"]] == [(64, 16), (64, 32), (64, 48)]
    assert "positive_label" not in plan["提交参数"]
    queued = invoke("submit_job", **plan["提交参数"])
    config = workspace.get("jobs", queued["job_id"])["config"]
    assert config["dpds"] == [7, 3, 0] and config["overdue_operator"] == ">"
    info = invoke("job", job_id=queued["job_id"])
    assert info["逾期阈值"] == [7, 3, 0]
    assert info["字段概况标签"] == plan["标签分布"][0]["标签"]


def test_optional_target_and_extra_controls_keep_task_boundaries(tools):
    invoke, workspace, enqueue, _ = tools
    base = {"features": ["评分"]}
    for extra in (
        {"kind": "model"},
        {"kind": "third_party"},
        {"kind": "strategy"},
        {"kind": "explore", "dpd": 7},
        {"kind": "explore", "positive_label": 1},
        {"kind": "model", "target": "FPD", "sample_key": "FPD"},
        {"kind": "model", "target": "FPD", "sample_key": "评分"},
        {"kind": "model", "target": "FPD", "selector": "iv_batch", "cv": 3},
        {"kind": "model", "target": "FPD", "selector": "iv_batch", "models": ["svm", "logistic"]},
        {"kind": "model", "target": "FPD", "pictures": []},
        {"kind": "third_party", "target": "FPD", "pictures": ["../"]},
        {"kind": "third_party", "target": "FPD", "sample_key": "分组编号"},
        {"kind": "third_party", "target": "MOB1", "dpds": [7, 7]},
        {"kind": "third_party", "target": "MOB1", "dpds": [7, 3], "dpd": 7},
        {"kind": "third_party", "target": "MOB1", "dpds": [7, 3], "positive_label": 1},
        {"kind": "model", "target": "MOB1", "dpds": [7, 3]},
    ):
        for action in ("plan_job", "submit_job"):
            with pytest.raises(ValueError):
                invoke(action, **base, **extra)
    for extra in ({"kind": "classification"}, {"kind": "feature_report"}, {"kind": "exploration", "dpd": 1}, {"kind": "exploration", "positive_label": 0}):
        with pytest.raises(ValueError):
            invoke("flow_template", **base, **extra)
    assert workspace.list("jobs") == []
    enqueue.assert_not_called()


def test_wide_workflow_preflight_keeps_all_explicit_fields(tools):
    from hscredit.web.assistant_tools import AssistantTools
    from hscredit.web.server import JobRequest

    _, workspace, _, _ = tools
    names = [f"指标{i}" for i in range(201)]
    frame = pd.DataFrame({key: range(80) for key in names}).assign(FPD=[0, 1] * 40)
    meta = workspace.add_dataset(frame, "宽表")
    assistant = AssistantTools(workspace, meta["id"], 1, Mock(), plan_job=lambda payload: {"config": JobRequest(**payload).dict()})
    for kind in ("third_party", "model"):
        plan = assistant.call("hscredit_plan_job", {"kind": kind, "target": "FPD", "features": names})
        assert plan["特征数"] == len(names)
        assert plan["提交参数"]["features"] == names


@pytest.mark.parametrize("name", [*SKILL_NAMES, "hsflow", "hsguide"])
def test_guide_finds_each_builtin_skill_by_command(name):
    item = AssistantGuide.call("hscredit_guide", {"query": "/" + name})
    assert item["主题"]
    if name == "hsexcel":
        assert "工作表" in item["主题"][0]["怎么做"][0]
        assert "ExcelWriter" in item["主题"][0]["Python接口"]
