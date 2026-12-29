"""从助手预检真实平台配置，验证任务隔离和结果诊断。"""

import json
from unittest.mock import Mock

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hscredit.web import create_app
from hscredit.web.storage import write_json


@pytest.fixture
def platform(tmp_path, monkeypatch):
    token = "a" * 24
    with TestClient(create_app(tmp_path, token=token)) as client:
        client.headers["Authorization"] = "Bearer " + token
        workspace = client.app.state.workspace
        enqueue = Mock()
        monkeypatch.setattr(client.app.state.jobs, "enqueue", enqueue)
        frame = pd.DataFrame(
            {
                "评分": range(40),
                "FPD": [0, 0, 1, 0] * 10,
                "MOB1": [7, 8, None, 0] * 10,
                "放款时间": pd.date_range("2025-01-01", periods=40),
                "金额": [300, 400] * 20,
                "渠道": ["私有类别甲", "私有类别乙"] * 20,
            }
        )
        dataset = workspace.add_dataset(frame, "测试样本")
        binding = {"dataset_id": dataset["id"], "revision": 1}

        def call(name, *, error=False, **arguments):
            tool = {"name": "hscredit_" + name, "arguments": arguments}
            response = client.post("/api/assistant/chat", json={**binding, "tool": tool})
            assert response.status_code == 200
            event = next(item for item in map(json.loads, response.iter_lines()) if item["type"] == "tool_result")
            assert event["error"] is error, event
            return event["result"]

        yield call, workspace, enqueue, dataset["id"]


def test_model_preflight_reuses_platform_split_and_submits_only_on_request(platform):
    call, workspace, enqueue, identifier = platform
    workspace.replace_dataset(identifier, pd.DataFrame({"新版": [1, 2]}), expected_revision=1, processing={"description": "换版"})
    plan = call("plan_job", kind="model", features=["评分"], target="FPD", cv=3, threshold=0.4, scorecard=True, pdo=30)
    assert plan["预检"] == "通过，尚未提交"
    assert plan["数据版本"] == 1 and plan["标签分布"]["坏样本率"] == 0.25
    assert plan["留出测试集"]["样本数"] == 10
    assert plan["训练集"]["样本数"] == 30
    assert plan["训练集"]["坏样本数"] + plan["留出测试集"]["坏样本数"] == 10
    assert identifier not in json.dumps(plan)
    assert workspace.list("jobs") == []
    enqueue.assert_not_called()

    receipt = call("submit_job", **plan["提交参数"])
    enqueue.assert_called_once_with(receipt["job_id"])
    config = workspace.get("jobs", receipt["job_id"])["config"]
    assert config["dataset_id"] == identifier and config["dataset_revision"] == 1
    assert plan["提交参数"]["bins"] == config["max_n_bins"] == 5
    assert all(config[key] == value for key, value in plan["提交参数"].items() if key != "bins")
    assert call("jobs", kind="model", status="排队中")["任务列表"][0]["job_id"] == receipt["job_id"]


def test_report_preflight_checks_strict_overdue_and_dimensions(platform):
    call, workspace, enqueue, _ = platform
    request = {"kind": "third_party", "features": ["渠道"], "target": "MOB1", "dpd": 7, "date": "放款时间", "amount": "金额", "freq": "Q", "corr": True}
    plan = call("plan_job", **request)
    assert plan["标签分布"]["剔除样本"] == 10
    assert plan["标签分布"]["坏样本率"] == pytest.approx(10 / 30)
    assert plan["提交参数"] == {**request, "method": "quantile", "bins": 5}
    assert "私有" not in json.dumps(plan, ensure_ascii=False)
    receipt = call("submit_job", **plan["提交参数"])
    enqueue.assert_called_once_with(receipt["job_id"])
    config = workspace.get("jobs", receipt["job_id"])["config"]
    assert config["dpds"] == [7] and config["overdue_operator"] == ">"
    assert all(config[key] == request[key] for key in ("date", "amount", "freq", "corr"))
    summary = call("job", job_id=receipt["job_id"])
    assert summary["逾期字段"] == ["MOB1"] and summary["逾期阈值"] == [7] and summary["逾期比较符"] == ">"
    assert summary["前20个特征"] == ["渠道"]


def test_rejected_preflight_never_creates_jobs(platform):
    call, workspace, enqueue, _ = platform
    args = {"kind": "model", "features": ["评分"], "target": "FPD"}
    for extra in ({"positive_label": 4}, {"cv": 10}, {"threshold": 1}, {"pdo": 20}, {"features": ["FPD"]}, {"kind": "third_party", "amount": "渠道"}, {"kind": "third_party", "amount": "MOB1"}, {"dataset_id": "b" * 32}):
        result = call("plan_job", error=True, **{**args, **extra})
        assert result["提示"]
    assert workspace.list("jobs") == []
    enqueue.assert_not_called()


def test_job_directory_and_diagnosis_exclude_foreign_results_and_raw_messages(platform):
    call, workspace, _, identifier = platform
    config = {"kind": "model", "models": ["logistic"], "cv": 3, "target": {"标签": ["私有目标"]}}
    base = {"kind": "model", "dataset_id": identifier, "dataset_revision": 1, "status": "失败", "message": "私有日志 /secret，交叉验证折数", "config": config}
    overrides = [
        {},
        {"status": "成功"},
        {"dataset_id": "b" * 32},
        {"dataset_revision": 2},
        {"config": {**config, "test_dataset": {"id": "b" * 32}}},
        {"config": {**config, "evaluation_datasets": [{"id": "c" * 32}]}},
        {"config": {**config, "psi_dataset": {"id": "d" * 32}}},
        {"config": {**config, "dataset_revision": 2}},
    ]
    ids = []
    for index, changes in enumerate(overrides, 1):
        job_id = str(index) * 32
        ids.append(job_id)
        directory = workspace.path("jobs", job_id)
        directory.mkdir()
        write_json(directory / "metadata.json", {**base, "id": job_id, "created_at": f"2025-01-0{index}T12:00:00+00:00", **changes})
    table = [{"统计项": "AUC", "训练集": 0.9, "测试集": 0.73, "私有列": 2}, {"统计项": "私有指标", "训练集": 99}]
    result = {"tables": {"逻辑回归 / 评估指标": table}, "validation_scores": {"logistic": 0.8, "私有模型": 123}}
    write_json(workspace.path("jobs", ids[1]) / "result.json", result)
    listing = call("jobs", page_size=1, page=2)
    assert listing["匹配数"] == 2 and listing["任务列表"][0]["job_id"] == ids[0]
    assert call("jobs", kind="model", status="成功")["匹配数"] == 1
    assert call("jobs", kind="explore")["匹配数"] == 0
    for job_id in ids[2:]:
        assert "未找到" in call("job", error=True, job_id=job_id)["提示"]
    failure = call("job", job_id=ids[0])
    assert "减少交叉验证折数" in failure["排查建议"]
    success = call("job", job_id=ids[1])
    assert success["训练减测试"] == [{"模型": "逻辑回归", "统计项": "AUC", "差值": pytest.approx(0.17)}]
    assert success["验证AUC"] == {"逻辑回归": 0.8}
    assert success["选模依据"] == "训练集交叉验证 AUC"
    text = json.dumps([listing, failure, success], ensure_ascii=False)
    assert "私有" not in text and "/secret" not in text
    workspace.update("jobs", ids[1], config={**config, "use_holdout": False})
    repeated = call("job", job_id=ids[1])
    assert "训练减测试" not in repeated and "复用了训练样本" in repeated["评估口径"]
