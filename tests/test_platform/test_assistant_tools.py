"""验证助手的快照隔离、真实分箱统计和受限任务接口。"""

import json
import math
from unittest.mock import Mock

import pandas as pd
import pytest
from jsonschema import Draft202012Validator

from hscredit.web.assistant import _TurnTools, _WebBinding, _instruction, _workspace_definitions
from hscredit.web.assistant_tools import AssistantTools
from hscredit.web.storage import Workspace, write_json


@pytest.fixture
def tools(tmp_path):
    workspace = Workspace(tmp_path)
    frame = pd.DataFrame(
        {
            "评分": [1, 2, 3, 4, 5, 6, 7, 8] * 5,
            "渠道": ["原始类别甲", "原始类别乙"] * 20,
            "FPD": [1, 1, 1, 0, 1, 0, 0, 0] * 5,
            "MOB1": [8, 10, 7, 30, 0, None, 0, 0] * 5,
            "逾期记录": [0, 1, 0, 0] * 10,
            "时间": pd.date_range("2025-01-01", periods=40),
        }
    )
    defaults = {"default_overdue": ["逾期记录"], "dictionary": [{"field": "渠道", "name": "业务入口"}]}
    ds = workspace.add_dataset(frame, "测试样本", defaults=defaults)
    return AssistantTools(workspace, ds["id"], ds["revision"], Mock())


def test_definitions_are_valid_and_detached():
    definitions = AssistantTools.definitions()
    assert {item["name"] for item in definitions} == {"hscredit_fields", "hscredit_target", "hscredit_binning", "hscredit_plan_job", "hscredit_submit_job", "hscredit_jobs", "hscredit_job"}
    for item in definitions:
        Draft202012Validator.check_schema(item["inputSchema"])
        assert item["inputSchema"]["additionalProperties"] is False
    definitions[0]["inputSchema"]["additionalProperties"] = True
    assert AssistantTools.definitions()[0]["inputSchema"]["additionalProperties"] is False


def test_field_search_never_loads_rows_or_examples(tools, monkeypatch):
    monkeypatch.setattr(tools.workspace, "read_snapshot_columns", lambda *_: pytest.fail("字段目录不应读取原始数据"))
    result = tools.call("hscredit_fields", {"page_size": 2, "page": 2})
    assert result["匹配数"] == result["字段数"] == 6
    assert [row["字段"] for row in result["字段列表"]] == ["FPD", "MOB1"]
    assert all(row["用途"] == "仅作标签" for row in result["字段列表"])
    result = tools.call("hscredit_fields", {"query": "业务"})
    assert result["匹配数"] == 1
    row = result["字段列表"][0]
    assert (row["字段"], row["类型"], row["唯一值数"]) == ("渠道", "类别", 2)
    assert "原始类别" not in json.dumps(result, ensure_ascii=False)
    assert tools.call("hscredit_fields", {"query": "fpd"})["匹配数"] == 1


def test_workspace_describes_feature_and_label_constraints_before_calling():
    catalog = {tool["name"]: tool for tool in _workspace_definitions()}
    profile = catalog["hscredit_profile"]["inputSchema"]["properties"]
    assert "仅作标签" in profile["features"]["description"]
    assert "positive_label" in catalog["hscredit_target"]["description"]
    instruction = _instruction({}, workspace=True)
    assert "仅作标签" in instruction and "positive_label" in instruction


def test_profile_rejects_label_features_with_actionable_feedback(tools, monkeypatch):
    binding = _WebBinding(dataset_id=tools.dataset_id, revision=tools.revision)
    turn = _TurnTools(tools.workspace, binding, tools.submit_job)
    read = Mock(wraps=tools.workspace.read_snapshot_columns)
    monkeypatch.setattr(tools.workspace, "read_snapshot_columns", read)
    result = turn.execute("hscredit_profile", {"features": ["评分", "MOB1", "逾期记录"]})
    assert result["error"]
    hint = result["result"]["提示"]
    assert "仅作标签" in hint and "MOB1" in hint and "逾期记录" in hint and "评分" not in hint
    read.assert_not_called()
    corrected = turn.execute("hscredit_profile", {"features": ["评分"]})
    assert not corrected["error"] and corrected["result"]["指定字段检查"][0]["字段"] == "评分"


@pytest.mark.parametrize("extra", [{}, {"positive_label": "错误猜测"}])
def test_target_requires_confirmed_positive_without_disclosing_values(tools, extra):
    binding = _WebBinding(dataset_id=tools.dataset_id, revision=tools.revision)
    turn = _TurnTools(tools.workspace, binding, tools.submit_job)
    result = turn.execute("hscredit_target", {"target": "渠道", **extra})
    assert result["error"]
    hint = result["result"]["提示"]
    assert "确认" in hint and "positive_label" in hint
    assert "错误猜测" not in hint and "原始类别" not in hint
    confirmed = turn.execute("hscredit_target", {"target": "渠道", "positive_label": "原始类别乙"})
    assert not confirmed["error"] and confirmed["result"]["坏样本"] == 20
    assert "原始类别" not in json.dumps(confirmed, ensure_ascii=False)


def test_counts_and_bins_use_only_pinned_columns(tools, monkeypatch):
    workspace = tools.workspace
    new = pd.DataFrame({"评分": [0, 1], "FPD": [1, 0]})
    workspace.replace_dataset(tools.dataset_id, new, expected_revision=1, processing={"description": "改版"})
    reader = Mock(wraps=workspace.read_snapshot_columns)
    monkeypatch.setattr(workspace, "read_snapshot_columns", reader)
    counts = tools.call("hscredit_target", {"target": "MOB1", "dpd": 7})
    assert counts == {"标签": "MOB1_7+", "有效样本": 35, "剔除样本": 5, "好样本": 20, "坏样本": 15, "坏样本率": pytest.approx(15 / 35)}
    assert tools.call("hscredit_target", {"target": "逾期记录", "positive_label": 0})["坏样本"] == 30
    result = tools.call("hscredit_binning", {"target": "FPD", "feature": "评分", "bins": 2, "method": "uniform"})
    rows = result["分箱统计"]
    assert [row["样本总数"] for row in rows] == [20, 20]
    assert [row["坏样本数"] for row in rows] == [15, 5]
    assert [row["坏样本率"] for row in rows] == [0.75, 0.25]
    assert [row["分档WOE值"] for row in rows] == pytest.approx([math.log(3), -math.log(3)])
    assert result["指标IV值"] == pytest.approx((0.75 - 0.25) * math.log(3) * 2)
    assert [(args[0]["revision"], args[1]) for args, _ in reader.call_args_list] == [(1, ["MOB1"]), (1, ["逾期记录"]), (1, ["FPD", "评分"])]


def test_categorical_bins_hide_sample_values(tools):
    result = tools.call("hscredit_binning", {"target": "FPD", "feature": "渠道"})
    assert result["字段含义"] == {"渠道": "业务入口"}
    assert "原始类别" not in json.dumps(result, ensure_ascii=False, allow_nan=False)
    assert sum(row["样本总数"] for row in result["分箱统计"]) == 40


@pytest.mark.parametrize(
    "name,args",
    [
        ("unknown", {}),
        ("hscredit_fields", {"page": False}),
        ("hscredit_fields", {"page_size": 51}),
        ("hscredit_fields", {"query": {"path": "."}}),
        ("hscredit_job", {"job_id": "../metadata.json"}),
        ("hscredit_target", {"target": "FPD", "dpd": 7, "positive_label": 0}),
        ("hscredit_target", {"target": "FPD", "positive_label": float("nan")}),
        ("hscredit_binning", {"target": "FPD", "feature": "MOB1"}),
        ("hscredit_binning", {"target": "FPD", "feature": "评分", "bins": 21}),
        ("hscredit_binning", {"target": "FPD", "feature": "评分", "method": "genetic"}),
    ],
)
def test_invalid_arguments_never_read_data(tools, name, args, monkeypatch):
    monkeypatch.setattr(tools.workspace, "read_snapshot_columns", lambda *_: pytest.fail("校验失败时不应读取原始数据"))
    with pytest.raises(ValueError):
        tools.call(name, args)


@pytest.mark.parametrize(
    "extra",
    [
        {"kind": "flow"},
        {"kind": "explore", "models": ["logistic"]},
        {"features": []},
        {"features": ["不存在"]},
        {"features": ["评分", "评分"]},
        {"features": ["时间"]},
        {"features": ["FPD"]},
        {"features": ["逾期记录"]},
        {"features": ["MOB1"]},
        {"target": {"标签": {"field": "渠道"}}},
        {"dataset_id": "0" * 32},
        {"dataset_revision": 2},
        {"test_dataset": {"id": "0" * 32}},
        {"include_target_features": True},
        {"model_params": {"logistic": {"model_path": "../model"}}},
        {"library_params": {"selector": {"code": "print(1)"}}},
        {"models": ["tabpfn"]},
        {"models": ["logistic"] * 2},
        {"selector_threshold": 0.1},
        {"test_size": float("nan")},
    ],
)
def test_submission_rejects_overrides_and_leakage(tools, extra):
    with pytest.raises(ValueError):
        tools.call("hscredit_submit_job", {"kind": "model", "target": "FPD", "features": ["评分"], **extra})
    tools.submit_job.assert_not_called()


@pytest.mark.parametrize(
    "args,expected",
    [
        ({"kind": "model"}, {"model_mode": "experiment", "models": ["logistic"], "target": "FPD"}),
        ({"kind": "model", "models": ["logistic", "scorecard"]}, {"model_mode": "compare", "models": ["logistic", "scorecard"]}),
        ({"kind": "strategy", "features": ["评分", "渠道"]}, {"strategy_mode": "pair"}),
        ({"kind": "explore", "positive_label": 0}, {"targets": ["FPD"], "positive_labels": {"FPD": 0}}),
        ({"kind": "third_party", "target": "MOB1", "dpd": 7}, {"label_mode": "overdue", "overdue": ["MOB1"], "dpds": [7]}),
    ],
)
def test_submission_uses_pinned_platform_job(tools, args, expected):
    from hscredit.web.server import JobRequest

    tools.submit_job.return_value = {"id": "c" * 32, "kind": args["kind"], "status": "排队中", "progress": 0, "message": "私有日志"}
    receipt = tools.call("hscredit_submit_job", {"target": "FPD", "features": ["评分"], **args})
    payload = tools.submit_job.call_args.args[0]
    assert payload["dataset_id"] == tools.dataset_id and payload["dataset_revision"] == 1
    assert payload["workflow"] is True
    request = JobRequest(**payload)
    assert all(getattr(request, key) == value for key, value in expected.items())
    assert receipt["job_id"] == "c" * 32 and receipt["状态"] == "排队中"
    assert "私有日志" not in json.dumps(receipt, ensure_ascii=False)


def test_job_summary_excludes_foreign_jobs_and_details(tools):
    workspace = tools.workspace
    job_id = "a" * 32
    directory = workspace.path("jobs", job_id)
    directory.mkdir()
    config = {"kind": "model", "models": ["logistic"]}
    metadata = {
        "id": job_id,
        "kind": "model",
        "dataset_id": tools.dataset_id,
        "dataset_revision": 1,
        "status": "成功",
        "progress": 100,
        "message": "私有日志",
        "artifacts": ["model.joblib", "report.xlsx", "../secret.xlsx", "predictions.csv"],
        "config": config,
    }
    write_json(directory / "metadata.json", metadata)
    table = [{"统计项": "AUC", "训练集": 0.85, "测试集": 0.81, "其他": "私有数据"}, {"统计项": "私有统计", "训练集": 42}]
    write_json(directory / "result.json", {"tables": {"逻辑回归 / 评估指标": table, "明细": [{"私有样本": 42}]}})
    result = tools.call("hscredit_job", {"job_id": job_id})
    assert result["制品"] == ["model.joblib", "report.xlsx"]
    assert result["评估指标"] == [{"模型": "逻辑回归", "统计项": "AUC", "训练集": 0.85, "测试集": 0.81}]
    assert "私有" not in json.dumps(result, ensure_ascii=False, allow_nan=False)
    for changes in ({"dataset_id": "b" * 32}, {"dataset_revision": 2}, {"config": {**config, "test_dataset": {"id": "f" * 32}}}):
        write_json(directory / "metadata.json", {**metadata, **changes})
        with pytest.raises(ValueError, match="未找到"):
            tools.call("hscredit_job", {"job_id": job_id})
