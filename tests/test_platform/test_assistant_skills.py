"""内置 Skills 仅处理当前快照，且只向助手返回聚合统计。"""

import json

import pandas as pd
import pytest
from jsonschema import Draft202012Validator

from hscredit.web.assistant_skills import AssistantSkills
from hscredit.web.assistant_skill_sources import SKILL_NAMES, get_skill_sources
from hscredit.web.storage import Workspace


@pytest.fixture
def skills(tmp_path):
    ws = Workspace(tmp_path)
    data = pd.DataFrame(
        {
            "评分": [1, 2, 3, 4, 5, 6, 7, 8] * 5,
            "缺失": [1, None, None, None, None, None, None, None] * 5,
            "FPD": [1, 1, 0, 1, 0, 0, 0, 0] * 5,
            "MOB1": [8, 10, 7, 30, 0, 0, None, 0] * 5,
            "客户": ["不要输出明细"] * 40,
        }
    )
    ds = ws.add_dataset(data, "样本")
    return AssistantSkills(ws, ds["id"], ds["revision"])


def run(skills, skill, operation, features=None, target="FPD", **kwargs):
    args = dict(skill=skill, operation=operation, features=features or ["评分"], target=target, **kwargs)
    result = skills.call("hscredit_run_skill", args)
    encoded = json.dumps(result, ensure_ascii=False, allow_nan=False)
    assert "不要输出明细" not in encoded and "manifest" not in encoded
    return result


def test_discovery_is_an_allowlist(skills):
    definitions = AssistantSkills.definitions()
    assert [item["name"] for item in definitions] == ["hscredit_skills", "hscredit_run_skill"]
    for tool in definitions:
        Draft202012Validator.check_schema(tool["inputSchema"])
        assert not tool["inputSchema"]["additionalProperties"]
    expected = {
        "hscredit": ("capabilities", "hscredit_skills"),
        "hsbin": ("feature_bin_stats", "hscredit_run_skill"),
        "hsrule": ("rule_report", "hscredit_run_skill"),
        "hsselect": ("selector_fit", "hscredit_run_skill"),
        "hsmodel": ("model_fit", "hscredit_plan_job"),
        "hsreport": ("auto_feature_analysis", "hscredit_plan_job"),
        "hsviz": ("plot", "hscredit_export_skill"),
        "hsexcel": ("workbook", "hscredit_export_workbook"),
        "hswriter": ("公众号写作", "hscredit_skills"),
    }
    assert {item["name"] for item in skills.catalog()} == set(SKILL_NAMES) == set(expected)
    assert {item["技能名"]: (item["操作"], item["Web工具"]) for item in skills.call("hscredit_skills", {})["技能"]} == expected
    guide = skills.call("hscredit_skills", {"skill": "hsexcel"})["技能"][0]["调用说明"]
    assert all(key in guide for key in ("catalog_fields", "sheet_name", "dataframe_to_excel", "hscredit_export_skill"))
    assert set(definitions[1]["inputSchema"]["properties"]["skill"]["enum"]) == {"hsbin", "hsrule", "hsselect"}
    definitions[1]["inputSchema"]["properties"]["operator"]["enum"].append("or")
    with pytest.raises(ValueError):
        run(skills, "hsrule", "rule_report", operator="or", threshold=0)


def test_writer_uses_the_installed_guidance_without_dataset_or_execution():
    from hscredit.web.assistant import _TurnTools, _WebBinding, _skills

    for graph, bound in [(False, False), (True, True), (False, True)]:
        catalog = _skills(graph, bound)
        (writer,) = [item for item in catalog if item["name"] == "hswriter"]
        if graph or not bound:
            assert not {"hsbin", "hsmodel", "hsexcel"}.intersection(item["name"] for item in catalog)
    tools = _TurnTools(None, _WebBinding(), None)
    result = tools.execute("hscredit_skills", {"skill": "hswriter"})
    assert not result["error"]
    guide = result["result"]["技能"][0]["调用说明"]
    assert writer["guide"] == guide
    assert get_skill_sources()["hswriter"]["operations"] in guide
    assert "references/operations.md" not in guide
    assert tools.execute("hscredit_run_skill", {"skill": "hswriter"})["error"]
    with pytest.raises(ValueError):
        AssistantSkills(None, None, None).call("hscredit_run_skill", {"skill": "hswriter", "operation": "rule_report"})


def test_skill_catalog_without_snapshot_uses_packaged_sources():
    directory = AssistantSkills(None, None, None)
    for name, source in get_skill_sources().items():
        (item,) = directory.call("hscredit_skills", {"skill": name})["技能"]
        assert item["Web工具"] in item["调用说明"] and item["操作"] in item["调用说明"]
        assert "scripts/run.py" not in item["调用说明"]
        for section, key in [("manual", "body"), ("operations", "operations")]:
            result = directory.call("hscredit_skills", {"skill": name, "section": section})
            assert result["参考资料"] == source[key]
    for args in [{"section": "manual"}, {"skill": "../hscredit"}, {"skill": "hsmodel", "path": "test"}, {"section": "run"}]:
        with pytest.raises(ValueError):
            directory.call("hscredit_skills", args)


def test_rule_uses_pinned_projection_and_does_not_publish_files(skills, monkeypatch, tmp_path):
    ws = skills.workspace
    updated = ws.read_dataset(skills.dataset_id).assign(评分=100)
    ws.replace_dataset(skills.dataset_id, updated, expected_revision=1, processing={"description": "更新测试数据"})
    projected = []
    read = ws.read_snapshot_columns

    def capture(metadata, columns):
        projected.append((metadata["id"], metadata["revision"], columns))
        return read(metadata, columns)

    monkeypatch.setattr(ws, "read_snapshot_columns", capture)
    before = set(tmp_path.rglob("*"))
    result = run(skills, "hsrule", "rule_report", operator="<=", threshold=4)
    assert projected == [(skills.dataset_id, 1, ["评分", "FPD"])]
    assert set(tmp_path.rglob("*")) == before
    hit, miss = result["规则效果"]
    assert hit["样本总数"] == 20 and hit["坏样本数"] == 15
    assert hit["坏样本率"] == pytest.approx(15 / 20)
    assert miss["样本总数"] == 20 and miss["坏样本数"] == 0
    assert run(skills, "hsrule", "rule_report", operator=">", threshold=0)["规则效果"][0]["风险拒绝比"] is None


def test_bins_use_overdue_rule_and_ignore_only_missing_targets(skills):
    result = run(skills, "hsbin", "feature_bin_stats", target="MOB1", dpd=7, bins=2, method="uniform")
    rows = result["分箱统计"]
    assert result["有效样本数"] == sum(r["样本总数"] for r in rows) == 35
    assert sum(r["坏样本数"] for r in rows) == 15
    assert rows[0]["坏样本率"] == pytest.approx(15 / 20)


def test_skill_reports_use_only_projected_dictionary_names(skills):
    entries = [
        {"field": "评分", "name": "申请评分", "description": "不要输出明细"},
        {"field": "FPD", "name": "首期表现"},
        {"field": "MOB1", "name": "未选用"},
    ]
    skills.workspace.save_dictionary(skills.dataset_id, entries, expected_revision=1, expected_dictionary_revision=0)
    for result in (
        run(skills, "hsbin", "feature_bin_stats"),
        run(skills, "hsrule", "rule_report", operator=">", threshold=2),
        run(skills, "hsselect", "selector_fit", selector="NullSelector"),
    ):
        assert result["字段含义"] == {"评分": "申请评分", "FPD": "首期表现"}


def test_column_names_are_never_part_of_executable_rule_text(skills):
    column = "评分 + 1"
    frame = pd.DataFrame({column: [0, 1, 2, 3], "评分": [9, 9, 9, 9], "FPD": [0, 1, 0, 1]})
    ds = skills.workspace.add_dataset(frame, "带特殊字符的字段")
    bound = AssistantSkills(skills.workspace, ds["id"], 1)
    result = run(bound, "hsrule", "rule_report", [column], operator=">", threshold=1)
    assert result["规则效果"][0]["样本总数"] == 2
    assert result["规则效果"][0]["坏样本数"] == 1


def test_skill_does_not_echo_raw_values_or_library_exceptions(skills, monkeypatch):
    result = run(skills, "hsselect", "selector_fit", ["客户"], selector="NullSelector")
    assert result["入选特征"] == ["客户"]

    def broken(*args):
        raise ValueError("包含客户明细的库错误")

    monkeypatch.setattr("hscredit.web.assistant_skills._execute", broken)
    with pytest.raises(ValueError, match="技能计算失败") as caught:
        run(skills, "hsbin", "feature_bin_stats")
    assert "客户明细" not in str(caught.value)


@pytest.mark.parametrize("selector", ["IVSelector", "KSSelector", "NullSelector"])
def test_selectors_only_return_field_decisions(skills, selector):
    result = run(skills, "hsselect", "selector_fit", ["评分", "缺失"], selector=selector, threshold=0.7)
    assert len(result["筛选明细"]) == 2
    if selector == "NullSelector":
        assert result["入选特征"] == ["评分"]
        assert result["筛选明细"][1]["指标值"] == pytest.approx(35 / 40)


@pytest.mark.parametrize(
    "changes",
    [
        {"inputs": {"kind": "file", "path": "/etc/passwd"}},
        {"output": {"directory": "."}},
        {"selector_params": {"component": "任意组件"}},
        {"skill": "hsmodel"},
        {"operation": "rule_flow_report"},
        {"operator": "== 0 or 1 =="},
        {"operator": "<", "threshold": "0 or 1"},
        {"threshold": True},
        {"threshold": float("nan")},
        {"dpd": float("inf")},
        {"features": ["FPD"]},
        {"features": ["MOB1"]},
        {"features": ["评分", "缺失"]},
        {"features": ["不存在"]},
        {"features": ["客户"]},
        {"target": "MOB1"},
        {"target": {"input": "任意对象"}},
        {"method": "tree"},
        {"skill": "hsselect", "operation": "selector_fit", "selector": "RegexSelector"},
    ],
)
def test_invalid_arguments_are_never_forwarded(skills, changes):
    args = dict(skill="hsrule", operation="rule_report", features=["评分"], target="FPD", operator="<", threshold=4)
    with pytest.raises(ValueError):
        skills.call("hscredit_run_skill", {**args, **changes})


@pytest.mark.parametrize("options", [{"selector": "RegexSelector"}, {"selector": {"component": "NullSelector"}}, {"threshold": 1.1}])
def test_selector_and_threshold_options_are_limited(skills, options):
    with pytest.raises(ValueError):
        run(skills, "hsselect", "selector_fit", **options)


def test_unknown_invocation_rejected(skills):
    with pytest.raises(ValueError):
        skills.call("execute_skill", {})
    with pytest.raises(ValueError):
        skills.call("hscredit_skills", {"inputs": {}})


@pytest.mark.parametrize("revision", [None, 0, True, 2])
def test_revision_must_exist_and_is_never_inferred(skills, revision):
    unavailable = AssistantSkills(skills.workspace, skills.dataset_id, revision)
    with pytest.raises(ValueError):
        run(unavailable, "hsbin", "feature_bin_stats")
