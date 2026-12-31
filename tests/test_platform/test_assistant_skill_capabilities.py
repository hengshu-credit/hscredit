"""从工作台工具入口核对多字段分析、组合规则及图表制品。"""

import json
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from jsonschema import Draft202012Validator
from PIL import Image

from hscredit.web.assistant import _TurnTools, _WebBinding, _workspace_definitions
from hscredit.web.assistant_exports import PLOT_NAMES
from hscredit.web.assistant_skills import AssistantSkills
from hscredit.web.storage import Workspace


@pytest.fixture
def sample(tmp_path):
    frame = pd.DataFrame(
        {
            "评分": [i / 100 for i in range(100)] + [None],
            "第二分": [i % 5 for i in range(101)],
            "类别": ["私密地区一", "私密地区二"] * 50 + [None],
            "字段 + 1": [i % 3 for i in range(101)],
            "自定义结果": ["逾期", "正常"] * 50 + [None],
            "FPD": [1, 0] * 50 + [1],
            "MOB1": [7, 8] * 50 + [None],
        }
    )
    ws = Workspace(tmp_path / "工作区")
    ds = ws.add_dataset(frame, "样本")
    return frame, AssistantSkills(ws, ds["id"], 1)


def _run(skills, **params):
    schema = skills.definitions()[1]["inputSchema"]
    Draft202012Validator(schema).validate(params)
    result = skills.call("hscredit_run_skill", params)
    assert "私密地区" not in json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result


def test_workbench_routes_all_eleven_skills_to_published_tools(sample):
    _, skills = sample
    directory = skills.call("hscredit_skills", {})
    entries = directory["技能"] + directory["工作台专用技能"]
    assert len(entries) == len({item["技能名"] for item in entries}) == 11
    tools = {item["name"] for item in _workspace_definitions()}
    for item in entries:
        detail = skills.call("hscredit_skills", {"skill": item["技能名"]})["技能"][0]
        assert detail["Web工具"] in tools and detail["Web工具"] in detail["调用说明"]
    assert "hscredit_export_skill" not in _TurnTools(skills.workspace, _WebBinding(), None).handlers


def test_multi_feature_bins_do_not_truncate_or_expose_category_values(sample):
    frame, skills = sample
    args = dict(skill="hsbin", operation="feature_bin_stats", features=["评分", "第二分", "类别"], target="FPD", positive_label=0, bins=20)
    first = _run(skills, **args)
    last = _run(skills, page=2, **args)
    assert first["还有更多"] and not last["还有更多"]
    tables = first["逐字段统计"] + last["逐字段统计"]
    assert [t["字段"] for t in tables] == args["features"]
    assert {row["分箱标签"] for row in tables[2]["分箱统计"]} == {"类别箱 0", "类别箱 1", "缺失"}
    assert len(tables[0]["分箱统计"]) == 21
    for table in tables:
        assert sum(row["样本总数"] for row in table["分箱统计"]) == len(frame)
        assert sum(row["坏样本数"] for row in table["分箱统计"]) == int(frame.FPD.eq(0).sum())
    with pytest.raises(ValueError, match="页码"):
        _run(skills, **args, page=3)


def test_ambiguous_binary_encoding_requires_explicit_positive_across_tools(sample):
    frame, skills = sample
    ds = skills.workspace.add_dataset(frame.assign(标签=frame.FPD + 1), "正类未指定")
    publish = Mock(return_value="结果.png")
    bound = AssistantSkills(skills.workspace, ds["id"], 1, publish=publish)
    base = {"features": ["评分"], "target": "标签"}
    for name, args in [
        ("hscredit_run_skill", {"skill": "hsbin", "operation": "feature_bin_stats"}),
        ("hscredit_export_skill", {"skill": "hsviz", "plot": "roc_plot"}),
        ("hscredit_export_skill", {"skill": "hsexcel"}),
    ]:
        with pytest.raises(ValueError, match="positive_label"):
            bound.call(name, {**base, **args})
    publish.assert_not_called()
    result = bound.call("hscredit_export_skill", {**base, "skill": "hsexcel", "positive_label": 2})
    assert result["坏样本数"] == int(frame.FPD.sum())


@pytest.mark.parametrize("selector", ["IVSelector", "KSSelector", "NullSelector"])
def test_selectors_are_not_limited_to_numeric_fields(sample, selector):
    frame, skills = sample
    args = dict(skill="hsselect", operation="selector_fit", selector=selector, features=["评分", "类别"])
    if selector != "NullSelector":
        args.update(target="自定义结果", positive_label="逾期")
    result = _run(skills, **args)
    assert [row["特征"] for row in result["筛选明细"]] == args["features"]
    assert result["有效样本数"] == (101 if selector == "NullSelector" else 100)
    if selector == "NullSelector":
        assert "目标" not in result
        assert result["筛选明细"][1]["指标值"] == pytest.approx(frame["类别"].isna().mean())
        valid = _run(skills, **args, target="MOB1", dpd=7)
        assert valid["有效样本数"] == 100 and valid["筛选明细"][1]["指标值"] == 0


@pytest.mark.parametrize("logic", ["all", "any"])
def test_combined_rules_use_aliases_and_never_match_missing_not_equal(sample, logic):
    frame, skills = sample
    rules = [{"feature": "字段 + 1", "operator": ">=", "threshold": 1}, {"feature": "评分", "operator": "!=", "threshold": 0.5}]
    result = _run(skills, skill="hsrule", operation="rule_report", rules=rules, logic=logic, target="FPD")
    left = frame["字段 + 1"].ge(1)
    right = frame["评分"].notna() & frame["评分"].ne(0.5)
    selected = left & right if logic == "all" else left | right
    hit, miss = result["规则效果"]
    assert hit["样本总数"] == int(selected.sum()) and miss["样本总数"] == int((~selected).sum())
    assert hit["坏样本数"] == int(frame.loc[selected, "FPD"].sum())
    assert hit["坏样本率"] == pytest.approx(frame.loc[selected, "FPD"].mean(), abs=1e-14)


@pytest.mark.parametrize("plot", list(PLOT_NAMES))
def test_plot_receipts_match_real_png_and_filtered_counts(sample, plot):
    frame, skills = sample
    paths = []

    def publish(path):
        with Image.open(path) as image:
            assert image.format == "PNG" and min(image.size) > 250
            assert image.convert("RGB").getcolors(16) is None
        paths.append(path)
        return f"图片{len(paths)}.png"

    skills.publish = publish
    args = {"skill": "hsviz", "plot": plot, "features": ["评分"]}
    if plot == "corr_plot":
        args["features"].append("第二分")
    elif plot != "hist_plot":
        args.update(target="FPD", positive_label=0)
    if plot == "bin_plot":
        args["features"].append("类别")
    result = skills.call("hscredit_export_skill", args)
    assert all(not path.exists() for path in paths)
    assert str(Path(paths[0]).parent) not in str(result) and "私密地区" not in str(result)
    if plot == "bin_plot":
        assert [item["工作区文件"] for item in result["图片清单"]] == ["图片1.png", "图片2.png"]
    else:
        assert result["工作区文件"] == "图片1.png"
        if plot != "corr_plot":
            assert result["有效样本数"] == frame["评分"].count()
            if "target" in args:
                assert result["坏样本数"] == 50


def test_invalid_batch_cannot_publish_a_partial_figure_set(sample):
    _, skills = sample
    skills.publish = Mock()
    for args in (
        {"plot": "hist_plot", "features": ["评分", "类别"]},
        {"plot": "roc_plot", "features": ["评分"]},
        {"plot": "calibration_plot", "features": ["第二分"], "target": "FPD"},
        {"plot": "corr_plot", "features": ["评分", "MOB1"]},
        {"plot": "hist_plot", "features": ["评分"], "kwargs": {"save": "任意文件.png"}},
    ):
        with pytest.raises(ValueError):
            skills.call("hscredit_export_skill", {"skill": "hsviz", **args})
    skills.publish.assert_not_called()
