"""风控助手使用快照诊断质量与分期变化，口径按原始行独立核算。"""

import json
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from jsonschema import Draft202012Validator

from hscredit.web.assistant_analysis import AssistantAnalysis
from hscredit.web.storage import Workspace


@pytest.fixture
def analysis(tmp_path):
    workspace = Workspace(tmp_path)
    data = pd.DataFrame(
        {
            "放款时间": pd.to_datetime(["2026-01-01", "2026-02-01", "2026-01-15", "2026-03-01", "2026-01-02", "2026-02-11", None, "2026-04-20"]),
            "FPD": [0, 1, None, None, 1, 1, 1, 0],
            "MOB1": [7, 8, None, 0, 9, 7, 22, 2],
            "评分": [1, None, 1, 1, None, 1, 10000, np.inf],
            "商品类别": ["保密明细"] * 4 + [None] * 4,
            "未采集": [None] * 8,
        }
    )
    meta = workspace.add_dataset(data, "保密文件名.xlsx")
    return AssistantAnalysis(workspace, meta["id"], 1)


def run(analysis, name, **kwargs):
    result = analysis.call(name, kwargs)
    encoded = json.dumps(result, ensure_ascii=False, allow_nan=False)
    assert "保密" not in encoded and "10000" not in encoded and len(encoded) <= 20000
    return result


def test_definitions_and_profile_use_full_snapshot_metadata(analysis, monkeypatch):
    tools = analysis.definitions()
    assert {tool["name"] for tool in tools} == {"hscredit_profile", "hscredit_trend", "hscredit_rule_compare"}
    for tool in tools:
        Draft202012Validator.check_schema(tool["inputSchema"])
        tool["inputSchema"]["properties"]["reference"] = {}
    assert all("reference" not in tool["inputSchema"]["properties"] for tool in analysis.definitions())
    monkeypatch.setattr(analysis.workspace, "read_snapshot_columns", Mock(side_effect=AssertionError("不应读取明细")))
    result = run(analysis, "hscredit_profile")
    assert result["样本数"] == 8 and result["字段数"] == 6 and result["重复行数"] == 0
    assert result["整体缺失率"] == pytest.approx((1 + 2 + 1 + 2 + 4 + 8) / 48)
    assert result["高缺失字段数"] == 2
    assert result["全空字段"]["前五项"] == ["未采集"]
    assert result["非空值恒定字段"]["前五项"] == ["商品类别"]
    assert result["仅作标签的字段"]["前五项"] == ["FPD", "MOB1"]
    assert result["日期字段"]["前五项"] == ["放款时间"]
    assert run(analysis, "hscredit_profile", missing_threshold=0.25)["高缺失字段数"] == 4


def test_profile_accounts_for_all_columns_without_serializing_the_wide_table():
    workspace = Mock()
    columns = [{"name": f"列{i}", "unique": 1, "missing": 100, "kind": "numeric"} for i in range(8516)]
    columns[-1].update(missing=200, unique=0)
    workspace.dataset_version.return_value = {"rows": 200, "columns": columns, "revision": 4, "duplicates": 2}
    result = run(AssistantAnalysis(workspace, "a" * 32, 4), "hscredit_profile")
    assert result["重复行数"] == 2 and result["高缺失字段数"] == 8516
    assert result["非空值恒定字段"]["字段数"] == 8515
    assert result["缺失最多的字段"][0] == {"字段": "列8515", "缺失数": 200, "缺失率": 1.0}
    workspace.dataset_version.assert_called_once_with("a" * 32, 4, include_examples=False)
    workspace.read_snapshot_columns.assert_not_called()


def test_feature_quality_excludes_infinity_and_keeps_only_counts(analysis):
    result = run(analysis, "hscredit_profile", features=["评分", "商品类别", "未采集"])
    score, product, empty = result["指定字段检查"]
    # 有限值为四个 1 和一个离群值，两个四分位数均为 1。
    assert score["四分位距法异常数"] == 1 and score["有限值数"] == 5 and score["非有限值数"] == 1
    assert product["最常见非空值占总样本比"] == 0.5
    assert empty["非空唯一值数"] == 0 and empty["缺失数"] == 8


def test_trend_preserves_unlabeled_rows_for_feature_missing_rates(analysis, monkeypatch):
    workspace = analysis.workspace
    updated = workspace.read_dataset(analysis.dataset_id).assign(FPD=0)
    workspace.replace_dataset(analysis.dataset_id, updated, expected_revision=1, processing={"description": "覆盖当前版本"})
    read = Mock(wraps=workspace.read_snapshot_columns)
    monkeypatch.setattr(workspace, "read_snapshot_columns", read)
    result = run(analysis, "hscredit_trend", date="放款时间", target="FPD", features=["评分"])
    meta, fields = read.call_args.args
    assert meta["revision"] == 1 and fields == ["放款时间", "评分", "FPD"]
    assert result["日期缺失数"] == 1 and result["总期数"] == 4
    assert result["全部有效日期汇总"] == {"有效标签数": 5, "坏样本数": 3, "坏样本率": 0.6}
    april, march, feb, jan = result["分期统计"]
    assert jan["周期"] == "2026-01" and jan["样本数"] == 3 and jan["有效标签数"] == 2 and jan["坏样本率"] == 0.5
    assert jan["字段缺失"][0]["缺失率"] == pytest.approx(1 / 3)
    assert feb["坏率变化百分点"] == 50 and feb["字段缺失"][0]["变化百分点"] == pytest.approx(100 * (1 / 2 - 1 / 3))
    assert march["标签缺失数"] == 1 and march["坏样本率"] is None
    assert april["坏样本率"] == 0 and april["坏率变化百分点"] is None


@pytest.mark.parametrize("dpd, bad", [(7, 2), (3, 4), (0, 5)])
def test_overdue_uses_strict_threshold_and_drops_missing_dates_or_labels(analysis, dpd, bad):
    result = run(analysis, "hscredit_trend", date="放款时间", freq="Y", target="MOB1", dpd=dpd)
    row = result["分期统计"][0]
    assert row["有效标签数"] == 6 and row["坏样本数"] == bad
    assert row["坏样本率"] == pytest.approx(bad / 6)


def test_date_pagination_keeps_prior_period_for_comparison(tmp_path):
    ws = Workspace(tmp_path)
    dates = pd.date_range("2025-01-01", periods=13, freq="MS").strftime("%Y-%m-%d").tolist()
    frame = pd.DataFrame({"申请时间": dates + ["无效输入"], "通过": [1] + [0] * 13})
    ds = ws.add_dataset(frame, "跨年数据")
    origin = AssistantAnalysis(ws, ds["id"], 1)
    result = run(origin, "hscredit_trend", date="申请时间", target="通过", positive_label=0)
    assert result["总期数"] == 13 and result["无效日期数"] == 1
    assert len(result["分期统计"]) == 12 and result["分期统计"][-1]["坏率变化百分点"] == 100
    assert run(origin, "hscredit_trend", date="申请时间", page=2)["分期统计"] == [{"周期": "2025-01", "样本数": 1}]


@pytest.mark.parametrize(
    "args",
    [
        {"target": "FPD", "dpd": 0, "positive_label": 1},
        {"target": "FPD", "positive_label": float("nan")},
        {"dpd": 1},
        {"date": "评分"},
        {"target": "放款时间"},
        {"features": ["放款时间"]},
        {"features": ["FPD"]},
        {"features": ["评分", "评分"]},
        {"target": "商品类别", "features": ["商品类别"]},
        {"freq": "ns"},
        {"page": True},
        {"path": "private"},
    ],
)
def test_invalid_trend_options_rejected_before_reading(analysis, monkeypatch, args):
    read = Mock()
    monkeypatch.setattr(analysis.workspace, "read_snapshot_columns", read)
    with pytest.raises(ValueError):
        analysis.call("hscredit_trend", {"date": "放款时间", **args})
    read.assert_not_called()


def test_bounds_and_private_error_handling(analysis, monkeypatch):
    for params in ({"missing_threshold": float("nan")}, {"features": ["CURRENT_DPD"]}, {"features": ["MOB1"]}, {"revision": 1}):
        with pytest.raises(ValueError):
            analysis.call("hscredit_profile", params)
    read = Mock(side_effect=ValueError("保密本机路径"))
    monkeypatch.setattr(analysis.workspace, "read_snapshot_columns", read)
    with pytest.raises(ValueError, match="诊断失败") as caught:
        analysis.call("hscredit_profile", {"features": ["评分"]})
    assert "保密" not in str(caught.value)
    meta = analysis.workspace.dataset_version(analysis.dataset_id, 1)
    monkeypatch.setattr(analysis.workspace, "dataset_version", Mock(return_value={**meta, "rows": 2_000_000}))
    with pytest.raises(ValueError, match="500 万"):
        analysis.call("hscredit_trend", {"date": "放款时间", "target": "FPD", "features": ["评分"]})
    assert read.call_count == 1


def test_rule_compare_keeps_the_same_base_for_incremental_and_independent_coverage(tmp_path, monkeypatch):
    ws = Workspace(tmp_path)
    df = pd.DataFrame(
        {
            "评分 + 1": [1, 2, 3, 4, None, 5, 0],
            "多头": [2, 3, 5, 6, 7, 0, 8],
            "FPD": [1, 0, 1, 1, 0, 0, None],
            "金额": [10, 20, 30, 40, 50, 60, None],
            "客户": ["保密"] * 7,
        }
    )
    ds = ws.add_dataset(df, "规则数据")
    tools = AssistantAnalysis(ws, ds["id"], 1)
    read = Mock(wraps=ws.read_snapshot_columns)
    monkeypatch.setattr(ws, "read_snapshot_columns", read)
    rules = [
        {"feature": "评分 + 1", "operator": "<=", "threshold": 3},
        {"feature": "多头", "operator": ">=", "threshold": 5},
        {"feature": "评分 + 1", "operator": "!=", "threshold": 5},
    ]
    result = run(tools, "hscredit_rule_compare", rules=rules, target="FPD", amount="金额")
    assert read.call_count == 1 and read.call_args.args[1] == ["评分 + 1", "多头", "金额", "FPD"]
    assert result["总体"]["件数"]["样本总数"] == 6 and result["剔除标签缺失数"] == 1
    first, second, third = result["规则对比"]
    assert first["独立命中"] == first["增量命中"]
    assert first["独立命中"]["件数"]["样本总数"] == 3
    # 第二条命中金额 30、40、50，其中 30 已被第一条命中。增量仍除以全体有效样本。
    assert second["独立命中"]["金额"]["金额合计"] == 120
    assert second["增量命中"]["件数"]["样本占比"] == pytest.approx(2 / 6)
    assert second["增量命中"]["件数"]["坏样本率"] == 0.5
    assert second["增量命中"]["金额"]["金额占比"] == pytest.approx(90 / 210)
    assert second["增量命中"]["金额"]["金额坏率"] == pytest.approx(40 / 90)
    assert second["增量命中"]["金额"]["LIFT值"] == pytest.approx((40 / 90) / (80 / 210))
    assert third["独立命中"]["件数"]["样本总数"] == 4 and third["增量命中"]["件数"]["样本总数"] == 0
    assert result["组合命中"]["件数"]["样本总数"] == 5 and result["组合命中"]["金额"]["金额合计"] == 150
    assert result["剩余"]["件数"]["样本总数"] == 1 and result["剩余"]["金额"]["金额合计"] == 60


def test_rule_compare_amount_matches_count_for_unit_amount_and_rejects_invalid_weights(tmp_path):
    ws = Workspace(tmp_path)
    frame = pd.DataFrame({"评分": [1, 2, 3, 4], "MOB1": [7, 8, 5, 11], "金额": [1] * 4, "负金额": [-1, 0, 1, 1]})
    ds = ws.add_dataset(frame, "单位金额")
    tools = AssistantAnalysis(ws, ds["id"], 1)
    args = {"rules": [{"feature": "评分", "operator": "<=", "threshold": t} for t in (2, 4)], "target": "MOB1", "dpd": 7}
    result = run(tools, "hscredit_rule_compare", **args, amount="金额")
    assert result["总体"]["件数"]["坏样本数"] == 2
    assert result["组合命中"]["件数"]["风险拒绝比"] is None
    for row in result["规则对比"]:
        for group in (row["独立命中"], row["增量命中"]):
            assert group["件数"]["样本占比"] == group["金额"]["金额占比"]
            assert group["件数"]["坏样本率"] == group["金额"]["金额坏率"]
            assert group["件数"]["LIFT值"] == group["金额"]["LIFT值"]
    with pytest.raises(ValueError, match="金额"):
        tools.call("hscredit_rule_compare", {**args, "amount": "负金额"})


@pytest.mark.parametrize(
    "change",
    [
        {"threshold": True},
        {"threshold": float("nan")},
        {"threshold": float("inf")},
        {"threshold": "1 or 1"},
        {"operator": "== 0 or 1 =="},
        {"feature": "商品类别"},
        {"feature": "MOB1"},
        {"expression": "评分 > 0"},
    ],
)
def test_bad_rule_arguments_fail_before_data_access(analysis, monkeypatch, change):
    read = Mock()
    monkeypatch.setattr(analysis.workspace, "read_snapshot_columns", read)
    rule = {"feature": "评分", "operator": "<=", "threshold": 1, **change}
    with pytest.raises(ValueError):
        analysis.call("hscredit_rule_compare", {"rules": [rule], "target": "FPD"})
    read.assert_not_called()
