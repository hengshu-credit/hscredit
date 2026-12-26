"""探索摘要只缓存统计数值，按所选数据版本补充业务说明。"""

import pandas as pd
import pytest
from openpyxl import load_workbook

from hscredit.web.analysis import explore_summary
from hscredit.web.exploration import explore_dataset, selected_field_summary
from hscredit.web.interactions import interactions
from hscredit.web.job_reports import write_result_workbook
from hscredit.web.storage import Workspace


@pytest.fixture
def sample(tmp_path):
    workspace = Workspace(tmp_path)
    frame = pd.DataFrame({"score": range(40), "amount": range(100, 140), "y": [1, 0] * 20, "z": [0, 0, 1, 1] * 10})
    return workspace, workspace.add_dataset(frame, "探索样本")["id"]


def test_summary_cache_tracks_dictionary_changes_without_recalculating(sample, monkeypatch):
    workspace, identifier = sample

    def summary():
        return explore_dataset(workspace, identifier, summary_only=True)

    raw = summary()
    assert "中文名称" not in raw["summary"][0]

    def reject_read(*args, **kwargs):
        pytest.fail("修改字典后应复用已有字段统计")

    monkeypatch.setattr(workspace, "read_snapshot_columns", reject_read)
    entry = {"field": "score", "name": "评分", "description": "授信时评分", "unit": "分"}
    workspace.save_dictionary(identifier, [entry], expected_revision=1, expected_dictionary_revision=0)
    result = summary()
    assert [c["key"] for c in result["summary_columns"]][:4] == ["特征名", "中文名称", "业务说明", "单位 / 取值"]
    rows = {row["特征名"]: row for row in result["summary"]}
    assert list(rows["score"].values())[:4] == ["score", "评分", "授信时评分", "分"]
    assert rows["score"]["平均值"] == 19.5
    assert rows["amount"]["中文名称"] == ""
    workspace.save_dictionary(identifier, [{"field": "score", "name": "新评分"}], expected_revision=1, expected_dictionary_revision=1)
    updated = summary()["summary"][0]
    assert updated["中文名称"] == "新评分" and "业务说明" not in updated and "单位 / 取值" not in updated
    workspace.save_dictionary(identifier, [], expected_revision=1, expected_dictionary_revision=2)
    assert summary() == raw


def test_multilabel_summary_keeps_field_keys_and_dictionary_snapshot(sample, tmp_path):
    workspace, identifier = sample
    entry = {"field": "score", "name": "风险评分", "unit": "分"}
    workspace.save_dictionary(identifier, [entry], expected_revision=1, expected_dictionary_revision=0)
    data = workspace.read_dataset(identifier)
    labels = {"targets": ["y", "z"]}
    summary = explore_dataset(workspace, identifier, summary_only=True, **labels)
    assert summary == explore_summary(data, **labels)
    assert [g["label"] for g in summary["summary_columns"]] == ["统计详情", "y", "z", "分布详情"]
    first = summary["summary"][0]
    assert first["统计详情 / 特征名"] == "score" and first["统计详情 / 中文名称"] == "风险评分"
    assert "y / IV" in first and "z / IV" in first
    path = write_result_workbook(tmp_path, {"exploration": summary, "tables": {"字段概况": summary["summary"]}})
    book = load_workbook(path, read_only=True)
    try:
        rows = list(book["字段概况"].values)
        assert rows[1][:3] == ("特征名", "中文名称", "单位 / 取值")
        assert rows[2][:3] == ("score", "风险评分", "分")
    finally:
        book.close()
    workspace.save_dictionary(identifier, [], expected_revision=1, expected_dictionary_revision=1)
    refreshed = explore_dataset(workspace, identifier, summary_only=True, **labels)
    assert "统计详情 / 中文名称" not in refreshed["summary"][0]
    assert first["统计详情 / 中文名称"] == "风险评分"


def test_target_axis_and_interaction_keep_original_fields(sample):
    workspace, identifier = sample
    entries = [{"field": "y", "name": "首期逾期", "description": "首期表现"}, {"field": "z", "name": "次期逾期"}]
    workspace.save_dictionary(identifier, entries, expected_revision=1, expected_dictionary_revision=0)
    result = selected_field_summary(workspace, identifier, 1, ["score", "y"], {"targets": ["y", "z"]})
    score, target = result["summary"]
    assert score["统计详情 / 中文名称"] == "" and "y / IV" in score
    assert target["统计详情 / 特征名"] == "y" and target["统计详情 / 中文名称"] == "首期逾期"
    assert target["统计详情 / 业务说明"] == "首期表现" and "y / IV" not in target
    chart = interactions(workspace.read_dataset(identifier), ["score", "y"], "z")
    assert chart["feature_map"] == {"y": "首期逾期", "z": "次期逾期"}
    assert [axis["name"] for axis in chart["axes"]] == ["score", "y"]
    assert chart["target"] == "z"


def test_historical_exploration_uses_its_own_dictionary(sample):
    workspace, identifier = sample
    frame = workspace.read_dataset(identifier)
    original = [{"field": "score", "name": "原始评分"}]
    workspace.save_dictionary(identifier, original, expected_revision=1, expected_dictionary_revision=0)
    workspace.replace_dataset(identifier, frame.head(20), expected_revision=1, processing={"description": "截取样本"})
    updated = [{"field": "score", "name": "新版本评分"}]
    workspace.save_dictionary(identifier, updated, expected_revision=2, expected_dictionary_revision=0)
    for revision, name, rows in [(1, "原始评分", 40), (2, "新版本评分", 20)]:
        result = explore_dataset(workspace, identifier, revision=revision, axes=["score"])
        assert result["rows"] == rows
        assert result["dictionary_revision"] == 1
        assert result["interaction"]["feature_map"] == {"score": name}
        assert result["summary"][0]["中文名称"] == name
