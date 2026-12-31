"""数据管理的字段概况跟随当前数据版本的有效目标定义。"""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hscredit.web import create_app
from tests.test_platform.test_dataset_targets import DICTIONARY, OVERDUE, save, split


def summary(client, identifier, revision=1):
    response = client.get(f"/api/datasets/{identifier}/summary", params={"revision": revision})
    assert response.status_code == 200, response.text
    return response.json()


@pytest.fixture
def sample(tmp_path):
    frame = pd.DataFrame({"FPD": [0] * 60 + [1] * 60, "score": range(120), "MOB1": [None, 0, 3, 7, 10, 16] * 20})
    with TestClient(create_app(tmp_path)) as client:
        identifier = client.app.state.workspace.add_dataset(frame, "主样本")["id"]
        yield client, identifier, frame


def test_summary_rebinds_without_version_change_and_keeps_all_fields(sample):
    client, identifier, frame = sample
    raw = summary(client, identifier)
    assert "KS" not in raw["summary"][1]
    save(client, identifier, {"targets": ["FPD"]})
    result = summary(client, identifier)
    assert [row["特征名"] for row in result["summary"]] == list(frame)
    source, score, _ = result["summary"]
    assert source == raw["summary"][0]
    # 两类评分分别为 0 到 59 和 60 到 119，完全可分，反转坏样本取值时方向应改变。
    assert score["KS"] == score["AUC"] == 1
    assert score["趋势"] == "ascending"
    exploration = client.post(f"/api/datasets/{identifier}/explore", json={"targets": ["FPD"], "positive_labels": {"FPD": 1}})
    assert [row["特征名"] for row in exploration.json()["summary"]] == ["score", "MOB1"]
    save(client, identifier, {"targets": ["FPD"], "positive_labels": {"FPD": 0}})
    assert summary(client, identifier)["summary"][1]["趋势"] == "descending"
    save(client, identifier, None)
    assert summary(client, identifier) == raw


def test_multi_target_summary_retains_source_stats_and_reuses_cache_for_dictionary(sample, monkeypatch):
    client, identifier, frame = sample
    workspace = client.app.state.workspace
    save(client, identifier, OVERDUE)
    result = summary(client, identifier)
    assert [c["label"] for c in result["summary_columns"]] == ["统计详情", "MOB1>=7", "MOB1>=3", "MOB1>=0", "分布详情"]
    assert [r["统计详情 / 特征名"] for r in result["summary"]] == list(frame)
    assert result["summary"][2]["统计详情 / 缺失数"] == 20
    assert "MOB1>=7 / IV" not in result["summary"][2]
    assert result["summary"][1]["MOB1>=0 / AUC"] is None
    save(client, identifier, DICTIONARY)
    custom = summary(client, identifier)
    assert [c["label"] for c in custom["summary_columns"]] == ["统计详情", "首期", "长逾期", "分布详情"]
    assert custom["summary"][1]["首期 / KS"] == 1
    assert custom["summary"][1]["长逾期 / AUC"] == pytest.approx(0.525)
    assert "首期 / KS" not in custom["summary"][0]
    workspace.save_dictionary(identifier, [{"field": "FPD", "name": "首期标签"}], expected_revision=1, expected_dictionary_revision=0)
    monkeypatch.setattr(workspace, "read_snapshot_columns", lambda *args: pytest.fail("修改字典不应重算指标"))
    refreshed = summary(client, identifier)
    assert refreshed["summary"][0]["统计详情 / 中文名称"] == "首期标签"
    assert refreshed["summary"][1]["首期 / KS"] == 1


def test_summary_uses_subset_definition_and_own_rows(sample):
    client, identifier, _ = sample
    tree = split({"type": "dataset", "name": "训练"}, {"type": "dataset", "name": "测试"})
    response = client.post(f"/api/datasets/{identifier}/split-tree/apply", json={"expected_revision": 1, "tree": tree})
    assert response.status_code == 200, response.text
    child = response.json()["datasets"][0]["id"]
    save(client, identifier, {"targets": ["FPD"]})
    original = summary(client, child)
    assert original["rows"] == original["summary"][1]["样本数"] == 60
    assert original["summary"][1]["KS"] == 1
    save(client, child, OVERDUE)
    assert "MOB1>=7 / KS" in summary(client, child)["summary"][1]
    save(client, child, None)
    assert summary(client, child) == original
    save(client, identifier, None)
    assert "KS" not in summary(client, child)["summary"][1]


@pytest.mark.parametrize("value", [0, float("nan")])
def test_summary_handles_degenerate_labels_and_does_not_relabel_old_versions(sample, value):
    client, identifier, frame = sample
    workspace = client.app.state.workspace
    workspace.replace_dataset(identifier, frame.assign(FPD=value), expected_revision=1, processing={"description": "单类或缺失"})
    save(client, identifier, {"targets": ["FPD"]})
    current = summary(client, identifier, revision=2)
    assert current["summary"][1]["样本数"] == len(frame)
    assert current["summary"][1]["AUC"] is None
    assert "AUC" not in summary(client, identifier)["summary"][1]
    only = workspace.add_dataset(frame[["FPD"]], "仅标签")["id"]
    save(client, only, {"targets": ["FPD"]})
    assert summary(client, only)["summary"] == summary(client, identifier)["summary"][:1]
