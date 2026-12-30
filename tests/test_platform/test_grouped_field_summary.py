"""按原始行核对数据探索的分组字段统计与任务回放。"""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hscredit.web import create_app
from hscredit.web._worker import run
from hscredit.web.exploration import explore_dataset, selected_field_summary


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path)) as value:
        yield value


def _groups(data):
    return {part["name"]: {row.get("特征名", row.get("统计详情 / 特征名")): row for row in part["summary"]} for part in data["grouped_summary"]}


def test_group_summary_keeps_empty_fields_raw_totals_and_single_class(client):
    frame = pd.DataFrame({"金额": [1, None, 2, 4, 10, None, None], "类型": ["甲", "乙", "甲", "甲", "乙", "乙", None], "渠道": ["a", "a", "b", "b", "b", "空值组", "空值组"], "标签": ["否", "否", "否", "否", "是", "是", "是"]})
    ws = client.app.state.workspace
    ds = ws.add_dataset(frame, "原始样本")
    url = f"/api/datasets/{ds['id']}/field-summary"
    payload = {"revision": 1, "features": ["金额", "类型"], "labels": {"targets": ["标签"], "positive_labels": {"标签": "是"}}}
    overall = client.post(url, json=payload).json()
    assert "grouped_summary" not in overall
    response = client.post(url, json={**payload, "group": "渠道"})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["summary"] == overall["summary"]
    assert result["summary_columns"] == overall["summary_columns"]
    assert result["summary"][0]["平均值"] == 4.25
    groups = _groups(result)
    assert set(groups) == {"a", "b", "空值组"}
    for name, raw in frame.groupby("渠道"):
        for field in payload["features"]:
            values = raw[field]
            row = groups[name][field]
            assert row["样本数"] == len(values)
            assert row["缺失数"] == values.isna().sum()
            assert row["缺失率"] == pytest.approx(values.isna().mean())
            assert row["唯一值数"] == values.nunique()
    assert groups["a"]["金额"]["KS"] == 0
    assert groups["a"]["金额"]["AUC"] is None
    assert groups["b"]["金额"]["平均值"] == pytest.approx(16 / 3)
    assert groups["b"]["金额"]["Q50"] == 4
    assert groups["b"]["金额"]["50%"] == pytest.approx(1 / 3)
    assert groups["b"]["金额"]["AUC"] == 1
    assert groups["空值组"]["金额"]["平均值"] is None
    assert groups["空值组"]["金额"]["缺失率"] == 1


def test_group_summary_projects_version_labels_and_dictionary(client, monkeypatch):
    ws = client.app.state.workspace
    source = pd.DataFrame({"x": [1, 8, 2, 6, 3, 7, 4, 5], "分组": ["甲", "乙"] * 4, "y": [0, 0, 0, 0, 1, 1, 1, 1], "忽略": range(8)})
    ds = ws.add_dataset(source, "指定版本")
    ws.save_dictionary(ds["id"], [{"field": "y", "name": "目标名称", "unit": "个"}], expected_revision=1, expected_dictionary_revision=0)
    ws.replace_dataset(ds["id"], source.head(3), expected_revision=1, processing={"description": "切换样本"})
    reads = []
    load = ws.read_dataset

    def record(identifier, revision=None, *, columns=None):
        reads.append((revision, columns))
        return load(identifier, revision, columns=columns)

    monkeypatch.setattr(ws, "read_dataset", record)
    labels = {"target": {"列表": [0, 0, 1, 1, 0, 0, 1, 1], "目标": {"field": "y"}}, "target_order": ["目标", "列表"]}
    result = selected_field_summary(ws, ds["id"], 1, ["x", "y"], labels, group="分组")
    assert reads == [(1, ["x", "y", "分组"])]
    assert [entry["label"] for entry in result["summary_columns"]] == ["统计详情", "目标", "列表", "分布详情"]
    a = _groups(result)["甲"]
    assert a["y"]["统计详情 / 样本数"] == 4
    assert a["y"]["统计详情 / 中文名称"] == "目标名称"
    assert a["y"]["统计详情 / 单位 / 取值"] == "个"
    assert a["y"]["目标 / KS"] is None
    assert list(a["y"]) == list(a["x"]) == [col["key"] for group in result["summary_columns"] for col in group["children"]]
    # 甲组 x=1、2、3、4。目标 0011 完全区分，列表 0101 有 3/4 个正负样本对方向一致。
    assert a["x"]["目标 / AUC"] == 1
    assert a["x"]["列表 / AUC"] == pytest.approx(0.75)
    custom = selected_field_summary(ws, ds["id"], 1, ["x", "y"], labels, group="分组", library_params={"summary": {"percentiles": [0.4]}})
    group = _groups(custom)["甲"]
    assert group["y"]["分布详情 / Q40"] == pytest.approx(0.2)
    assert group["y"]["分布详情 / 40%"] == group["x"]["分布详情 / 40%"] == 0.5


def test_month_summary_raw_and_overdue_are_reproducible_on_task_cache_hit(client, monkeypatch):
    dates = ["2025-01-01", "2025-02-01", "2025-01-31", "2025-02-15", "2025-03-01T01:00+08:00", "无效", None] + ["2025-04-15"] * 20
    frame = pd.DataFrame({"放款时间": dates, "分数": range(11, 11 + len(dates)), "MOB1": [0, 8, 9, 20, 25, 0, 1] + [0, 10, 20, 25] * 5, "其他": range(len(dates))})
    ws = client.app.state.workspace
    identifier = ws.add_dataset(frame, "时间维度")["id"]
    url = f"/api/datasets/{identifier}/field-summary"
    fields = {"features": ["分数"], "group": "放款时间", "group_time": "M"}
    labels = {"label_mode": "overdue", "overdue": ["MOB1"], "dpds": [7, 15]}
    payload = {"revision": 1, **fields}
    response = client.post(url, json=payload)
    assert response.status_code == 200, response.text
    plain = _groups(response.json())
    assert {k: v["分数"]["样本数"] for k, v in plain.items()} == {"2025-01": 2, "2025-02": 3, "2025-04": 20, "（无效日期）": 1, "（标签缺失）": 1}
    assert plain["2025-02"]["分数"]["平均值"] == pytest.approx(41 / 3)
    preview = client.post(url, json={**payload, "labels": labels}).json()
    january = _groups(preview)["2025-01"]["分数"]
    assert january["MOB1@7 / AUC"] == 1 and january["MOB1@15 / AUC"] is None
    assert january["MOB1@15 / KS"] == 0
    # 先以另一种频率写入总体缓存，任务仍要使用本次月份及指定字段，不得串入年份分组。
    yearly = explore_dataset(ws, identifier, axes=["分数"], group="放款时间", group_time="Y", **labels)
    assert "2025" in _groups(yearly)
    assert "2025-01" not in _groups(yearly)
    monkeypatch.setattr(client.app.state.jobs, "enqueue", lambda _: None)
    request = {"kind": "explore", "dataset_id": identifier, "workflow": True, **fields, **labels}
    queued = client.post("/api/jobs", json=request)
    assert queued.status_code == 202, queued.text
    job_id = queued.json()["id"]
    run(ws.root, job_id)
    outcome = json.loads((ws.path("jobs", job_id) / "outcome.json").read_text(encoding="utf-8"))
    assert outcome["ok"], outcome.get("message")
    job = outcome["result"]["exploration"]
    assert len(job["summary"]) == 3
    assert _groups(job) == _groups(preview)


def test_comparison_and_null_group(client):
    ws = client.app.state.workspace
    frame = pd.DataFrame({"x": np.arange(200), "渠道": np.repeat(["甲", None], 100)})
    identifier = ws.add_dataset(frame, "样本")["id"]
    compare = ws.add_dataset(frame[["x"]].iloc[:100], "对照")["id"]
    result = selected_field_summary(ws, identifier, 1, ["x"], {}, group="渠道", psi_dataset={"id": compare, "revision": 1})
    groups = _groups(result)
    assert groups["甲"]["x"]["PSI"] == pytest.approx(0)
    assert groups["（标签缺失）"]["x"]["PSI"] > 0


def test_group_summary_validation(client):
    n = 513
    frame = pd.DataFrame({"分数": range(n), "渠道": range(n)})
    ds = client.app.state.workspace.add_dataset(frame, "超过限制")
    url = f"/api/datasets/{ds['id']}/field-summary"
    body = {"revision": 1, "features": ["分数"]}
    for options, hint in [({"group": "渠道"}, "512"), ({"group": "分数"}, "分组标签"), ({"group": "不存在"}, "字段"), ({"group_time": "M"}, "日期时间字段")]:
        response = client.post(url, json={**body, **options})
        assert response.status_code == 400 and hint in response.json()["detail"]
