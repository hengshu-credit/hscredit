"""核对数据探索中时间标签的分组边界、透视筛选和任务重放。"""

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hscredit.web import create_app
from hscredit.web._worker import run
from hscredit.web.storage import write_json


@pytest.fixture
def client(tmp_path, monkeypatch):
    with TestClient(create_app(tmp_path)) as client:
        # 保留真实的任务校验和持久化，按需同步执行计算，避免等待后台调度。
        monkeypatch.setattr(client.app.state.jobs, "enqueue", lambda _: None)
        yield client


def _counts(view):
    return {row["分组标签"]: row["样本数"] for row in view["distributions"][0]["by_group"]}


def test_legacy_time_group_keeps_original_values(client):
    values = ["2025-01-03 12:10", "2025-01-03 14:20", "2025-01-03 14:20"]
    frame = pd.DataFrame({"时间": values, "评分": [1, 2, 3]})
    identifier = client.app.state.workspace.add_dataset(frame, "原始时间")["id"]
    url = f"/api/datasets/{identifier}/explore-preview"
    body = {"revision": 1, "features": ["评分"], "group": "时间"}
    for options in ({}, {"group_time": None}):
        assert _counts(client.post(url, json={**body, **options}).json()) == {values[0]: 1, values[1]: 2}


def test_quarters_use_calendar_year_and_date_group_can_also_be_psi_date(client):
    dates = pd.to_datetime(["2026-01-01", "2025-12-31", "2025-10-01", "2026-03-31", "2026-04-01"])
    frame = pd.DataFrame({"时间": dates.repeat(4), "评分": list(range(4)) * 5, "标签": [0, 1] * 10})
    identifier = client.app.state.workspace.add_dataset(frame, "跨年分组")["id"]
    url = f"/api/datasets/{identifier}/explore-preview"
    body = {"revision": 1, "features": ["评分"], "group": "时间", "labels": {"targets": ["标签"]}, "library_params": {"summary": {"date": "时间", "freq": "M"}}}
    for freq in ("Q", "QE"):
        response = client.post(url, json={**body, "group_time": freq})
        assert response.status_code == 200, response.text
        view = response.json()
        assert _counts(view) == {"2025Q4": 8, "2026Q1": 8, "2026Q2": 4}
        panels = view["binning"]["trend"]["items"][0]["labels"][0]["panels"]
        assert {p["name"] for p in panels} == {"Overall", "2025Q4", "2026Q1", "2026Q2"}


def test_month_and_format_group_before_counting_categories(client):
    dates = pd.date_range("2025-01-01", periods=40).strftime("%Y-%m-%d").tolist()
    dates.extend(["2026-01-20", "2025-03-01T02:00:00+08:00", "无效", None])
    frame = pd.DataFrame({"时间": dates, "评分": range(44), "渠道": ["甲", "乙"] * 22})
    identifier = client.app.state.workspace.add_dataset(frame, "月分组")["id"]
    url = f"/api/datasets/{identifier}/explore-preview"
    body = {"revision": 1, "features": ["评分", "渠道"], "group": "时间", "freq": "Y"}

    monthly = client.post(url, json={**body, "group_time": "M"})
    assert monthly.status_code == 200, monthly.text
    # 带时区的 3 月 1 日凌晨在 UTC 仍属于 2 月。
    assert _counts(monthly.json()) == {"2025-01": 31, "2025-02": 10, "2026-01": 1, "（标签缺失）": 1, "（无效日期）": 1}
    formatted = client.post(url, json={**body, "group_time": "%m月"})
    assert formatted.status_code == 200, formatted.text
    assert _counts(formatted.json()) == {"01月": 32, "02月": 10, "（标签缺失）": 1, "（无效日期）": 1}
    pivot = {"rows": ["评分"], "columns": ["渠道"], "group": "01月"}
    result = client.post(url, json={**body, "group_time": "%m月", "pivot": pivot}).json()
    assert result["total"] == 32
    ordinary = {**body, "features": ["评分"], "group": "渠道"}
    assert _counts(client.post(url, json=ordinary).json()) == {"甲": 22, "乙": 22}


def test_fortnight_boundaries_survive_target_filter_and_job_replay(client):
    # 首周全部为好样本。如果对坏样本重新划定双周，首个周日会从 1 月 5 日偏移至 1 月 12 日。
    dates = pd.date_range("2025-01-01", periods=40)
    frame = pd.DataFrame({"时间": dates, "评分": range(40), "金额": range(10, 50), "标签": [0] * 5 + [1, 0] * 17 + [1]})
    workspace = client.app.state.workspace
    identifier = workspace.add_dataset(frame, "双周分组")["id"]
    fields = {"features": ["评分", "金额"], "group": "时间", "group_time": "2W"}
    labels = {"targets": ["标签"]}
    params = {"target": "标签", "population": "bad"}
    pivot = {**params, "rows": ["评分"], "columns": ["金额"], "group": "2025-01-19"}
    pivot.update(value="评分", aggregation="sum")
    expected = {"2025-01-19": 7, "2025-02-02": 7, "2025-02-16": 4}
    url = f"/api/datasets/{identifier}/explore-preview"
    body = {"revision": 1, **fields, "labels": labels}
    preview = client.post(url, params=params, json=body)
    assert preview.status_code == 200, preview.text
    assert _counts(preview.json()) == expected
    # 1 月 6 日至 19 日的坏样本评分依次为 5、7、9、11、13、15、17。
    assert client.post(url, json={**body, "pivot": pivot}).json()["total"] == 77

    request = {"kind": "explore", "workflow": True, "dataset_id": identifier, **fields, **labels}
    queued = client.post("/api/jobs", json=request)
    assert queued.status_code == 202, queued.text
    job_id = queued.json()["id"]
    run(workspace.root, job_id)
    directory = workspace.path("jobs", job_id)
    outcome = json.loads((directory / "outcome.json").read_text(encoding="utf-8"))
    assert outcome["ok"], outcome.get("message")
    write_json(directory / "result.json", outcome["result"])
    workspace.update("jobs", job_id, status="成功", artifacts=outcome["result"]["artifacts"])
    job_url = f"/api/jobs/{job_id}"
    result = client.get(job_url).json()["result"]
    assert _counts(result["interaction"]) == {"2025-01-05": 5, "2025-01-19": 14, "2025-02-02": 14, "2025-02-16": 7}
    panels = result["exploration"]["binning"]["trend"]["items"][0]["labels"][0]["panels"]
    assert {p["name"] for p in panels} == {"Overall", "2025-01-05", *expected}
    assert _counts(client.get(job_url + "/target-view", params=params).json()) == expected
    assert client.post(job_url + "/pivot", json=pivot).json()["total"] == 77


@pytest.mark.parametrize("setting", ["D", "%Y-%m-%d"])
def test_512_time_groups_include_missing_and_invalid_dates(client, setting):
    days = pd.date_range("2025-01-01", periods=510).strftime("%Y-%m-%d").tolist()
    dates = [*days, days[0] + " 12:30", None, "无效"]
    frame = pd.DataFrame({"时间": dates, "评分": range(len(dates))})
    identifier = client.app.state.workspace.add_dataset(frame, "时间汇总上限")["id"]
    fields = {"features": ["评分"], "group": "时间", "group_time": setting}
    url = f"/api/datasets/{identifier}/explore-preview"
    preview = client.post(url, json={"revision": 1, **fields})
    assert preview.status_code == 200, preview.text
    expected = {**dict.fromkeys(days, 1), days[0]: 2, "（标签缺失）": 1, "（无效日期）": 1}
    assert _counts(preview.json()) == expected
    raw = client.post(url, json={"revision": 1, **fields, "group_time": None})
    assert raw.status_code == 400 and "512" in raw.json()["detail"]
    job = client.post("/api/jobs", json={"kind": "explore", "workflow": True, "dataset_id": identifier, **fields})
    assert job.status_code == 202, job.text


def test_512_raw_groups_allowed_but_513_rejected_before_filtering(client):
    names = [f"地区{i}" for i in range(511)]
    frame = pd.DataFrame({"地区": [*names, None, None], "客户": range(513), "评分": range(513), "金额": 1, "标签": [1] + [0] * 512})
    identifier = client.app.state.workspace.add_dataset(frame, "原值分组上限")["id"]
    url = f"/api/datasets/{identifier}/explore-preview"
    fields = {"features": ["评分", "金额"], "group": "地区"}
    preview = client.post(url, json={"revision": 1, **fields})
    assert preview.status_code == 200, preview.text
    assert _counts(preview.json()) == {**dict.fromkeys(names, 1), "（标签缺失）": 2}
    pivot = {"rows": ["评分"], "columns": ["金额"], "group": "（标签缺失）"}
    assert client.post(url, json={"revision": 1, **fields, "pivot": pivot}).json()["total"] == 2
    job = {"kind": "explore", "workflow": True, "dataset_id": identifier, **fields}
    assert client.post("/api/jobs", json=job).status_code == 202
    body = {"revision": 1, **fields, "group": "客户", "labels": {"targets": ["标签"]}}
    for response in (
        client.post(url, json=body),
        client.post(url, json=body, params={"target": "标签", "population": "bad"}),
        client.post(url, json={**body, "pivot": {**pivot, "group": "1"}}),
        client.post("/api/jobs", json={**job, "group": "客户"}),
    ):
        assert response.status_code == 400, response.text
        assert "512" in response.json()["detail"]


def test_invalid_time_groups_rejected_before_submission(client):
    frame = pd.DataFrame({"时间": [*pd.date_range("2025-01-01", periods=512), pd.NaT], "评分": range(513), "渠道": "甲"})
    identifier = client.app.state.workspace.add_dataset(frame, "分组校验")["id"]
    url = f"/api/datasets/{identifier}/explore-preview"
    for group, setting, error in [("时间", "D", "512"), ("时间", "%Y-%m-%d", "512"), ("时间", None, "512"), ("时间", "0D", "频率"), ("时间", "%K", "格式"), ("渠道", "M", "时间")]:
        fields = {"features": ["评分"], "group": group, "group_time": setting}
        preview = client.post(url, json={"revision": 1, **fields})
        job = client.post("/api/jobs", json={"kind": "explore", "workflow": True, "dataset_id": identifier, **fields})
        for response in (preview, job):
            assert response.status_code == 400, response.text
            assert error in response.json()["detail"]
    assert client.get("/api/jobs").json() == []
