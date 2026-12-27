"""任务管理只按需读取分析结果，保留旧版调用契约。"""

from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from hscredit.web.server import create_app
from hscredit.web.storage import write_json


@pytest.fixture
def task(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        identifier = uuid4().hex
        directory = tmp_path / "jobs" / identifier
        directory.mkdir()
        metadata = {"id": identifier, "kind": "model", "status": "成功", "artifacts": ["report.xlsx", "plot.png"], "started_at": "2026-01-01T00:00:01Z", "finished_at": "2026-01-01T00:03:00Z"}
        write_json(directory / "metadata.json", metadata)
        yield client, f"/api/jobs/{identifier}", directory, metadata


def test_report_opens_without_reading_analysis_tables(task):
    client, url, directory, metadata = task
    (directory / "result.json").write_text("无法解析，工作簿仍应可读", encoding="utf-8")
    assert client.get(url + "?view=report").json() == metadata
    state = client.get(url + "/progress?offset=0").json()
    assert state["started_at"] == metadata["started_at"] and state["finished_at"] == metadata["finished_at"]


def test_chart_index_excludes_tables_and_preserves_model_names(task):
    client, url, directory, metadata = task
    result = {"tables": {"特征明细": [{"字段": "年龄"}]}, "images": [{"title": "总体", "file": "overall.png"}], "visuals": {"lr": {"name": "逻辑回归", "images": [{"title": "分布", "file": "plot.png"}]}}}
    write_json(directory / "result.json", result)
    assert client.get(url).json() == {**metadata, "result": result}
    assert client.get(url + "/charts").json() == [{"title": "总体", "file": "overall.png"}, {"title": "逻辑回归 / 分布", "file": "plot.png"}]
    for status in ["运行中", "已停止", "失败"]:
        write_json(directory / "metadata.json", {**metadata, "status": status})
        assert client.get(url + "/charts").json() == []


def test_report_preserves_flow_node_outputs_and_legacy_reports(task):
    client, url, directory, metadata = task
    result = {"node_outputs": {"n": {"files": ["model.joblib"]}}, "tables": {"训练 / 最佳参数": [{"深度": 2}], "其它": [{"数": 5}]}}
    write_json(directory / "result.json", result)
    write_json(directory / "metadata.json", {**metadata, "kind": "flow", "artifacts": []})
    report = client.get(url + "?view=report").json()
    assert report["artifacts"] == ["report.xlsx"]
    assert report["result"] == {"node_outputs": result["node_outputs"], "tables": {"训练 / 最佳参数": [{"深度": 2}]}}
    write_json(directory / "metadata.json", {**metadata, "status": "失败", "artifacts": []})
    assert client.get(url + "?view=report").json()["result"]["tables"] == result["tables"]


def test_node_table_is_paged_and_bound_to_completed_flow_step(task):
    client, url, directory, metadata = task
    title = "n1 / 分组 / 指标"
    rows = [{"顺序": 0, "首行字段": "甲"}, {"顺序": 1, "次行字段": None}, {"顺序": 2}]
    result = {
        "node_outputs": {"a": {"files": [], "ports": {"out": {"step": "n1", "files": []}}}, "b": {"files": [], "tables": ["n10 / 另表"]}},
        "tables": {title: rows, "n10 / 另表": [], "未登记的结果": rows},
    }
    write_json(directory / "result.json", result)
    params = {"node_id": "a", "table": title, "offset": 1, "limit": 1}
    endpoint = url + "/node-table"
    assert client.get(endpoint, params=params).status_code == 404
    for status in ["失败", "运行中", "已停止", "成功"]:
        write_json(directory / "metadata.json", {**metadata, "kind": "flow", "status": status})
        if status != "成功":
            assert client.get(endpoint, params=params).status_code == 404
    report = client.get(url + "?view=report").json()["result"]
    assert report["tables"] == {}
    assert report["node_outputs"]["a"]["tables"] == [title]
    assert client.get(endpoint, params=params).json() == {"columns": ["顺序", "首行字段", "次行字段"], "rows": rows[1:2], "total": 3}
    assert client.get(endpoint, params={"node_id": "b", "table": "n10 / 另表"}).json() == {"columns": [], "rows": [], "total": 0}
    for invalid in [{"node_id": "b"}, {"node_id": "不存在"}, {"table": "未登记的结果"}, {"table": "n10 / 另表"}]:
        assert client.get(endpoint, params={**params, **invalid}).status_code == 404
    for invalid in [{"offset": -1}, {"limit": 0}, {"limit": 101}]:
        assert client.get(endpoint, params={**params, **invalid}).status_code == 422
