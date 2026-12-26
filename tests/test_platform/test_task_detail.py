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
