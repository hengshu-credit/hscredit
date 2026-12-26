"""任务运行输出的隔离、断点读取、临时表与正式结果边界。"""

import json

import pandas as pd
from fastapi.testclient import TestClient

from hscredit.web import create_app
from hscredit.web.job_output import LOG_BYTES, PREVIEW_FILE, preview_table, read_output, stage_previews
from hscredit.web.storage import write_json
from hscredit.web.workflows import ReportBundle


def test_display_table_slices_before_copy_and_preserves_headers(monkeypatch):
    from hscredit.web.analysis import display_table

    table = pd.DataFrame({("训练", "样本数"): range(2500)}, index=pd.Index(range(1000, 3500), dtype="object", name="编号"))
    original = pd.DataFrame.copy

    def bounded_copy(frame, *args, **kwargs):
        assert len(frame) <= 2000
        return original(frame, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "copy", bounded_copy)
    headers = {}
    rows = display_table(table, headers=headers)
    assert len(rows) == 2000 and rows[-1] == {"编号": 2999, "训练 / 样本数": 1999}
    assert headers == {"编号": ["编号", ""], "训练 / 样本数": ["训练", "样本数"]}
    assert table.columns.tolist() == [("训练", "样本数")] and len(table) == 2500


def test_managed_result_indexes_charts_without_scanning_tables(tmp_path):
    from hscredit.web.jobs import STAGED_RESULT, read_chart_index, stage_result

    result = {
        "artifacts": ["report.xlsx", "overview.png", "roc.png", "ks.png"],
        "completion_message": "已完成分析",
        "tables": {"大表": [{"特征": "不应载入" * 1000}]},
        "images": [{"title": "概览", "file": "overview.png", "extra": 2}],
        "visuals": {"lr": {"name": "逻辑回归", "images": [{"title": "ROC", "file": "roc.png"}]}, "rf": {"images": [{"title": "KS", "file": "ks.png"}]}},
    }
    expected = [{"title": "概览", "file": "overview.png"}, {"title": "逻辑回归 / ROC", "file": "roc.png"}, {"title": "rf / KS", "file": "ks.png"}]
    outcome = stage_result(tmp_path, {"ok": True, "result": result})
    assert outcome["result"] == {"artifacts": result["artifacts"], "completion_message": result["completion_message"]}
    assert not (tmp_path / "result.json").exists()
    assert read_chart_index(tmp_path) == expected
    (tmp_path / STAGED_RESULT).replace(tmp_path / "result.json")
    # 旧任务或目录损坏时仍能从正式结果读取，绝不泄露其它字段。
    index = tmp_path / "chart-index.json"
    index.write_text("损坏", encoding="utf-8")
    assert read_chart_index(tmp_path) == expected
    index.unlink()
    assert read_chart_index(tmp_path) == expected


def test_preview_only_in_worker_and_does_not_change_result(tmp_path, monkeypatch):
    table = pd.DataFrame({f"列{i}": ["中文" * 200] * 20 for i in range(30)})
    expected = ReportBundle(tmp_path)
    expected.table("测试", table)
    path = tmp_path / PREVIEW_FILE
    assert not path.exists()
    monkeypatch.setattr("hscredit.web.job_output.monotonic", lambda: 100)
    with stage_previews(tmp_path):
        actual = ReportBundle(tmp_path)
        actual.table("测试", table)
        preview_table("跳过密集更新", [{"结果": 1}])
    preview_table("退出工作进程范围", [{"结果": 2}])
    assert actual.result() == expected.result()
    preview = json.loads(path.read_text(encoding="utf-8"))
    assert preview["title"] == "测试" and preview["total"] == 20
    assert len(preview["rows"]) == 10 and len(preview["rows"][0]) == 16
    assert preview["rows"][0]["列0"].endswith("…")
    with stage_previews(tmp_path / "不存在的目录"):
        preview_table("写入失败", [{"结果": 1}])


def test_log_tail_handles_split_utf8_and_large_backlog(tmp_path):
    job = {"kind": "model", "status": "运行中"}
    log = tmp_path / "worker.log"
    data = "阶段一\n进度".encode()
    log.write_bytes(data[:-1])
    first = read_output(tmp_path, job, 0, "")
    log.write_bytes(data)
    second = read_output(tmp_path, job, first["offset"], "")
    assert first["text"] + second["text"] == data.decode()
    assert second["offset"] == len(data) and not second["reset"]
    log.write_bytes(b"a" * (LOG_BYTES * 5) + data)
    last = read_output(tmp_path, job, second["offset"], "")
    assert last["reset"] and last["text"].endswith(data.decode())
    assert len(last["text"].encode()) == LOG_BYTES
    log.write_bytes("字".encode() * LOG_BYTES)
    assert read_output(tmp_path, job, 0, "")["text"] == "字" * (LOG_BYTES // 3)
    log.write_bytes(data)
    assert read_output(tmp_path, job, last["offset"], "")["text"] == data.decode()


def test_output_is_opt_in_private_to_job_and_preview_ends_with_task(tmp_path, monkeypatch):
    app = create_app(tmp_path, token="test-output-token")
    workspace = app.state.workspace
    monkeypatch.setattr(app.state.jobs, "enqueue", lambda _: None)
    dataset = workspace.add_dataset(pd.DataFrame({"评分": [1, 2, 3]}), "数据")
    with TestClient(app) as client:
        client.headers["Authorization"] = "Bearer test-output-token"
        body = {"kind": "explore", "dataset_id": dataset["id"], "feature": "评分"}
        job, other = [client.post("/api/jobs", json=body).json()["id"] for _ in range(2)]
        url = f"/api/jobs/{job}"
        state = url + "/progress"
        workspace.update("jobs", job, status="运行中")
        directory = workspace.path("jobs", job)
        (directory / "worker.log").write_bytes("第一步\n".encode())
        write_json(directory / PREVIEW_FILE, {"title": "测试", "rows": [{"字段": "评分"}]})
        write_json(directory / "result.json", {"tables": {"未发布": []}})
        assert "output" not in client.get(state).json()
        assert "output" not in client.get("/api/jobs").json()[0]
        assert "result" not in client.get(url).json()
        assert client.get(url + "/files/worker.log").status_code == 404
        assert client.get(url + "/files/" + PREVIEW_FILE).status_code == 404
        assert client.get(state + "?offset=-1").status_code == 422
        first = client.get(state + "?offset=0").json()["output"]
        assert first["text"] == "第一步\n" and first["preview"]["title"] == "测试"
        assert not client.get(f"/api/jobs/{other}/progress?offset=0").json()["output"]
        with (directory / "worker.log").open("ab") as stream:
            stream.write("第二步".encode())
        update = client.get(state, params={key: first[key] for key in ("offset", "preview_version")}).json()["output"]
        assert update["text"] == "第二步" and "preview" not in update
        for status in ("停止中", "已停止", "失败", "成功"):
            workspace.update("jobs", job, status=status, artifacts=["report.xlsx", "model.joblib"])
            output = client.get(state + "?offset=0").json()["output"]
            assert output["text"].endswith("第二步") and "preview" not in output
            assert output.get("workbooks") == (["report.xlsx"] if status == "成功" else None)
        client.headers.pop("Authorization")
        assert client.get(state + "?offset=0").status_code == 401
