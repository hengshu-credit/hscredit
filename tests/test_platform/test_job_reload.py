"""开发模式重载只接管同一监控进程创建的任务，不重新训练或误停其他进程。"""

import json
import os
import sys
from types import SimpleNamespace

import pandas as pd
import psutil
import pytest
from fastapi.testclient import TestClient

from hscredit.web import dev
from hscredit.web.jobs import JobManager
from hscredit.web.storage import write_json
from tests.test_platform.test_job_stop import wait_until


@pytest.fixture
def reload_app(tmp_path, monkeypatch):
    script = tmp_path / "worker.py"
    script.write_text(
        """import json, os, time
from pathlib import Path
with Path("starts").open("a") as output:
    output.write(os.environ["HSCREDIT_PLATFORM_PARENT_PID"]+"\\n")
Path("result.pending").write_text(json.dumps({"artifacts":[],"tables":{"结果":[{"值":1}]}}))
Path("ready").touch()
for _ in range(1500):
    if Path("finish").exists():
        break
    time.sleep(.02)
Path("outcome.json").write_text(json.dumps({"ok":True,"result":{"artifacts":[]},"staged":True}))
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("HSCREDIT_PLATFORM_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("HSCREDIT_PLATFORM_TOKEN", raising=False)
    monkeypatch.setattr(dev, "multiprocessing", SimpleNamespace(parent_process=lambda: psutil.Process()))
    monkeypatch.setattr(dev, "sys", SimpleNamespace(argv=["uvicorn", "--reload"]))
    monkeypatch.setattr(JobManager, "_command", lambda self, key: [sys.executable, str(script), key])

    def client():
        app = dev.create_dev_app()
        app.state.jobs.max_concurrent_jobs = 1
        return TestClient(app)

    return client


def _submit(client):
    data = client.app.state.workspace.add_dataset(pd.DataFrame({"x": [1, 2]}), "开发重载")
    return client.post("/api/jobs", json={"kind": "explore", "dataset_id": data["id"], "feature": "x"}).json()["id"]


def _job(client, key):
    return client.get(f"/api/jobs/{key}").json()


def test_reload_adopts_running_job_then_releases_slot_and_preserves_cancellation(reload_app, tmp_path):
    with reload_app() as client:
        first = _submit(client)
        directory = tmp_path / "jobs" / first
        wait_until((directory / "ready").exists)
        running = _job(client, first)
        second = _submit(client)
        assert _job(client, second)["status"] == "排队中"
    assert (directory / "result.pending").exists()
    with reload_app() as client:
        wait_until(lambda: client.app.state.jobs.processes.get(first))
        assert _job(client, first)["worker_pid"] == running["worker_pid"]
        assert _job(client, second)["status"] == "排队中"
        (directory / "finish").touch()
        wait_until(lambda: _job(client, first)["status"] == "成功")
        final = _job(client, first)
        assert final["result"]["tables"]["结果"] == [{"值": 1}]
        assert final["started_at"] == running["started_at"]
        assert (directory / "starts").read_text().splitlines() == [str(os.getpid())]
        wait_until((tmp_path / "jobs" / second / "ready").exists)
        pid = _job(client, second)["worker_pid"]
    with reload_app() as client:
        assert _job(client, first) == final
        assert client.post(f"/api/jobs/{second}/stop").status_code == 202
        wait_until(lambda: _job(client, second)["status"] == "已停止")
        assert not psutil.pid_exists(pid)
        assert "result" not in _job(client, second)
        assert (directory / "worker.log").read_text("utf-8").count("100%") == 1


@pytest.mark.parametrize("phase", ["已完成", "已改名", "停止中", "无完成清单"])
def test_reload_between_process_exit_and_publish(reload_app, tmp_path, phase):
    with reload_app() as client:
        key = _submit(client)
        directory = tmp_path / "jobs" / key
        wait_until((directory / "ready").exists)
        process = client.app.state.jobs.processes[key]
    (directory / "finish").touch()
    assert process.wait(timeout=10) == 0
    if phase == "已改名":
        (directory / "result.pending").replace(directory / "result.json")
    elif phase == "停止中":
        client.app.state.workspace.update("jobs", key, status="停止中")
    elif phase == "无完成清单":
        (directory / "outcome.json").unlink()
    with reload_app() as client:
        expected = {"停止中": "已停止", "无完成清单": "失败"}.get(phase, "成功")
        wait_until(lambda: _job(client, key)["status"] == expected)
        assert ("result" in _job(client, key)) == (expected == "成功")
        assert not (directory / "result.pending").exists()
        assert len((directory / "starts").read_text().splitlines()) == 1


@pytest.mark.parametrize("mismatch", ["监控进程", "计算进程", "命令"])
def test_reload_never_attaches_unrelated_process(reload_app, tmp_path, mismatch, monkeypatch):
    with reload_app() as client:
        key = _submit(client)
        directory = tmp_path / "jobs" / key
        wait_until((directory / "ready").exists)
        process = client.app.state.jobs.processes[key]
    try:
        path = directory / "metadata.json"
        job = json.loads(path.read_text("utf-8"))
        if mismatch == "监控进程":
            job["dev_supervisor"][1] -= 1
        elif mismatch == "计算进程":
            job["worker_created"] -= 1
        else:
            monkeypatch.setattr(JobManager, "_command", lambda self, job: [sys.executable, "other.py", job])
        job["status"] = "停止中"
        write_json(path, job)
        with reload_app() as client:
            wait_until(lambda: _job(client, key)["status"] == "失败")
            assert process.poll() is None
            assert len((directory / "starts").read_text().splitlines()) == 1
    finally:
        (directory / "finish").touch()
        process.wait(timeout=10)
