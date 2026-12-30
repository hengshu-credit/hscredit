"""AI 工作区的本机访问、文件操作和版本冲突。"""

import io
import os
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook

from hscredit.web import create_app
from hscredit.web import assistant_files

_URL = "/api/assistant/files"


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = create_app(tmp_path / "platform", token="x" * 24)
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 9000)) as client:
        client.headers["Authorization"] = "Bearer " + "x" * 24
        yield client


def test_workspace_creation_time_uses_birth_time_not_unix_change_time(monkeypatch):
    sample = SimpleNamespace(st_ctime=1710000000, st_birthtime=1600000000)
    assert assistant_files._creation_time(sample) == datetime.fromtimestamp(sample.st_birthtime, timezone.utc).isoformat()
    del sample.st_birthtime
    monkeypatch.setattr(assistant_files, "os", SimpleNamespace(name="posix"))
    assert assistant_files._creation_time(sample) is None
    monkeypatch.setattr(assistant_files, "os", SimpleNamespace(name="nt"))
    assert assistant_files._creation_time(sample) == datetime.fromtimestamp(sample.st_ctime, timezone.utc).isoformat()


def test_workspace_file_times_and_sizes(files):
    root = Path(files.get(_URL).json()["directory"])
    folder = root / "中文目录"
    folder.mkdir()
    report = root / "概况.txt"
    report.write_bytes("概况".encode("utf8"))
    os.utime(report, (1600000000, 1600000000))
    rows = files.get(_URL).json()["items"]
    assert len(rows) == 2
    for path, entry in zip((folder, report), rows):
        info = path.stat()
        birth = getattr(info, "st_birthtime", info.st_ctime if os.name == "nt" else None)
        assert entry["created"] == (datetime.fromtimestamp(birth, timezone.utc).isoformat() if birth else None)
        assert entry["modified"] == datetime.fromtimestamp(info.st_mtime, timezone.utc).isoformat()
        assert entry["size"] == (None if path.is_dir() else 6)
        assert entry["folder"] is path.is_dir()
    assert files.get(_URL, params={"path": report.name}).json()["created"] == rows[1]["created"]


def test_workspace_file_lifecycle_and_external_edits(files):
    root = Path(files.get(_URL).json()["directory"])
    assert root == Path.cwd().resolve() / "hscredit-ai-workspace"
    assert files.post(_URL, json={"action": "mkdir", "path": "资料"}).status_code == 200
    name = "资料/报告.txt"
    uploaded = {"file": ("报告.txt", "第一行\r\n第二行".encode("utf-8-sig"))}
    entry = files.post(_URL + "/upload", files=uploaded, data={"path": "资料"}).json()
    assert files.post(_URL + "/upload", files=uploaded, data={"path": "资料"}).status_code == 409
    assert files.get(_URL, params={"path": "资料"}).json()["items"] == [entry]
    assert files.get(_URL, params={"path": name}).json()["text"] == "第一行\r\n第二行"
    edit = {"action": "save", "path": name, "text": "结果\n通过", "version": entry["version"]}
    latest = files.post(_URL, json=edit).json()
    assert files.get(_URL + "/download", params={"path": name}).content == "结果\r\n通过".encode("utf-8-sig")
    assert files.post(_URL, json=edit).status_code == 409
    folder = files.get(_URL).json()["items"][0]
    assert files.post(_URL, json={"action": "delete", "path": "资料", "version": folder["version"]}).status_code == 400
    moved = files.post(_URL, json={"action": "move", "path": name, "version": latest["version"], "target": "新文件.txt"}).json()
    assert (root / moved["path"]).is_file()
    assert files.post(_URL, json={"action": "delete", "path": moved["path"], "version": moved["version"]}).status_code == 200
    assert not (root / moved["path"]).exists()


def test_workspace_preview_and_large_text(files):
    book = Workbook()
    book.active.append(["字段", "样本数"])
    book.active.append(["评分", 100])
    stream = io.BytesIO()
    book.save(stream)
    assert files.post(_URL + "/upload", files={"file": ("报表.xlsx", stream.getvalue())}).status_code == 200
    assert files.get(_URL, params={"path": "报表.xlsx"}).json()["rows"] == [["字段", "样本数"], ["评分", "100"]]
    entry = files.post(_URL + "/upload", files={"file": ("大文件.txt", ("衡" * 350000).encode())}).json()
    assert files.get(_URL, params={"path": entry["path"]}).json()["partial"]
    assert files.post(_URL, json={"action": "save", "path": entry["path"], "version": entry["version"], "text": "截断"}).status_code == 400


def test_workspace_preview_uses_one_visible_sheet_at_a_time(files):
    book = Workbook()
    book.active.title = "目录"
    book.active.append(["数据集", "字段数"])
    book.create_sheet("底稿").sheet_state = "hidden"
    detail = book.create_sheet("字段 & 说明+")
    detail.append(["字段", "说明", "=1+1"])
    detail.append(["评分", "甲" * 501])
    detail.cell(row=100, column=30, value="边界")
    detail.cell(row=101, column=31, value="不可预览")
    stream = io.BytesIO()
    book.save(stream)
    path = "总览.xlsx"
    assert files.post(_URL + "/upload", files={"file": (path, stream.getvalue())}).status_code == 200
    first = files.get(_URL, params={"path": path}).json()
    assert first["sheets"] == ["目录", detail.title] and first["sheet"] == "目录"
    assert first["rows"] == [["数据集", "字段数"]]
    second = files.get(_URL, params={"path": path, "sheet": detail.title}).json()
    assert second["sheet"] == detail.title and second["sheets"] == first["sheets"]
    assert len(second["rows"]) == 100 and len(second["rows"][-1]) == 30
    assert second["rows"][-1][-1] == "边界"
    assert second["rows"][0][:3] == ["字段", "说明", ""]
    assert second["rows"][1][:2] == ["评分", "甲" * 500]
    for name in ("底稿", "不存在"):
        assert files.get(_URL, params={"path": path, "sheet": name}).status_code == 400
    assert files.get(_URL + "/download", params={"path": path}).content == stream.getvalue()


def test_workspace_published_names_use_only_server_titles(files, tmp_path):
    for basename, title in (("数据集总览.xlsx", "数据集总览"), ("综合工作簿.xlsx", "综合工作簿"), ("用户输入.xlsx", "分箱统计"), ("数据集总览.png", "分箱图")):
        source = tmp_path / basename
        source.write_bytes(b"test")
        published = files.app.state.publish_assistant_file(source)
        assert published.startswith(title + "-") and published.endswith(source.suffix)
        assert files.get(_URL + "/download", params={"path": published}).content == b"test"


def test_workspace_boundaries(files):
    assert files.get(_URL, headers={"Authorization": ""}).status_code == 401
    assert files.get(_URL, headers={"Host": "example.org"}).status_code == 403
    assert files.post(_URL, json={"action": "create", "path": "test"}, headers={"Origin": "https://example.org"}).status_code == 403
    for name in ("../profile", "a/../b", "/root", "a//b", "C:/test", "a\\b", "NUL", "file:stream", "文件."):
        assert files.post(_URL, json={"action": "create", "path": name}).status_code == 400
    root = Path(files.get(_URL).json()["directory"])
    private = root.parent / "private.txt"
    private.write_text("不可读取", encoding="utf8")
    os.link(private, root / "link.txt")
    assert files.get(_URL).json()["items"] == []
    assert files.get(_URL + "/download", params={"path": "link.txt"}).status_code == 400
    if os.name != "nt":
        (root / "junction").symlink_to(root.parent, target_is_directory=True)
        assert files.get(_URL, params={"path": "junction/private.txt"}).status_code == 400
    assert files.post("/api/assistant/web", json={"restart": True}).status_code == 400
