"""AI 工作区的本机访问、文件操作和版本冲突。"""

import io
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook

from hscredit.web import create_app

_URL = "/api/assistant/files"


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = create_app(tmp_path / "platform", token="x" * 24)
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 9000)) as client:
        client.headers["Authorization"] = "Bearer " + "x" * 24
        yield client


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
