"""Jupyter 终端只能在当前平台的笔记本目录操作普通文件。"""

import json
import re
import shutil
import subprocess
from time import monotonic

import httpx
import pytest
from fastapi import HTTPException
from websockets.sync.client import connect

from hscredit.web import jupyter, launch


def test_terminal_without_node_does_not_fall_back_to_host_shell(monkeypatch, tmp_path):
    monkeypatch.setattr(jupyter.shutil, "which", lambda name: None)
    assert jupyter._terminal_options(tmp_path) == "--ServerApp.terminals_enabled=False"


def test_terminal_start_directory_and_options(tmp_path):
    root = tmp_path.resolve() / "笔记本"
    child = root / "中文 目录"
    child.mkdir(parents=True)
    assert json.loads(jupyter._terminal_request(root, b"")) == {"cwd": str(root)}
    assert json.loads(jupyter._terminal_request(root, json.dumps({"cwd": child.name}))) == {"cwd": str(child)}
    for request in ([], {"cwd": None}, {"cwd": ".."}, {"cwd": "/"}, {"cwd": "D://"}, {"cwd": "不存在"}, {"shell_command": []}, {"extra_env": {}}):
        with pytest.raises(HTTPException) as caught:
            jupyter._terminal_request(root, json.dumps(request))
        assert caught.value.status_code == 400


def _read_prompt(socket, prompt="notebooks>"):
    deadline = monotonic() + 20
    output = ""
    while monotonic() < deadline:
        message = json.loads(socket.recv(timeout=max(0, deadline - monotonic())))
        if message[0] == "stdout":
            output += message[1]
            text = re.sub(r"\x1b\[[0-9;?]*[a-zA-Z]", "", output)
            if prompt in text:
                return text
        assert message[0] != "disconnect", output
    pytest.fail("工作区终端未出现提示符")


def test_jupyter_terminal_workspace_session(tmp_path, monkeypatch):
    node = shutil.which("node")
    if not node or int(subprocess.check_output([node, "-p", "process.versions.node.split('.')[0]"])) < 24:
        pytest.skip("真实终端验证使用 Node.js 24 或更高版本")
    monkeypatch.setenv("HSCREDIT_AI_NODE", node)
    root = tmp_path.resolve() / "本机 平台"
    directory = root / "notebooks" / "数据 分析"
    directory.mkdir(parents=True)
    (directory / "示例.txt").write_text("工作区中文可读", encoding="utf-8")
    (root / "外部.txt").write_text("工作区外的内容", encoding="utf-8")
    server = launch(port=0, data_dir=root, background=True, open_browser=False)
    origin = server.url.rstrip("/")
    try:
        with httpx.Client(base_url=origin, headers={"Origin": origin}, trust_env=False, timeout=60) as client:
            assert client.post("/api/jupyter/session").status_code == 200
            terminals = "/jupyter/api/terminals"
            for invalid in ({"cwd": ".."}, {"shell_command": []}, {"cwd": str(tmp_path)}):
                assert client.post(terminals, json=invalid).status_code == 400
            response = client.post(terminals, json={"cwd": directory.name})
            assert response.status_code in (200, 201), response.text
            name = response.json()["name"]
            route = client.build_request("GET", "/jupyter/terminals/websocket/" + name)
            try:
                with connect(str(route.url.copy_with(scheme="ws")), origin=origin, additional_headers={"Cookie": route.headers["cookie"]}, proxy=None, close_timeout=3) as socket:
                    subdir = "notebooks/数据 分析>"
                    assert "工作区终端" in _read_prompt(socket, subdir)

                    def run(command, prompt="notebooks>"):
                        socket.send(json.dumps(["stdin", command + "\r"]))
                        return _read_prompt(socket, prompt)

                    assert "工作区中文可读" in run("cat 示例.txt", subdir)
                    run("cd ~")
                    for command in ("cd D://", "cd ..", "cd /", "cat ../外部.txt", "touch ../禁止.txt"):
                        text = run(command)
                        assert "工作区" in text and "工作区外的内容" not in text
                    assert "不支持" in run("python")
                    run("touch 测试.txt")
                    assert (root / "notebooks" / "测试.txt").is_file()
                    assert not (root / "禁止.txt").exists()
            finally:
                assert client.delete(terminals + "/" + name).status_code == 204
    finally:
        server.stop()
