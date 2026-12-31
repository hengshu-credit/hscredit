"""真实工作台入口、同源笔记本连接和跨线程工具回执。"""

from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from hscredit.web import assistant, assistant_jupyter, create_app, jupyter

ORIGIN = "http://127.0.0.1:8765"
AUTH = {"Authorization": "Bearer " + "a" * 24}
LOCAL = {"base_url": ORIGIN, "client": ("127.0.0.1", 9000)}
CHANNEL = "ws://127.0.0.1:8765/jupyter/hscredit-assistant"
TOOL = "hscredit_jupyter"
CONTEXT = {"sessionId": "当前会话", "scope": "本轮"}
READ = {"action": "read", "path": "目录/例子.ipynb", "index": 1}
RUN = {**READ, "action": "run", "revision": "a" * 64}


def _app(tmp_path, monkeypatch, *, local=True):
    app = create_app(tmp_path, token="a" * 24, local_only=local)
    # 用测试 WebSocket 代替 Lab 页面。模拟 DSH 进程启动，保留真正的 MCP 回调。
    monkeypatch.setattr(jupyter, "find_spec", lambda name: None)
    package = tmp_path / "node_modules/@deepseek-ai/dsh-web-app/package.json"
    package.parent.mkdir(parents=True)
    package.touch()
    monkeypatch.setattr(assistant, "_runtime", lambda: tmp_path)
    monkeypatch.setattr(assistant, "_settings", lambda: dict(node="node", key="", model="test", baseUrl=""))
    monkeypatch.setattr(app.state.assistant_web, "open", Mock(return_value="http://127.0.0.1:10001"))
    return app


def _open(client, workspace=True):
    response = client.post("/api/assistant/web", json={"workspace": workspace}, headers=AUTH)
    assert response.status_code == 200
    _, _, _, config, execute = client.app.state.assistant_web.open.call_args.args
    assert TOOL not in config["referenced"]
    names = {tool["name"] for tool in config["tools"]}
    if workspace and client.app.state.jupyter.local_only:
        assert TOOL in names
        assert "HttpOnly" in response.headers["set-cookie"] and "Path=/jupyter/hscredit-assistant" in response.headers["set-cookie"]
    else:
        assert TOOL not in names and "set-cookie" not in response.headers
    return execute


def _connect(client, origin=ORIGIN):
    return client.websocket_connect(CHANNEL, headers={"Origin": origin})


def _join(socket, session_id=CONTEXT["sessionId"]):
    socket.send_text(session_id)
    assert socket.receive_json() == {"ready": True}


@pytest.mark.parametrize("local", [True, False])
def test_only_native_local_workspace_issues_a_scoped_cookie(tmp_path, monkeypatch, local):
    with TestClient(_app(tmp_path, monkeypatch, local=local), **LOCAL) as client:
        assert client.post("/api/assistant/web", json={"workspace": True}).status_code == 401
        assert client.post("/api/assistant/chat", json={"tool": {"name": TOOL, "arguments": READ}}, headers=AUTH).status_code == 400
        _open(client, workspace=False)
        with pytest.raises(WebSocketDisconnect), _connect(client):
            pytest.fail("旧版会话不能打开笔记本连接")
        execute = _open(client)
        assert execute(TOOL, READ)["error"]
        with pytest.raises(WebSocketDisconnect), _connect(client, "http://127.0.0.1:8000"):
            pytest.fail("不允许跨站接入")
        if not local:
            with pytest.raises(WebSocketDisconnect), _connect(client):
                pytest.fail("共享模式不得打开笔记本连接")


@pytest.mark.parametrize(
    "args",
    [
        {**RUN, "index": 0},
        {**RUN, "index": True},
        {**RUN, "count": 21},
        {**RUN, "source": "print(1)"},
        {**RUN, "revision": "旧版本"},
        {**READ, "scope": "伪造"},
        {**READ, "offset": 2, "count": 2},
        {"action": "delete", "index": 1},
        {"action": "save", "path": "样本.ipynb"},
        {"action": "create", "path": "file.py"},
        {"action": "insert", "path": "a.ipynb", "revision": "a" * 64},
        {"action": "list", "path": "D:/目录"},
        {"action": "open", "path": "../其他/文件.ipynb"},
        {"action": "open", "path": "目录\\文件.ipynb"},
        {"action": "open", "path": "%2e%2e/文件.ipynb"},
        {"action": "open", "path": "/文件.ipynb"},
    ],
)
def test_invalid_operation_is_rejected_before_dispatch(args):
    with pytest.raises(ValueError):
        assistant_jupyter._validate(args)


def test_only_the_bound_session_can_reply_and_never_replay(tmp_path, monkeypatch):
    with TestClient(_app(tmp_path, monkeypatch), **LOCAL) as client:
        execute = _open(client)
        with _connect(client) as first, _connect(client) as other:
            _join(first)
            _join(other, "其他会话")
            reading = execute(TOOL, {**READ, "offset": 5000}, CONTEXT)
            request = first.receive_json()
            assert request["scope"] == "本轮" and request["arguments"] == {**READ, "offset": 5000, "count": 1}
            assert execute(TOOL, RUN, CONTEXT).result(timeout=3)["error"]
            other.send_json({"id": request["id"], "result": {"输出": "错误会话"}})
            first.send_json({"id": "未知", "result": {"输出": "过期"}})
            first.send_json({"id": request["id"], "result": {"输出": "42"}})
            assert reading.result(timeout=3) == {"error": False, "result": {"输出": "42"}}
            with _connect(client) as clone:
                _join(clone)
                assert "多个窗口" in execute(TOOL, RUN, CONTEXT).result(timeout=3)["result"]["提示"]
            running = execute(TOOL, RUN, CONTEXT)
            request = first.receive_json()
            assert request["arguments"] == RUN
            first.send_json({"id": request["id"], "error": "已取消运行"})
            assert running.result(timeout=3) == {"error": True, "result": {"提示": "已取消运行"}}
            waiting = execute(TOOL, RUN, CONTEXT)
            first.receive_json()
        assert waiting.result(timeout=3)["error"]


def test_stop_and_timeout_cancel_the_correct_browser_request(tmp_path, monkeypatch):
    with TestClient(_app(tmp_path, monkeypatch), **LOCAL) as client:
        execute = _open(client)
        with _connect(client) as socket:
            _join(socket)
            waiting = execute(TOOL, RUN, CONTEXT)
            request = socket.receive_json()
            assert waiting.cancel()
            assert socket.receive_json() == {"cancel": request["id"]}
            monkeypatch.setattr(assistant_jupyter, "_TIMEOUT", 0.05)
            waiting = execute(TOOL, RUN, CONTEXT)
            request = socket.receive_json()
            assert "超时" in waiting.result(timeout=3)["result"]["提示"]
            assert socket.receive_json() == {"cancel": request["id"]}
