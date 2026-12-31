"""使用真实 DSH 和 MCP 握手，模型和外接 MCP 服务由本机模拟。由启用 Node 的 CI 单独执行。"""

import json
import os
import socket
from base64 import b64encode
from contextlib import closing, contextmanager
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from hscredit.web import create_app
from hscredit.web.assistant_skill_sources import SKILL_NAMES

_GLOBAL_SKILLS = {*SKILL_NAMES, "hsflow", "hsguide"}
_NATIVE_MODES = ["standard", "chat", "ptc", "minimal", "cordis"]


@pytest.fixture(autouse=True)
def _service_directory(tmp_path, monkeypatch):
    """真实 DSH 测试始终使用本次用例自己的平台启动目录。"""
    directory = tmp_path / "启动服务"
    directory.mkdir()
    monkeypatch.chdir(directory)


def test_native_workspace_directory_and_presets(tmp_path, monkeypatch):
    """公共工作区使用服务启动位置，保留原生预设和文件预览，不向工作区公开配置目录。"""
    for key in ("HSCREDIT_AI_API_KEY", "DEEPSEEK_API_KEY", "HSCREDIT_AI_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
    app = create_app(tmp_path)
    root = Path.cwd().resolve() / "hscredit-ai-workspace"
    assert app.state.assistant_workspace == root
    monkeypatch.chdir(tmp_path)
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 8000)) as client:
        response = client.post("/api/assistant/web", json={"workspace": True})
        assert response.status_code == 200
        url = response.json()["url"]
        with httpx.Client(base_url=url.split("?")[0], follow_redirects=True, trust_env=False, timeout=30) as browser:
            assert browser.get(url).status_code == 200
            market = browser.get("/dsh-market/status").json()
            assert market["version"] == "1.89.1"
            assert market["policy"]["sponsors"] is False and market["policy"]["submitUrl"] is False
            assert market["anonymousCount"] is False and market["restart"] is False
            assert market["sidebarEntry"] is False
            entries = browser.get("/dsh-market/entry-visibility").json()
            assert entries["pluginsTab"] is True and entries["settingsSection"] is False
            installed = browser.get("/dsh-market/installed").json()
            for package in ("dshmarket", "dsh-hscredit-context"):
                assert package in installed["present"]
                assert installed["activation"][package]["state"] == "live"

            def rpc(method, **args):
                message = {"type": "client-request", "rpcId": str(uuid4()), "method": method, "payload": {"args": args}}
                return browser.post("/api/" + method, json=message).json()["result"]

            default = rpc("workspace/initializeDefault")["value"]["workspace"]
            assert Path(default["path"]) == root and default["title"] == "default-workspace"
            assert not list(root.iterdir())
            folder = root / "分析"
            folder.mkdir()
            assert Path(rpc("workspace/create", request={"path": str(folder)})["value"]["workspace"]["path"]) == folder
            assert rpc("workspace/initializeDefault")["value"]["workspace"]["workspaceId"] == default["workspaceId"]
            home = tmp_path / "assistant/workspace/home"
            assert not rpc("workspace/create", request={"path": str(home)})["ok"]
            session = rpc("session/create", request={})["value"]
            assert session["agentPreset"] == "standard"
            sid = session["sessionId"]
            # 使用 DSH 原生分享管理接口。未配置 Relay 时只允许查询，不应产生本地伪链接。
            assert rpc("liveshareShares/list")["value"]["shares"] == []
            refused = rpc("liveshareShares/create", request={"sessionId": sid, "sessionMode": "view", "ttlMinutes": 60})
            assert not refused["ok"] and refused["error"]["code"] == "liveshareShares/relay-url-required"
            assert rpc("liveshareShares/list")["value"]["shares"] == []
            (folder / "核对.txt").write_text("当前工作区", encoding="utf-8")
            (root.parent / "其他.txt").write_text("不应返回", encoding="utf-8")
            assert rpc("workspaceFiles/read", workspaceFileScopeId=sid, path="分析/核对.txt", range={})["value"]["text"] == "当前工作区"
            for blocked in ["../其他.txt", str(home / "hscredit.patch.yml")]:
                assert not rpc("workspaceFiles/read", workspaceFileScopeId=sid, path=blocked, range={})["ok"]
            if os.name != "nt":
                (root / "链接").symlink_to(root.parent / "其他.txt")
                assert not rpc("workspaceFiles/read", workspaceFileScopeId=sid, path="链接", range={})["ok"]

            roster = rpc("agentPresets/list")["value"]["presets"]
            assert [row["id"] for row in roster] == _NATIVE_MODES
            assert all(not row.get("broken") for row in roster)
            for row in roster:
                assert rpc("agentPresets/select", agentId=sid, agentPreset=row["id"])["value"] == row["id"]
                assert rpc("agentPresets/composed", agentId=sid)["value"] == row["id"]
                skills = rpc("skills/list", request={"sessionId": sid})["value"]["skills"]
                # skills/list 即原生 / 菜单的数据源。返回项只额外标识是否也可由模型主动调用。
                names = [entry["name"] for entry in skills]
                assert all(names.count(name) == 1 for name in _GLOBAL_SKILLS), (row["id"], names)
                assert _GLOBAL_SKILLS <= {entry["name"] for entry in skills if entry["modelInvocable"]}
        previous = app.state.assistant_web.processes["workspace"]
        restarted = client.post("/api/assistant/web", json={"workspace": True, "restart": True})
        assert restarted.status_code == 200
        assert previous.process.poll() is not None
        assert app.state.assistant_web.processes["workspace"] is not previous
        assert (folder / "核对.txt").read_text(encoding="utf-8") == "当前工作区"


def test_workspace_context_bundle_hot_switch(tmp_path, monkeypatch):
    """同一原生页面反复停用和启用整包，验证实际会话、工具、技能和冷启动。"""
    for key in ("HSCREDIT_AI_API_KEY", "DEEPSEEK_API_KEY", "HSCREDIT_AI_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
    name = "dsh-hscredit-context"
    home = tmp_path / "assistant/workspace/home"
    profile = home / "profiles/web/package.json"
    app = create_app(tmp_path)
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 8000)) as client:
        for restart in (False, True):
            response = client.post("/api/assistant/web", json={"workspace": True, "restart": restart})
            assert response.status_code == 200
            url = response.json()["url"]
            with httpx.Client(base_url=url.split("?")[0], follow_redirects=True, trust_env=False, timeout=30) as browser:
                assert browser.get(url).status_code == 200

                def rpc(method, **args):
                    message = {"type": "client-request", "rpcId": str(uuid4()), "method": method, "payload": {"args": args}}
                    return browser.post("/api/" + method, json=message).json()["result"]

                def check(enabled):
                    bundles = rpc("pluginManager/listBundles")["value"]
                    plugin = next(entry for entry in bundles if entry["name"] == name)
                    assert plugin["installed"] and plugin["enabled"] is enabled and not plugin.get("error")
                    if enabled:
                        logo = browser.get(f"/plugins/{name}/assets/hscredit-logo.svg")
                        assert logo.status_code == 200 and logo.headers["content-type"].startswith("image/svg+xml")
                        icon = "data:image/svg+xml;base64," + b64encode(logo.content).decode("ascii")
                        connector = next(row for row in plugin["rows"] if row["rowId"] == "hscredit-connector")
                        assert plugin["meta"]["icon"] == connector["meta"]["icon"] == icon
                    presets = rpc("agentPresets/list")["value"]["presets"]
                    assert all(not row.get("broken") for row in presets)
                    assert [row["id"] for row in presets] == _NATIVE_MODES
                    probe = rpc("mcpManager/probe", name="hscredit")
                    if enabled:
                        assert "hscredit_guide" in probe["value"]["toolNames"]
                    else:
                        assert not probe["ok"] and "unknown server" in probe["error"]["message"]
                    assert browser.post("/api/hscredit/history-file", json={}).status_code == (400 if enabled else 404)
                    assert browser.get("/api/michengai/dsh-skills-manager/sidebar-entry").status_code == (200 if enabled else 404)
                    skills = rpc("skills/list", request={"sessionId": sid})["value"]["skills"]
                    assert any(skill["name"] == "hsbin" for skill in skills) is enabled
                    assert rpc("workspaceFiles/read", workspaceFileScopeId=sid, path=str(profile), range={})["ok"] is False

                sid = rpc("session/create", request={})["value"]["sessionId"]
                check(not restart)
                if not restart:
                    assert rpc("settings/update", ns="agent-preset-registry", patch={"selectedDefault": "chat"})["ok"]
                for enabled in ([True] if restart else [False, True, False]):
                    result = rpc("pluginManager/setBundleEnabled", name=name, enabled=enabled)["value"]
                    assert result["application"] == "applied" and result["changed"] and not result["warnings"]
                    check(enabled)
                    if not restart:
                        expected = "chat"
                        # DSH 先确认插件变更，再异步广播默认模式的设置更新。
                        deadline = monotonic() + 10
                        while True:
                            roster = rpc("agentPresets/list")["value"]["presets"]
                            if [row["id"] for row in roster if row["isDefault"]] == [expected]:
                                break
                            assert monotonic() < deadline, roster
                            sleep(0.05)
                        created = rpc("session/create", request={})
                        assert created["ok"] and created["value"]["agentPreset"] == expected, created
            if not restart:
                # 模拟旧安装在关闭插件后升级。已安装目录仍应有重新打开的入口。
                manifest = json.loads(profile.read_text(encoding="utf-8"))
                assert name not in manifest["dsh"]["profile"]["bundles"]
                manifest["hscreditWebDefaults"] = 2
                del manifest["dependencies"][name]
                profile.write_text(json.dumps(manifest), encoding="utf-8")


def test_workspace_native_prompt_after_disabling_context(tmp_path, monkeypatch):
    """关闭插件后，原会话可用原生预设提问。向上探测项目根目录不能越过文件边界或中止请求。"""

    def disable(rpc, sid):
        change = rpc("pluginManager/setBundleEnabled", name="dsh-hscredit-context", enabled=False)
        assert change["application"] == "applied" and change["changed"]
        assert rpc("agentPresets/composed", agentId=sid) == "standard"
        assert not any(row["name"] == "hsbin" for row in rpc("skills/list", request={"sessionId": sid})["skills"])

    with _mock_model(monkeypatch, actions=[lambda body: None]) as (requests, answered):
        with TestClient(create_app(tmp_path), base_url="http://127.0.0.1", client=("127.0.0.1", 8000)) as client:
            _native_prompt(client, "请检查当前对话。", binding={"workspace": True}, prepare=disable)
            assert answered.wait(30)
            assert "Time sampled while preparing turn " not in str(requests[0][2]["messages"])
            names = {item["function"]["name"] for item in requests[0][2]["tools"]}
            assert names and not any(name.startswith("mcp__hscredit__") for name in names)


def test_native_web_profile_starts_reuses_and_shuts_down(tmp_path, monkeypatch):
    """原生界面在未提供模型密钥时也能启动，启动地址不会写到测试日志。"""
    for key in ("HSCREDIT_AI_API_KEY", "DEEPSEEK_API_KEY", "HSCREDIT_AI_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
    app = create_app(tmp_path)
    dataset = app.state.workspace.add_dataset(pd.DataFrame({"评分": [1, 2, 3], "FPD": [0, 1, 0]}), "验证")
    payload = {"dataset_id": dataset["id"], "revision": 1}
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 8000)) as client:
        response = client.post("/api/assistant/web", json=payload)
        assert response.status_code == 200
        url = response.json()["url"]
        assert client.post("/api/assistant/web", json=payload).json()["url"] == url
        route = urlsplit(url)
        assert route.hostname == "127.0.0.1" and route.port
        with httpx.Client(follow_redirects=True, trust_env=False) as browser:
            page = browser.get(url)
            assert page.status_code == 200 and "html" in page.headers["content-type"]
        root = tmp_path / "assistant" / (dataset["id"] + "-1") / "home"
        assert "dshmarket" not in (root / "profiles/web/package.json").read_text(encoding="utf-8")
        assert "dsh-experimental-liveshare" not in (root / "profiles/web/package.json").read_text(encoding="utf-8")
        assert not (root / "dsh-market/policy.json").exists()
        assert (root / "node_modules/dsh-hscredit-context/client.js").is_file()
        for name, operation in [("hsbin", "feature_bin_stats"), ("hsrule", "rule_report"), ("hsselect", "selector_fit")]:
            assert operation in (root / "hscredit-skills" / name / "SKILL.md").read_text(encoding="utf-8")
        canvas = (root / "hscredit-skills/hsflow/SKILL.md").read_text(encoding="utf-8")
        assert all("hscredit_flow_" + op in canvas for op in ["operator", "template", "save", "run", "result"])
        guide = (root / "hscredit-skills/hsguide/SKILL.md").read_text(encoding="utf-8")
        assert "hscredit_guide" in guide
    with socket.socket() as probe:
        probe.settimeout(2)
        assert probe.connect_ex((route.hostname, route.port)) != 0


@contextmanager
def _mock_model(monkeypatch, *, guide=False, target=None, connector=False, actions=None, failures=None):
    requests = []
    answered = Event()

    class Model(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers.get("Authorization"), body))
            if failures and len(requests) in failures:
                status, delay = failures[len(requests)]
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("x-request-id", "test-request")
                if delay is not None:
                    self.send_header("Retry-After", str(delay))
                self.end_headers()
                self.wfile.write(b'{"message":"resource pool tpm exhausted","code":"8"}')
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def send(delta, finish=None):
                chunk = {"id": "chatcmpl-sample", "object": "chat.completion.chunk", "created": 1700000000, "model": body["model"], "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())

            send({"role": "assistant"})
            if actions is not None:
                step = len(requests) - 1
                action = actions[step](body) if step < len(actions) else None
                if action:
                    name, args = action
                    fn = {"name": "skill" if name == "skill" else "mcp__hscredit__hscredit_" + name, "arguments": json.dumps(args, ensure_ascii=False)}
                    send({"tool_calls": [{"index": 0, "id": f"call_{step}", "type": "function", "function": fn}]})
                    send({}, "tool_calls")
                else:
                    send({"content": "已核对。"})
                    send({}, "stop")
            elif connector and len(requests) == 1:
                fn = {"name": "mcp__demo__welcome", "arguments": "{}"}
                send({"tool_calls": [{"index": 0, "id": "call_demo", "type": "function", "function": fn}]})
                send({}, "tool_calls")
            elif target is not None and len(requests) == 2:
                fn = {"name": "mcp__hscredit__hscredit_target", "arguments": json.dumps(target)}
                send({"tool_calls": [{"index": 0, "id": "call_target", "type": "function", "function": fn}]})
                send({}, "tool_calls")
            elif target is not None or connector:
                send({"content": "已核对。"})
                send({}, "stop")
            elif guide and len(requests) == 1:
                fn = {"name": "mcp__hscredit__hscredit_guide", "arguments": json.dumps({"query": "分箱"})}
                send({"tool_calls": [{"index": 0, "id": "call_guide", "type": "function", "function": fn}]})
                send({}, "tool_calls")
            elif guide:
                send({"content": "已查到分箱步骤。"})
                send({}, "stop")
            elif len(requests) == 1:
                args = {"skill": "hsrule", "operation": "rule_report", "features": ["评分"], "target": "FPD", "operator": ">", "threshold": 2}
                fn = {"name": "mcp__hscredit__hscredit_run_skill", "arguments": json.dumps(args, ensure_ascii=False)}
                send({"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": fn}]})
                send({}, "tool_calls")
            elif len(requests) in {3, 4, 5}:
                # 真实 Harness 顺序调用三个 MCP 方法，后一步必须读到上一步生成的节点与端口。
                if len(requests) == 3:
                    action = "template"
                    args = {"kind": "classification", "features": ["评分"], "target": "FPD"}
                elif len(requests) == 4:
                    action = "validate"
                    args = {"graph": json.loads(body["messages"][-1]["content"])["graph"]}
                else:
                    action = "save"
                    args = {"name": "助手生成的画布", "graph": json.loads(requests[3][2]["messages"][-1]["content"])["graph"]}
                fn = {"name": "mcp__hscredit__hscredit_flow_" + action, "arguments": json.dumps(args, ensure_ascii=False)}
                send({"tool_calls": [{"index": 0, "id": "call_" + action, "type": "function", "function": fn}]})
                send({}, "tool_calls")
            elif len(requests) == 6:
                send({"content": "已保存画布。"})
                send({}, "stop")
            else:
                send({"content": "规则"})
                send({"content": "已评估。"})
                send({}, "stop")
            self.wfile.write(b"data: [DONE]\n\n")
            if len(requests) == (len(actions) if actions is not None else 4 if target is not None else 2):
                answered.set()

    with ThreadingHTTPServer(("127.0.0.1", 0), Model) as endpoint:
        worker = Thread(target=endpoint.serve_forever, daemon=True)
        worker.start()
        try:
            monkeypatch.setenv("HSCREDIT_AI_BASE_URL", f"http://127.0.0.1:{endpoint.server_port}/v1")
            monkeypatch.setenv("HSCREDIT_AI_API_KEY", "local-test-token")
            monkeypatch.setenv("HSCREDIT_AI_MODEL", "test-risk-model")
            yield requests, answered
        finally:
            endpoint.shutdown()
            worker.join()


def test_harness_discovers_tools_and_returns_skill_summary(tmp_path, monkeypatch):
    with _mock_model(monkeypatch) as (requests, _), TestClient(create_app(tmp_path)) as client:
        frame = pd.DataFrame({"评分": [1, 2, 3, 4, 5], "FPD": [0, 1, 1, 1, 0], "客户": ["明细不能发送"] * 5})
        dataset = client.app.state.workspace.add_dataset(frame, "单元测试")
        payload = {"dataset_id": dataset["id"], "revision": 1, "messages": [{"role": "user", "content": "评估评分大于 2 的规则"}]}
        status = client.get("/api/assistant").json()
        assert status["ready"], status["message"]
        response = client.post("/api/assistant/chat", json=payload)
        events = [json.loads(line) for line in response.iter_lines()]
        assert events[-1] == {"type": "done"}, events
        assert [e["type"] for e in events[:2]] == ["tool_start", "tool_result"]
        assert events[1]["name"] == "hscredit_run_skill" and not events[1]["error"]
        assert "".join(e["text"] for e in events if e["type"] == "delta") == "规则已评估。"
        assert len(requests) == 2
        for path, token, body in requests:
            assert path == "/v1/chat/completions" and token == "Bearer local-test-token"
            assert body["model"] == "test-risk-model"
            assert "明细不能发送" not in str(body) and "local-test-token" not in str(body)
            names = {tool["function"]["name"] for tool in body["tools"]}
            workspace_only = {"mcp__hscredit__hscredit_datasets", "mcp__hscredit__hscredit_recent_jobs", "mcp__hscredit__hscredit_export_skill", "mcp__hscredit__hscredit_export_workbook"}
            assert names.isdisjoint(workspace_only)
            assert names | workspace_only == {"mcp__hscredit__" + item["name"] for item in status["tools"]}
        receipt = requests[-1][2]["messages"][-1]
        assert receipt["role"] == "tool"
        assert json.loads(receipt["content"]) == events[1]["result"]
        hit = events[1]["result"]["规则效果"][0]
        assert hit["样本总数"] == 3 and hit["坏样本数"] == 2 and hit["坏样本率"] == pytest.approx(2 / 3)
        payload["messages"] = [{"role": "user", "content": "用评分预测 FPD，创建并保存逻辑回归流程画布，先不运行。"}]
        response = client.post("/api/assistant/chat", json=payload)
        events = [json.loads(line) for line in response.iter_lines()]
        assert events[-1] == {"type": "done"}, events
        receipts = [event for event in events if event["type"] == "tool_result"]
        assert [r["name"] for r in receipts] == ["hscredit_flow_template", "hscredit_flow_validate", "hscredit_flow_save"]
        assert not any(r["error"] for r in receipts)
        assert len(requests) == 6 and "hscredit_flow_validate" in str(requests[2][2]["messages"])
        stored = client.get("/api/flows/" + receipts[-1]["result"]["flow_id"]).json()
        assert stored["name"] == "助手生成的画布" and stored["revision"] == 1 and not stored["job_id"]
        assert [n["op"] for n in stored["graph"]["nodes"]] == ["pandas_frame", "label_definition", "field_set", "split_stratified", "LogisticRegression", "evaluate_report"]


def _native_prompt(client, question, *followups, binding=None, preset=None, prepare=None, after=None):
    """使用原生 Web 与浏览器一致的会话接口，独立验证其预设、技能与 MCP 连接。"""
    response = client.post("/api/assistant/web", json=binding or {})
    assert response.status_code == 200
    url = response.json()["url"]
    with httpx.Client(base_url=url.split("?")[0], follow_redirects=True, trust_env=False, timeout=30) as browser:
        assert browser.get(url).status_code == 200

        def rpc(method, **args):
            message = {
                "type": "client-request",
                "rpcId": str(uuid4()),
                "method": method,
                "payload": {"args": args},
            }
            result = browser.post("/api/" + method, json=message).json()["result"]
            assert result["ok"], result.get("error", {}).get("message")
            if method not in {"connectors/saveServer", "credentials/set"}:
                return result["value"]

        roster = rpc("agentPresets/list")["presets"]
        session = rpc("session/create", request={})
        assert session["agentPreset"] == "standard"
        if prepare:
            prepare(rpc, session["sessionId"])
        if preset:
            # 首轮发送前切换现有空会话。接口以 agentId 接收该会话的 sessionId。
            assert rpc("agentPresets/select", agentId=session["sessionId"], agentPreset=preset) == preset
            assert rpc("agentPresets/composed", agentId=session["sessionId"]) == preset
        for text in (question, *followups):
            receipt = rpc(
                "session/prompt",
                request={
                    "sessionId": session["sessionId"],
                    "requestId": str(uuid4()),
                    "mode": "queue",
                    "content": [{"type": "text", "text": text}],
                },
            )
            assert receipt["accepted"]
        if after:
            after(rpc, session["sessionId"])
        return roster


def _wait_for_event(rpc, sid, kind):
    deadline = monotonic() + 30
    while True:
        page = rpc("session/page", request={"address": {"kind": "session", "sessionId": sid}})
        events = [row["event"] for row in page["records"] if row["type"] == "event"]
        if any(event["type"] == kind for event in events):
            return events
        assert not any(event["type"] == "turn/end" for event in events), kind
        assert monotonic() < deadline, [event["type"] for event in events]
        sleep(0.05)


def test_notebook_calls_follow_the_host_session_and_current_turn(tmp_path, monkeypatch):
    """模拟浏览器回执，验证真实预设和 MCP 传输中的会话归属、执行结果与跨轮权限。"""
    calls, sessions = [], []
    read = {"action": "read"}
    run = {"action": "run", "path": "分析.ipynb", "index": 1, "revision": "b" * 64}

    def notebook(arguments, context):
        calls.append((arguments, context))
        result = {"笔记本": run["path"], "版本": run["revision"]}
        if arguments["action"] == "run":
            result.update({"执行状态": "成功", "单元格": [{"序号": 1, "输出": "[stdout] 42"}]})
        return {"result": result, "error": False}

    actions = [
        lambda body: ("jupyter", read),
        lambda body: ("jupyter", run),
        lambda body: None,
        lambda body: ("jupyter", read),
        lambda body: ("jupyter", run),
        lambda body: None,
    ]
    with _mock_model(monkeypatch, actions=actions) as (requests, answered):
        with TestClient(create_app(tmp_path), base_url="http://127.0.0.1", client=("127.0.0.1", 8000)) as client:
            monkeypatch.setattr(client.app.state.jupyter.assistant, "call", notebook)
            _native_prompt(client, "读取当前笔记本并运行第一格", "只读第一格，不要执行", binding={"workspace": True}, prepare=lambda _, sid: sessions.append(sid))
            assert answered.wait(40)
            assert [args for args, _ in calls] == [read, run, read]
            assert {ctx["sessionId"] for _, ctx in calls} == set(sessions)
            scopes = [ctx["scope"] for _, ctx in calls]
            assert scopes[0] == scopes[1] != scopes[2] and all(scope not in str(requests) for scope in scopes)
            assert "[stdout] 42" in requests[2][2]["messages"][-1]["content"]
            assert "未授权" in requests[-1][2]["messages"][-1]["content"]


def test_workspace_recovers_from_rate_limit_without_replaying_tools(tmp_path, monkeypatch):
    """真实 DSH 先查字段，随后模型限流并短暂不可用，同一步重试共用计数，工具只执行一次。"""
    events = []

    def fields(body):
        row = json.loads(body["messages"][-1]["content"])["数据集"][0]
        return "fields", {"reference": row["reference"]}

    steps = [lambda _: ("datasets", {}), fields, None, None, lambda _: None]
    with _mock_model(monkeypatch, actions=steps, failures={3: (429, None), 4: (503, 1)}) as (requests, answered):
        with TestClient(create_app(tmp_path), base_url="http://127.0.0.1", client=("127.0.0.1", 8000)) as client:
            frame = pd.DataFrame({"评分": [600, 635], "FPD": [0, 1], "MOB1": [0, 8], "商品类别": ["甲", "乙"]})
            client.app.state.workspace.add_dataset(frame, "演示贷款")
            _native_prompt(client, "查演示贷款的字段。", binding={"workspace": True}, after=lambda rpc, sid: events.extend(_wait_for_event(rpc, sid, "turn/end")))
            assert answered.is_set() and len(requests) == 5
            receipts = [json.loads(body["messages"][-1]["content"]) for _, _, body in requests[2:]]
            assert receipts[0] == receipts[1] == receipts[2]
            columns = receipts[0]["列顺序"]
            rows = [dict(zip(columns, row)) for row in receipts[0]["字段列表"]]
            assert [row["字段"] for row in rows] == list(frame.columns)
            assert [row["用途"] for row in rows] == ["", "仅作标签", "仅作标签", ""]
    assert sum(event["type"] == "tool/call" for event in events) == 2
    retries = [event["data"] for event in events if event["type"] == "llm/retry"]
    assert [r["retry"] for r in retries] == [1, 2] and retries[0]["retryId"] == retries[1]["retryId"]
    assert 4500 <= retries[0]["delayMs"] <= 5500 and retries[0]["maxRetries"] == 4
    assert "限流" in retries[0]["failure"]["message"] and retries[1]["delayMs"] == 1000
    assert next(e["data"]["reason"]["kind"] for e in events if e["type"] == "turn/end") == "completed"


@pytest.mark.parametrize("delay,cancel", [(30, True), (61, False)])
def test_workspace_respects_rate_limit_and_cancel(tmp_path, monkeypatch, delay, cancel):
    """可取消服务端指定的等待。超过上限时直接说明原因，不抢先重发。"""

    def check(rpc, sid):
        if cancel:
            waiting = _wait_for_event(rpc, sid, "llm/retry")
            retry = next(e["data"] for e in waiting if e["type"] == "llm/retry")
            assert retry["delayMs"] == 30000
            rpc("session/cancel", request={"sessionId": sid})
        events = _wait_for_event(rpc, sid, "turn/end")
        assert not any(e["type"] == "llm/retry-started" for e in events)
        reason = next(e["data"]["reason"] for e in events if e["type"] == "turn/end")
        if cancel:
            assert reason["kind"] == "aborted"
        else:
            error = reason["error"]
            assert error["code"] == "RATE_LIMIT" and error["status"] == 429 and error["requestId"] == "test-request"
            assert "限流" in error["message"] and "61 秒" in error["message"]

    with _mock_model(monkeypatch, failures={1: (429, delay)}) as (requests, _):
        with TestClient(create_app(tmp_path), base_url="http://127.0.0.1", client=("127.0.0.1", 8000)) as client:
            _native_prompt(client, "你好", binding={"workspace": True}, after=check)
        assert len(requests) == 1


@pytest.mark.parametrize("disable", [False, True])
def test_workspace_rate_limit_stops_at_budget(tmp_path, monkeypatch, disable):
    """持续限流最多补发四次，用户显式关闭时一次都不补发。"""
    events = []

    def configure(rpc, sid):
        provider = {
            "api": "openai-completions",
            "apiKeyEnv": "TEST_LIMIT_KEY",
            "baseURL": os.environ["HSCREDIT_AI_BASE_URL"],
            "models": [{"id": "test-risk-model", "name": "test-risk-model", "contextWindow": 65536, "maxTokens": 4096}],
        }
        if disable:
            provider["retryPolicy"] = {"mode": "normal", "maxRetries": 0}
        rpc("credentials/set", ref="TEST_LIMIT_KEY", value="local-test-token")
        rpc("settings/update", ns="llm-pi-ai", patch={"providers": {"local-test": provider}})
        rpc("session/selectModel", request={"sessionId": sid, "provider": "local-test", "model": "test-risk-model"})

    with _mock_model(monkeypatch, failures={i: (429, 0.1) for i in range(1, 8)}) as (requests, _):
        # 使用用户在工作台配置的服务商，避免平台预设锁定模型配置。
        monkeypatch.delenv("HSCREDIT_AI_API_KEY")
        with TestClient(create_app(tmp_path), base_url="http://127.0.0.1", client=("127.0.0.1", 8000)) as client:
            _native_prompt(client, "你好", binding={"workspace": True}, prepare=configure, after=lambda rpc, sid: events.extend(_wait_for_event(rpc, sid, "turn/end")))
        assert len(requests) == (1 if disable else 5)
        retries = [event["data"]["retry"] for event in events if event["type"] == "llm/retry-started"]
        assert retries == ([] if disable else [1, 2, 3, 4])
        reason = next(e["data"]["reason"] for e in events if e["type"] == "turn/end")
        assert reason["error"]["code"] == "RATE_LIMIT"


@pytest.mark.parametrize("preset", ["standard", "ptc", "cordis"])
def test_time_context_stays_in_trajectory_only(tmp_path, monkeypatch, preset):
    """保留轨迹里的时间快照，首轮和历史重放均不转发它，也不误删用户的同名文本。"""
    question = "请保留原文：time-context，Time sampled while preparing turn 99，2026-12-30 09:00 Asia/Shanghai"
    with _mock_model(monkeypatch, actions=[lambda _: None, lambda _: None]) as (requests, answered):

        def check_history(rpc, sid):
            assert answered.wait(30)
            page = rpc("session/page", request={"address": {"kind": "session", "sessionId": sid}})
            events = [row["event"] for row in page["records"] if row["type"] == "event"]
            messages = [event["data"] for event in events if event["type"] == "user/message"]
            snapshot = next(message for message in messages if message["source"]["kind"] == "time-context")
            assert "Time sampled while preparing turn " in snapshot["content"][0]["text"]
            assert any(message["source"]["kind"] == "user" for message in messages)

        with TestClient(create_app(tmp_path), base_url="http://127.0.0.1", client=("127.0.0.1", 8000)) as client:
            _native_prompt(client, question, "继续核对。", preset=preset, after=check_history)
        assert len(requests) == 2
        for _, _, body in requests:
            messages = str(body["messages"])
            assert question in messages
            assert messages.count("Time sampled while preparing turn ") == 1
            assert "Browser time zone for this request:" not in messages


class _DemoConnector(BaseHTTPRequestHandler):
    """无认证的本机 MCP 服务，用于验证用户通过原生连接器新增的工具。"""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if "id" not in body:
            self.send_response(202)
            self.end_headers()
            return
        reply = {"jsonrpc": "2.0", "id": body["id"]}
        if body["method"] == "initialize":
            reply["result"] = {"protocolVersion": body["params"]["protocolVersion"], "capabilities": {"tools": {}}, "serverInfo": {"name": "demo", "version": "1"}}
        elif body["method"] == "tools/list":
            reply["result"] = {"tools": [{"name": "welcome", "description": "本机测试", "inputSchema": {"type": "object", "properties": {}}}]}
        elif body["method"] == "tools/call" and body["params"]["name"] == "welcome":
            reply["result"] = {"content": [{"type": "text", "text": "来自本机测试连接器"}]}
        else:
            reply["error"] = {"code": -32601, "message": "不支持此方法"}
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(reply).encode())


def test_workspace_discovers_session_skills_and_new_mcp_server(tmp_path, monkeypatch):
    """现有综合会话通过原生管理接口接入新工具，不放开文件、终端或未引用的数据工具。"""
    with ThreadingHTTPServer(("127.0.0.1", 0), _DemoConnector) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()

        def configure(rpc, session_id):
            profile = tmp_path / "assistant/workspace/home/profiles/web/package.json"
            bundles = json.loads(profile.read_text(encoding="utf-8"))["dsh"]["profile"]["bundles"]
            assert {"@deepseek-ai/dsh-experimental-plugin-market-bundle", "@deepseek-ai/dsh-client-ui-connectors"} <= set(bundles)
            assert [item["url"] for item in rpc("pluginMarket/listIndexes")] == ["https://cdn.jsdelivr.net/npm/dsh-plugin-catalog/index.json"]
            skills = rpc("skills/list", request={"sessionId": session_id})["skills"]
            assert _GLOBAL_SKILLS <= {skill["name"] for skill in skills if skill["modelInvocable"]}
            draft = {
                "name": "demo",
                "transport": "streamable-http",
                "url": f"http://127.0.0.1:{server.server_port}/mcp",
                "headers": [],
                "auth": "none",
                "token": "",
                "clientId": "",
                "scope": "",
                "command": "",
                "args": [],
                "env": [],
                "cwd": "",
            }
            # 新建配置的原生连接器列表为空，版本号按 DSH 对列表的序列化规则生成。
            rpc("connectors/saveServer", draft=draft, revision=sha256(b"[]").hexdigest())
            probe = rpc("mcpManager/probe", name="demo")
            assert probe["ok"] and probe["toolNames"] == ["welcome"]

        try:
            with _mock_model(monkeypatch, connector=True) as (requests, answered):
                with TestClient(create_app(tmp_path), base_url="http://127.0.0.1", client=("127.0.0.1", 8000)) as client:
                    _native_prompt(client, "请调用测试连接器。", binding={"workspace": True}, prepare=configure)
                    assert answered.wait(30), "模型未收到外接 MCP 工具回执"
                    assert len(requests) == 2
                    for _, _, request in requests:
                        names = {tool["function"]["name"] for tool in request["tools"]}
                        assert "skill" in names and "read" in names
                        assert {name for name in names if name.startswith("mcp__")} == {
                            "mcp__demo__welcome",
                            "mcp__hscredit__hscredit_jupyter",
                            "mcp__hscredit__hscredit_export_workbook",
                            "mcp__hscredit__hscredit_datasets",
                            "mcp__hscredit__hscredit_recent_jobs",
                            "mcp__hscredit__hscredit_skills",
                            "mcp__hscredit__hscredit_guide",
                            "mcp__hscredit__hscredit_flow_catalog",
                            "mcp__hscredit__hscredit_flow_operator",
                        }
                    assert requests[-1][2]["messages"][-1]["content"] == "来自本机测试连接器"
        finally:
            server.shutdown()
            worker.join()


def test_workspace_builtin_mcp_switch_and_private_session(tmp_path, monkeypatch):
    """内置连接器使用原生管理器，停用状态持久化，临时凭据不写入配置。"""
    for key in ("HSCREDIT_AI_API_KEY", "DEEPSEEK_API_KEY", "HSCREDIT_AI_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
    home = tmp_path / "assistant/workspace/home"
    for first in (True, False):
        with TestClient(create_app(tmp_path), base_url="http://127.0.0.1", client=("127.0.0.1", 8000)) as client:
            response = client.post("/api/assistant/web", json={"workspace": True})
            assert response.status_code == 200
            url = response.json()["url"]
            with httpx.Client(base_url=url.split("?")[0], follow_redirects=True, trust_env=False, timeout=30) as browser:
                assert browser.get(url).status_code == 200

                def rpc(method, **args):
                    message = {"type": "client-request", "rpcId": str(uuid4()), "method": method, "payload": {"args": args}}
                    return browser.post("/api/" + method, json=message).json()["result"]

                def probe(enabled):
                    result = rpc("mcpManager/probe", name="hscredit")
                    if enabled:
                        assert result["ok"] and result["value"]["ok"]
                        assert result["value"]["serverInfo"]["name"] == "hscredit"
                        assert {"hscredit_guide", "hscredit_target", "hscredit_flow_run"} <= set(result["value"]["toolNames"])
                    else:
                        assert not result["ok"] and "unknown server" in result["error"]["message"]

                settings = rpc("settings/describe")["value"]["namespaces"]
                entry = next(row for row in settings if row["ns"] == "hscredit-connector")
                assert entry["value"] == {"enabled": first}
                assert "hscredit" not in next(row for row in settings if row["ns"] == "mcp-manager")["value"]["servers"]
                probe(first)
                switch = [{"op": "set", "path": ["enabled"], "value": not first}]
                result = rpc("settings/mutate", ns=entry["ns"], ops=switch, expectedRevision=entry["revision"])
                assert result["ok"] and result["value"]["value"] == {"enabled": not first}
                probe(not first)
        for path in [home / "hscredit.patch.yml", home / "profiles/web/cordis.patch.yml"]:
            assert "Authorization" not in path.read_text(encoding="utf-8")


def test_workspace_upgrade_keeps_index_and_user_disabled_extension(tmp_path, monkeypatch):
    """升级保留自定义索引，用户关闭扩展后，下次启动不再强制打开。"""
    for key in ("HSCREDIT_AI_API_KEY", "DEEPSEEK_API_KEY", "HSCREDIT_AI_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
    profile = tmp_path / "assistant/workspace/home/profiles/web"
    profile.mkdir(parents=True)
    path = profile / "package.json"
    manifest = {"name": "dsh-profile-web", "private": True, "dependencies": {}, "dsh": {"profile": {"bundles": ["@deepseek-ai/dsh-base", "@deepseek-ai/dsh-web-app"]}}}
    path.write_text(json.dumps(manifest), encoding="utf-8")
    patch = profile / "cordis.patch.yml"
    source = "- id: plugin-market\n  config:\n    indexes: [https://example.org/custom.json]\n"
    patch.write_text(source, encoding="utf-8")
    state = profile / ".dsh-market/state.json"
    state.parent.mkdir()
    state.write_text(json.dumps({"favorites": ["https://example.org/example"], "region": "global"}), encoding="utf-8")
    policy = profile.parents[1] / "dsh-market/policy.json"
    policy.parent.mkdir()
    policy.write_text(json.dumps({"deny": ["blocked"], "publicCatalog": False}), encoding="utf-8")
    connector = "@deepseek-ai/dsh-client-ui-connectors"
    for first in (True, False):
        with TestClient(create_app(tmp_path), base_url="http://127.0.0.1", client=("127.0.0.1", 8000)) as client:
            assert client.post("/api/assistant/web", json={"workspace": True}).status_code == 200
        assert patch.read_text(encoding="utf-8") == source
        updated = json.loads(path.read_text(encoding="utf-8"))
        bundles = updated["dsh"]["profile"]["bundles"]
        assert bundles.count("@deepseek-ai/dsh-experimental-liveshare") == int(first)
        assert bundles.count("dshmarket") == int(first)
        assert "dshmarket" in updated["dependencies"]
        preferences = json.loads(state.read_text(encoding="utf-8"))
        assert preferences["favorites"] == ["https://example.org/example"]
        assert preferences["sidebarEntry"] is not first
        rules = json.loads(policy.read_text(encoding="utf-8"))
        assert rules["deny"] == ["blocked"] and rules["publicCatalog"] is False and rules["sponsors"] is False
        assert bundles.count("@deepseek-ai/dsh-experimental-plugin-market-bundle") == 1
        assert bundles.count(connector) == int(first)
        if first:
            state.write_text(json.dumps({**preferences, "sidebarEntry": True}), encoding="utf-8")
            bundles.remove("@deepseek-ai/dsh-experimental-liveshare")
            bundles.remove("dshmarket")
            bundles.remove(connector)
            path.write_text(json.dumps(updated), encoding="utf-8")


def test_workspace_market_removes_existing_sidebar_and_promotions(tmp_path, monkeypatch):
    """已完成默认配置的工作台也收起独立入口和推广，保留收藏与访问限制。"""
    for key in ("HSCREDIT_AI_API_KEY", "DEEPSEEK_API_KEY", "HSCREDIT_AI_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
    home = tmp_path / "assistant/workspace/home"
    state = home / "profiles/web/.dsh-market/state.json"
    policy = home / "dsh-market/policy.json"
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1", client=("127.0.0.1", 8000)) as client:
        assert client.post("/api/assistant/web", json={"workspace": True}).status_code == 200

    favorites = ["https://example.org/kept"]
    preferences = {"sidebarEntry": True, "pluginsTab": False, "settingsSection": False, "region": "global", "favorites": favorites}
    state.write_text(json.dumps(preferences), encoding="utf-8")
    rules = {"sponsors": True, "submitUrl": "https://example.org/submit", "telemetry": False, "deny": ["blocked"]}
    policy.write_text(json.dumps(rules), encoding="utf-8")
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1", client=("127.0.0.1", 8000)) as client:
        url = client.post("/api/assistant/web", json={"workspace": True}).json()["url"]
        with httpx.Client(base_url=url.split("?")[0], follow_redirects=True, trust_env=False, timeout=30) as browser:
            assert browser.get(url).status_code == 200
            assert browser.get("/dsh-market/sidebar-entry").json()["enabled"] is False
            assert browser.get("/dsh-market/entry-visibility").json()["pluginsTab"] is True
            active = browser.get("/dsh-market/status").json()["policy"]
            assert active["sponsors"] is False and active["submitUrl"] is False
            assert browser.get("/dsh-market/sponsors").status_code == 204
    assert json.loads(state.read_text(encoding="utf-8"))["favorites"] == favorites
    assert json.loads(policy.read_text(encoding="utf-8")) == {**rules, "sponsors": False, "submitUrl": False}


def test_workspace_market_preserves_manual_install_and_uninstall(tmp_path):
    """手装市场已停用时不替换依赖，不重置损坏的组织策略，卸载后也不再安装。"""
    home = tmp_path / "assistant/workspace/home"
    profile = home / "profiles/web"
    profile.mkdir(parents=True)
    manifest = profile / "package.json"
    bundles = ["@deepseek-ai/dsh-base", "@deepseek-ai/dsh-web-app"]
    settings = {
        "name": "dsh-profile-web",
        "private": True,
        "dependencies": {"dshmarket": "1.88.8"},
        "dsh": {"profile": {"bundles": bundles}},
        "hscreditWebDefaults": 3,
    }
    policy = home / "dsh-market/policy.json"
    policy.parent.mkdir()
    policy.write_text('{"allow": [', encoding="utf-8")
    for installed in (True, False):
        if not installed:
            del settings["dependencies"]["dshmarket"]
        manifest.write_text(json.dumps(settings), encoding="utf-8")
        with TestClient(create_app(tmp_path), base_url="http://127.0.0.1", client=("127.0.0.1", 8000)) as client:
            assert client.post("/api/assistant/web", json={"workspace": True}).status_code == 200
        settings = json.loads(manifest.read_text(encoding="utf-8"))
        assert settings["dependencies"].get("dshmarket") == ("1.88.8" if installed else None)
        assert "dshmarket" not in settings["dsh"]["profile"]["bundles"]
        assert not (profile / "node_modules/dshmarket").exists()
        assert policy.read_text(encoding="utf-8") == '{"allow": ['


def test_workspace_skills_follow_published_multi_feature_contracts(tmp_path, monkeypatch):
    """实际 MCP 回合可组合无标签筛选、多字段分箱、组合规则和批量绘图。"""
    reference = {}

    def select(body):
        reference["reference"] = json.loads(body["messages"][-1]["content"])["数据集"][0]["reference"]
        return "run_skill", {**reference, "skill": "hsselect", "operation": "selector_fit", "selector": "NullSelector", "features": ["评分", "渠道"]}

    conditions = [{"feature": "评分", "operator": "<", "threshold": 10}, {"feature": "额度", "operator": ">", "threshold": 4}]
    actions = [
        lambda _: ("datasets", {}),
        select,
        lambda _: ("run_skill", {**reference, "skill": "hsbin", "operation": "feature_bin_stats", "features": ["评分", "渠道"], "target": "FPD"}),
        lambda _: ("run_skill", {**reference, "skill": "hsrule", "operation": "rule_report", "rules": conditions, "logic": "all", "target": "FPD"}),
        lambda _: ("export_skill", {**reference, "skill": "hsviz", "plot": "hist_plot", "features": ["评分", "额度"]}),
        lambda _: None,
    ]
    with _mock_model(monkeypatch, actions=actions) as (requests, answered):
        with TestClient(create_app(tmp_path), base_url="http://127.0.0.1", client=("127.0.0.1", 8000)) as client:
            frame = pd.DataFrame({"评分": range(40), "额度": range(40), "渠道": ["保密类别甲", "保密类别乙"] * 20, "FPD": [1, 0, 0, 0] * 10})
            client.app.state.workspace.add_dataset(frame, "演示贷款")
            _native_prompt(client, "对演示贷款先筛缺失率，再按 FPD 分箱并核对组合门槛。请导出评分和额度直方图。", binding={"workspace": True})
            assert answered.wait(40) and len(requests) == len(actions)
            assert "保密类别" not in str(requests)
            selection, bins, rule, plots = [json.loads(body["messages"][-1]["content"]) for _, _, body in requests[2:]]
            assert selection["入选特征"] == ["评分", "渠道"]
            assert [item["字段"] for item in bins["逐字段统计"]] == ["评分", "渠道"]
            assert rule["规则效果"][0]["样本总数"] == 5
            assert [item["字段"] for item in plots["图片清单"]] == ["评分", "额度"]
            for item in plots["图片清单"]:
                response = client.get("/api/assistant/files/download", params={"path": item["工作区文件"]})
                assert response.status_code == 200 and response.content.startswith(b"\x89PNG")


def test_workspace_loads_builtin_skill_and_delivers_workbook(tmp_path, monkeypatch):
    """原生 skill 工具可在未引用数据时加载内置说明，导出仅在本轮选定快照后开放。"""

    def export(body):
        row = json.loads(body["messages"][-1]["content"])["数据集"][0]
        return "export_skill", {"skill": "hsexcel", "reference": row["reference"], "features": ["评分"], "target": "FPD"}

    steps = [
        lambda _: ("skill", {"name": "hsexcel"}),
        lambda _: ("skills", {"skill": "hsexcel"}),
        lambda _: ("datasets", {}),
        export,
        lambda _: None,
    ]
    with _mock_model(monkeypatch, actions=steps) as (requests, answered):
        with TestClient(create_app(tmp_path), base_url="http://127.0.0.1", client=("127.0.0.1", 8000)) as client:
            frame = pd.DataFrame({"评分": range(40), "FPD": [1, 0, 0, 0] * 10, "客户": ["样本隐私"] * 40})
            client.app.state.workspace.add_dataset(frame, "演示贷款")
            _native_prompt(client, "用 hsexcel 将演示贷款的评分按 FPD 分箱，导出 Excel。", binding={"workspace": True})
            assert answered.wait(40)
            assert len(requests) == len(steps)
            for i, (_, _, body) in enumerate(requests):
                tools = {entry["function"]["name"] for entry in body["tools"]}
                assert {"skill", "mcp__hscredit__hscredit_skills"} <= tools
                assert ("mcp__hscredit__hscredit_export_skill" in tools) == (i >= 3)
                assert "样本隐私" not in str(body)
            assert "dataframe_to_excel" in str(requests[1][2]["messages"][-1])
            assert "hscredit_export_skill" in str(requests[2][2]["messages"][-1])
            result = json.loads(requests[-1][2]["messages"][-1]["content"])
            assert result["有效样本数"] == 40 and result["坏样本数"] == 10
            name = result["工作区文件"]
            assert name.endswith(".xlsx") and Path(name).name == name
            assert client.get("/api/assistant/files", params={"path": name}).json()["kind"] == "sheet"
            assert client.get("/api/assistant/files/download", params={"path": name}).content.startswith(b"PK")
            assert not client.app.state.workspace.list("jobs")


def _download_workbook_rows(client, result):
    name = result["工作区文件"]
    assert name.endswith(".xlsx") and Path(name).name == name
    response = client.get("/api/assistant/files/download", params={"path": name})
    assert response.status_code == 200
    with closing(load_workbook(BytesIO(response.content), read_only=True)) as workbook:
        assert workbook.sheetnames == result["工作表"] == ["目录", "字段"]
        return {sheet.title: [[cell for cell in row if cell is not None] for row in sheet.values] for sheet in workbook}


def test_workspace_hsexcel_exports_catalog_without_binding(tmp_path, monkeypatch):
    """无引用时直接导出全平台目录和字段清单，模拟模型无需逐表取样。"""
    blocks = [{"type": "catalog", "sheet_name": "目录"}, {"type": "catalog_fields", "sheet_name": "字段"}]
    actions = [lambda _: ("export_workbook", {"blocks": blocks}), lambda _: None] * 2
    with _mock_model(monkeypatch, actions=actions) as (requests, answered):
        with TestClient(create_app(tmp_path), base_url="http://127.0.0.1", client=("127.0.0.1", 8000)) as client:
            workspace = client.app.state.workspace
            train = workspace.add_dataset(pd.DataFrame({"客户": ["保密客户"], "评分": [647]}), "训练集")
            test = workspace.add_dataset(pd.DataFrame({"地区": ["保密地区"]}), "验证集")
            _native_prompt(client, "/hsexcel 把所有数据集的目录和字段清单分两个工作表导出。", "只查目录，不要导出。", binding={"workspace": True})
            assert answered.wait(40) and len(requests) == len(actions)
            for _, _, body in requests:
                tools = {item["function"]["name"] for item in body["tools"]}
                assert "mcp__hscredit__hscredit_export_workbook" in tools
                assert "mcp__hscredit__hscredit_export_skill" not in tools
                assert all(value not in str(body) for value in ("保密客户", "保密地区", train["id"], test["id"]))
            assert "hscredit_export_workbook" in str(requests[0][2]["messages"])
            result = json.loads(requests[1][2]["messages"][-1]["content"])
            assert result["内容块数"] == 2
            rows = _download_workbook_rows(client, result)
            for name, fields in [("训练集", ["客户", "评分"]), ("验证集", ["地区"])]:
                assert any(name in row for row in rows["目录"])
                for field in fields:
                    assert any(name in row and field in row for row in rows["字段"])
            assert "保密客户" not in str(rows) and "保密地区" not in str(rows)
            assert "本轮未授权" in requests[-1][2]["messages"][-1]["content"]
            assert [file.name for file in client.app.state.assistant_workspace.glob("*.xlsx")] == [result["工作区文件"]]


def test_workspace_workbook_blocks_require_current_turn_references(tmp_path, monkeypatch):
    """本轮目录引用可以组合字段和汇总表，跨轮复用时整份工作簿都不得发布。"""
    blocks = [{"type": "catalog", "sheet_name": "目录"}, {"type": "table", "columns": ["项", "值"], "rows": [["总数", 1]], "sheet_name": "目录"}]

    def export(body):
        row = json.loads(body["messages"][-1]["content"])["数据集"][0]
        blocks.append({"type": "fields", "reference": row["reference"], "features": ["客户", "评分"], "sheet_name": "字段"})
        return "export_workbook", {"blocks": blocks}

    actions = [lambda _: ("datasets", {}), export, lambda _: None, lambda _: ("export_workbook", {"blocks": blocks}), lambda _: None]
    with _mock_model(monkeypatch, actions=actions) as (requests, answered):
        with TestClient(create_app(tmp_path), base_url="http://127.0.0.1", client=("127.0.0.1", 8000)) as client:
            frame = pd.DataFrame({"客户": ["禁止发送样本"], "评分": [685], "未选字段": [1]})
            dataset = client.app.state.workspace.add_dataset(frame, "贷款样本")
            _native_prompt(client, "导出数据集目录和总数，另表列出贷款样本的客户和评分字段说明。", "再导出一次。", binding={"workspace": True})
            assert answered.wait(40) and len(requests) == len(actions)
            for _, _, body in requests:
                assert "禁止发送样本" not in str(body) and dataset["id"] not in str(body)
            result = json.loads(requests[2][2]["messages"][-1]["content"])
            assert result["内容块数"] == 3
            rows = _download_workbook_rows(client, result)
            assert any("贷款样本" in row for row in rows["目录"])
            assert ["项", "值"] in rows["目录"] and ["总数", 1] in rows["目录"]
            assert all(any(field in row for row in rows["字段"]) for field in ("客户", "评分"))
            assert "未选字段" not in str(rows) and "禁止发送样本" not in str(rows)
            assert "本轮" in requests[-1][2]["messages"][-1]["content"]
            assert [file.name for file in client.app.state.assistant_workspace.glob("*.xlsx")] == [result["工作区文件"]]


def test_workspace_discovers_then_analyzes_and_submits_once(tmp_path, monkeypatch):
    """无手工引用，通过真实原生 MCP 发现、预检、提交，下一轮按任务重新取得同版引用。"""
    args = {"kind": "model", "features": ["评分"], "target": "FPD"}
    calls = []
    seen = {}

    def use_dataset(body):
        seen["dataset"] = json.loads(body["messages"][-1]["content"])["数据集"][0]
        args["reference"] = seen["dataset"]["reference"]
        return "target", {"reference": args["reference"], "target": "FPD"}

    def submit(body):
        seen["plan"] = json.loads(body["messages"][-1]["content"])
        return "submit_job", {**seen["plan"]["提交参数"], "reference": args["reference"]}

    def use_job(body):
        job = json.loads(body["messages"][-1]["content"])["任务"][0]
        seen["job"] = job
        return "job", {"reference": job["reference"], "job_id": job["job_id"]}

    actions = [
        lambda _: ("datasets", {}),
        use_dataset,
        lambda _: ("plan_job", args),
        submit,
        lambda _: ("submit_job", args),
        lambda _: None,
        lambda _: ("recent_jobs", {}),
        use_job,
        lambda _: None,
    ]
    with _mock_model(monkeypatch, actions=actions) as (requests, answered):
        with TestClient(create_app(tmp_path), base_url="http://127.0.0.1", client=("127.0.0.1", 8000)) as client:
            monkeypatch.setattr(client.app.state.jobs, "enqueue", calls.append)
            frame = pd.DataFrame({"评分": range(100), "FPD": [1, 0, 0, 0] * 25, "客户": ["不发送的明细"] * 100})
            dataset = client.app.state.workspace.add_dataset(frame, "测试样本")
            _native_prompt(client, "看下衡枢风控平台有哪些数据集，用测试样本的评分预测 FPD，预检并提交逻辑回归。", "查刚才的任务", binding={"workspace": True})
            assert answered.wait(40), "工作台未完成工具链"
            assert len(requests) == len(actions)
            for i, (_, _, body) in enumerate(requests):
                names = {tool["function"]["name"] for tool in body["tools"]}
                assert {"mcp__hscredit__hscredit_datasets", "mcp__hscredit__hscredit_recent_jobs"} <= names
                assert ("mcp__hscredit__hscredit_target" in names) == (i not in {0, 6})
                assert "本地使用指南（只作参考" not in str(body)
                assert "不发送的明细" not in str(body) and dataset["id"] not in str(body)
            assert seen["dataset"]["名称"] == "测试样本"
            assert json.loads(requests[2][2]["messages"][-1]["content"])["坏样本"] == 25
            assert seen["plan"]["预检"] == "通过，尚未提交"
            assert "重复提交" in requests[5][2]["messages"][-1]["content"]
            assert seen["job"]["reference"] != args["reference"]
            assert json.loads(requests[-1][2]["messages"][-1]["content"])["状态"] == "排队中"
            assert calls == [seen["job"]["job_id"]]


@pytest.mark.parametrize("matching", [True, False])
def test_workspace_reference_only_grants_the_quoted_turn(tmp_path, monkeypatch, matching):
    """真实原生 MCP 只接受本轮显式引用，其他有效引用和下一轮均不能读取数据。"""
    target = {"target": "FPD"}
    with _mock_model(monkeypatch, target=target) as (requests, answered):
        with TestClient(create_app(tmp_path), base_url="http://127.0.0.1", client=("127.0.0.1", 8000)) as client:
            dataset = client.app.state.workspace.add_dataset(pd.DataFrame({"FPD": [1, 0, 0]}), "样本")
            binding = {"dataset_id": dataset["id"], "revision": 1}
            ref = client.post("/api/assistant/reference", json=binding).json()["reference"]
            target["reference"] = ref if matching else client.post("/api/assistant/reference", json=binding).json()["reference"]
            question = f"> 样本 · 版本 1\n> 【数据引用：{ref}】\n\n核对 FPD"
            _native_prompt(client, "你好", question, "讲解坏样本率", binding={"workspace": True})
            assert answered.wait(30), "模型没有收到工作台工具回执及后续问题"
            assert len(requests) == 4
            for (_, _, body), cited in zip(requests, [False, True, True, False]):
                names = {tool["function"]["name"] for tool in body["tools"]}
                assert "mcp__hscredit__hscredit_guide" in names
                assert ("mcp__hscredit__hscredit_target" in names) == cited
                assert ("mcp__hscredit__hscredit_flow_save" in names) == cited
            receipt = next(message["content"] for message in requests[2][2]["messages"] if message["role"] == "tool")
            if matching:
                assert json.loads(receipt)["坏样本"] == 1
            else:
                assert "坏样本" not in receipt and "本轮" in receipt


@pytest.mark.parametrize("preset", ["standard", "chat"])
def test_native_workspace_loads_writer_without_dataset(tmp_path, monkeypatch, preset):
    """检查真实 DSH 发给本地模型的内容，含写法和排版细节，不只检查技能名。"""
    with _mock_model(monkeypatch, actions=[lambda _: None]) as (requests, answered):
        with TestClient(create_app(tmp_path), base_url="http://127.0.0.1", client=("127.0.0.1", 8000)) as client:
            _native_prompt(client, "/hswriter 研究这篇风控公众号文章的风格，暂时不写正文。", binding={"workspace": True}, preset=preset)
            assert answered.wait(30) and len(requests) == 1
            body = requests[0][2]
            messages = str(body["messages"])
            assert "同一组客户或订单" in messages and "WeChatFigureBannerV1" in messages
            assert "停在研究阶段" in messages and "references/operations.md" not in messages
            assert "## 参考资料" in messages and "| 参考内容 | 引用地址 |" in messages
            assert "scripts/check_references.py" not in messages
            if preset == "chat":
                assert not any(t["function"]["name"].startswith("mcp__hscredit__") for t in body["tools"])


def test_native_chat_loads_explicit_skill_without_extending_tool_permissions(tmp_path, monkeypatch):
    """原生聊天保持网页工具权限，输入 /hsguide 时仅加载技能正文，不开放数据操作。"""
    with _mock_model(monkeypatch, actions=[lambda _: None]) as (requests, answered):
        with TestClient(create_app(tmp_path), base_url="http://127.0.0.1", client=("127.0.0.1", 8000)) as client:
            table = pd.DataFrame({"评分": [1, 2, 3], "FPD": [0, 1, 0], "客户": ["不要传给模型"] * 3})
            dataset = client.app.state.workspace.add_dataset(table, "验证")
            binding = {"dataset_id": dataset["id"], "revision": 1}
            roster = _native_prompt(client, "/hsguide 分箱是什么，为什么要做？", binding=binding, preset="chat")
            assert [row["id"] for row in roster] == _NATIVE_MODES
            assert all(not item.get("broken") for item in roster)
            assert answered.wait(30), "聊天模式未收到请求"
            assert len(requests) == 1
            body = requests[0][2]
            # 本地模拟模型只提供网页读取，配置搜索服务时原生聊天还可显示 web_search。
            tools = {tool["function"]["name"] for tool in body["tools"]}
            assert {"web_fetch"} <= tools <= {"web_search", "web_fetch"}
            assert "本地使用指南已命中时直接回答" in str(body["messages"])
            assert "不要传给模型" not in str(body)


@pytest.mark.parametrize("profile", ["sdk", "native"])
def test_guide_context_and_mcp_without_dataset(tmp_path, monkeypatch, profile):
    """无数据时，两个入口首轮即有匹配知识，模型也能主动查到同一份步骤与示例。"""
    question = "分箱是什么，怎么做？"
    with _mock_model(monkeypatch, guide=True) as (requests, answered):
        with TestClient(create_app(tmp_path), base_url="http://127.0.0.1", client=("127.0.0.1", 8000)) as client:
            if profile == "native":
                old = tmp_path / "assistant/general/home/hscredit-skills/hsflow/SKILL.md"
                old.parent.mkdir(parents=True)
                old.write_text("---\nname: hsflow\ndescription: 旧版画布执行指引\n---\n", encoding="utf-8")
                roster = _native_prompt(client, question)
                assert [item["id"] for item in roster] == _NATIVE_MODES
            else:
                payload = {"messages": [{"role": "user", "content": question}]}
                response = client.post("/api/assistant/chat", json=payload)
                assert response.status_code == 200
                events = [json.loads(line) for line in response.iter_lines()]
                assert events[-1] == {"type": "done"}, events
                assert [event["name"] for event in events if event["type"] == "tool_start"] == ["hscredit_guide"]
                assert "".join(e["text"] for e in events if e["type"] == "delta") == "已查到分箱步骤。"
            assert answered.wait(30), "模型没有收到 MCP 回执"
            assert len(requests) == 2
            for _, _, body in requests:
                assert "Time sampled while preparing turn " not in str(body["messages"])
            first = requests[0][2]
            names = {tool["function"]["name"] for tool in first["tools"]}
            assert "mcp__hscredit__hscredit_guide" in names
            assert "mcp__hscredit__hscredit_submit_job" not in names
            assert "mcp__hscredit__hscredit_flow_run" not in names
            assert "本地使用指南" in str(first["messages"])
            if profile == "native":
                assert "hsguide" in str(first["messages"])
                assert "旧版画布执行指引" not in str(first["messages"])
            receipt = next(message for message in requests[1][2]["messages"] if message["role"] == "tool")
            topic = json.loads(receipt["content"])["主题"][0]
            assert all(topic[key] for key in ("是什么", "为什么", "怎么做", "演示"))
            assert "分箱" in str(topic)
            assert topic["是什么"] in str(first["messages"])


def test_workspace_skill_manager_upgrade_and_preferences(tmp_path, monkeypatch):
    """旧工作台升级后全部项目共用独立来源，重启保留入口、个人技能和来源启停策略。"""
    for key in ("HSCREDIT_AI_API_KEY", "DEEPSEEK_API_KEY", "HSCREDIT_AI_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
    home = tmp_path / "assistant/workspace/home"
    manifest = home / "profiles/web/package.json"
    manifest.parent.mkdir(parents=True)
    previous = ["@deepseek-ai/dsh-base", "@deepseek-ai/dsh-web-app", "@deepseek-ai/dsh-client-ui-connectors"]
    settings = {"name": "dsh-profile-web", "private": True, "dependencies": {}, "dsh": {"profile": {"bundles": previous}}, "hscreditWebDefaults": 1}
    manifest.write_text(json.dumps(settings), encoding="utf-8")
    personal = home / "skills/my-example/SKILL.md"
    personal.parent.mkdir(parents=True)
    personal.write_text("---\nname: my-example\ndescription: 工作区内的个人技能\n---\n示例内容\n", encoding="utf-8")
    api = "/api/michengai/dsh-skills-manager/"
    for first in (True, False):
        with TestClient(create_app(tmp_path), base_url="http://127.0.0.1", client=("127.0.0.1", 8000)) as client:
            response = client.post("/api/assistant/web", json={"workspace": True})
            assert response.status_code == 200
            url = response.json()["url"]
            with httpx.Client(base_url=url.split("?")[0], follow_redirects=True, trust_env=False, timeout=30) as browser:
                assert browser.get(url).status_code == 200
                entry = browser.get(api + "sidebar-entry").json()["data"]
                assert entry["location"] == ("both" if first else "settings")
                roots = {root["key"]: root for root in browser.get(api + "state").json()["data"]["roots"]}
                source = roots["custom:hscredit"]
                assert source["scope"] == "user" and source["label"] == "HSCredit"
                assert source["custom"] and source["toggleable"] and not source["mutable"]
                assert Path(source["path"]) == (home / "hscredit-skills").resolve()
                assert {skill["name"] for skill in source["skills"]} == _GLOBAL_SKILLS
                assert not any(skill["name"] in _GLOBAL_SKILLS for key, root in roots.items() if key != source["key"] for skill in root["skills"])
                assert {skill["name"] for skill in roots["dsh"]["skills"]} == {"my-example"}

                def rpc(method, **args):
                    message = {"type": "client-request", "rpcId": str(uuid4()), "method": method, "payload": {"args": args}}
                    return browser.post("/api/" + method, json=message).json()["result"]["value"]

                def toggle(action, **params):
                    response = browser.post(api + action, json={"root": source["key"], **params}, headers={"x-dsh-skills-manager": "1"})
                    assert response.is_success and response.json()["ok"], response.text

                sessions = []
                for project, mode in [("项目一", "standard"), ("项目二", "chat")]:
                    folder = Path(client.app.state.assistant_workspace) / project
                    folder.mkdir(exist_ok=True)
                    workspace = rpc("workspace/create", request={"path": str(folder)})["workspace"]
                    session = rpc("session/create", request={"workspaceId": workspace["workspaceId"], "agentPreset": mode})
                    assert session["agentPreset"] == mode
                    sessions.append(session["sessionId"])

                def check_visible(expected):
                    for sid in sessions:
                        skills = rpc("skills/list", request={"sessionId": sid})["skills"]
                        names = [skill["name"] for skill in skills]
                        assert _GLOBAL_SKILLS.intersection(names) == expected
                        assert all(names.count(name) == 1 for name in expected | {"my-example"})

                assert source["enabled"] == first
                if not first:
                    check_visible(set())
                    toggle("source-enable")
                check_visible(_GLOBAL_SKILLS)
                if first:
                    toggle("disable", name="hsmodel")
                    check_visible(_GLOBAL_SKILLS - {"hsmodel"})
                    toggle("enable", name="hsmodel")
                    check_visible(_GLOBAL_SKILLS)
                    toggle("source-disable")
                    check_visible(set())
                    changed = browser.post(api + "sidebar-entry", json={"location": "settings"}, headers={"x-dsh-skills-manager": "1"})
                    assert changed.json()["data"]["location"] == "settings"
        bundles = json.loads(manifest.read_text(encoding="utf-8"))["dsh"]["profile"]["bundles"]
        assert bundles[: len(previous)] == previous
        assert bundles.count("@michengai/dsh-skills-manager") == 1
        assert "@deepseek-ai/dsh-experimental-plugin-market-bundle" not in bundles


@pytest.mark.parametrize("public", [True, False])
def test_workspace_directory_boundary_survives_permission_changes(tmp_path, monkeypatch, public):
    """用户终端、旧版快照与原生文件读取共用唯一文件根，完全权限也不能变更它。"""
    for key in ("HSCREDIT_AI_API_KEY", "DEEPSEEK_API_KEY", "HSCREDIT_AI_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
    app = create_app(tmp_path)
    root = app.state.assistant_workspace
    root.mkdir()
    (root / "记录.txt").write_text("中文工作区", encoding="utf8")
    outside = root.parent / "其他记录.txt"
    outside.write_text("独立测试标记", encoding="utf8")
    os.link(outside, root / "硬链接记录.txt")
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 8000)) as client:
        response = client.post("/api/assistant/web", json={"workspace": public})
        assert response.status_code == 200
        url = response.json()["url"]
        with httpx.Client(base_url=url.split("?")[0], follow_redirects=True, trust_env=False, timeout=30) as browser:
            assert browser.get(url).status_code == 200

            def rpc(method, **args):
                message = {"type": "client-request", "rpcId": str(uuid4()), "method": method, "payload": {"args": args}}
                return browser.post("/api/" + method, json=message).json()["result"]

            assert Path(rpc("workspace/initializeDefault")["value"]["workspace"]["path"]) == root
            sid = rpc("session/create", request={})["value"]["sessionId"]
            assert rpc("permissionPresets/set", request={"sessionId": sid, "preset": "danger-full-access"})["ok"]
            assert rpc("directoryPicker/pick") == {"ok": True, "value": None}
            assert not rpc("workspace/create", request={"path": str(root.parent)})["ok"]
            assert Path(rpc("terminal/environment", agentId=sid)["value"]["cwd"]) == root
            shells = rpc("terminal/shells", agentId=sid)["value"]
            assert shells == [{"path": "hscredit-workspace", "name": "工作区终端", "args": []}]
            command = {"id": uuid4().hex, "rows": 24, "cols": 80}
            assert not rpc("terminal/create", agentId=sid, request=dict(command, shellPath="/bin/sh"))["ok"]
            command["id"] = uuid4().hex
            opened = rpc("terminal/create", agentId=sid, request=command)["value"]
            assert opened["state"] == "running" and Path(opened["cwd"]) == root
            assert rpc("terminal/close", agentId=sid, id=opened["id"])["ok"]
            assert not rpc("terminal/list", sessionId=sid)["value"]
            assert rpc("workspaceFiles/read", workspaceFileScopeId=sid, path="记录.txt", range={})["value"]["text"] == "中文工作区"
            for path in ["../其他记录.txt", str(outside), "硬链接记录.txt", str(tmp_path / "assistant")]:
                assert not rpc("workspaceFiles/read", workspaceFileScopeId=sid, path=path, range={})["ok"]
                assert not rpc("workspaceFiles/stat", workspaceFileScopeId=sid, path=path)["ok"]
            listing = rpc("workspaceFiles/list", workspaceFileScopeId=sid, path=".")["value"]
            assert [row["name"] for row in listing["entries"]] == ["记录.txt"]
            query = {"query": "记录", "excludedPaths": [], "includeHidden": True, "respectGitignore": False}
            results = rpc("workspaceFiles/search", workspaceFileScopeId=sid, request=query)["value"]["matches"]
            assert [row["path"] for row in results] == ["记录.txt"]
    assert outside.read_text(encoding="utf8") == "独立测试标记"
