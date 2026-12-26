"""使用真实 DSH 和 MCP 握手，只有模型响应来自本机模拟服务。由启用 Node 的 CI 单独执行。"""

import json
import socket
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hscredit.web import create_app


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
def _mock_model(monkeypatch, *, guide=False):
    requests = []
    answered = Event()

    class Model(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers.get("Authorization"), body))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def send(delta, finish=None):
                chunk = {"id": "chatcmpl-sample", "object": "chat.completion.chunk", "created": 1700000000, "model": body["model"], "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())

            send({"role": "assistant"})
            if guide and len(requests) == 1:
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
            if len(requests) == 2:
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
            assert names == {"mcp__hscredit__" + item["name"] for item in status["tools"]}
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


def _native_prompt(client, question):
    """使用原生 Web 与浏览器一致的会话接口，独立验证其预设、技能与 MCP 连接。"""
    response = client.post("/api/assistant/web", json={})
    assert response.status_code == 200
    url = response.json()["url"]
    with httpx.Client(base_url=url.split("?")[0], follow_redirects=True, trust_env=False, timeout=30) as browser:
        assert browser.get(url).status_code == 200

        def rpc(method, request):
            message = {
                "type": "client-request",
                "rpcId": str(uuid4()),
                "method": method,
                "payload": {"args": {"request": request}},
            }
            result = browser.post("/api/" + method, json=message).json()["result"]
            assert result["ok"]
            return result["value"]

        session = rpc("session/create", {})
        receipt = rpc(
            "session/prompt",
            {
                "sessionId": session["sessionId"],
                "requestId": str(uuid4()),
                "mode": "queue",
                "content": [{"type": "text", "text": question}],
            },
        )
        assert receipt["accepted"]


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
                _native_prompt(client, question)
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
