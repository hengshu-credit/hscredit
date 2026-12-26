"""使用真实 DSH 和 MCP 握手，只有模型响应来自本机模拟服务。由启用 Node 的 CI 单独执行。"""

import json
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from urllib.parse import urlsplit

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
    with socket.socket() as probe:
        probe.settimeout(2)
        assert probe.connect_ex((route.hostname, route.port)) != 0


def test_harness_discovers_tools_and_returns_skill_summary(tmp_path, monkeypatch):
    requests = []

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
            if len(requests) == 1:
                args = {"skill": "hsrule", "operation": "rule_report", "features": ["评分"], "target": "FPD", "operator": ">", "threshold": 2}
                fn = {"name": "mcp__hscredit__hscredit_run_skill", "arguments": json.dumps(args, ensure_ascii=False)}
                send({"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": fn}]})
                send({}, "tool_calls")
            else:
                send({"content": "规则"})
                send({"content": "已评估。"})
                send({}, "stop")
            self.wfile.write(b"data: [DONE]\n\n")

    with ThreadingHTTPServer(("127.0.0.1", 0), Model) as endpoint:
        worker = Thread(target=endpoint.serve_forever, daemon=True)
        worker.start()
        try:
            monkeypatch.setenv("HSCREDIT_AI_BASE_URL", f"http://127.0.0.1:{endpoint.server_port}/v1")
            monkeypatch.setenv("HSCREDIT_AI_API_KEY", "local-test-token")
            monkeypatch.setenv("HSCREDIT_AI_MODEL", "test-risk-model")
            with TestClient(create_app(tmp_path)) as client:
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
        finally:
            endpoint.shutdown()
            worker.join()
