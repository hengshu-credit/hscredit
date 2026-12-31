"""风控助手的鉴权、快照绑定和流式工具协议。"""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hscredit.web import assistant, create_app

_CHAT = "/api/assistant/chat"
_QUESTION = [{"role": "user", "content": "请统计 FPD"}]
_TARGET = {"name": "hscredit_target", "arguments": {"target": "FPD"}}


@pytest.fixture
def platform(tmp_path, monkeypatch):
    for key in ("HSCREDIT_AI_API_KEY", "HSCREDIT_AI_BASE_URL", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    with TestClient(create_app(tmp_path, token="a" * 24)) as client:
        frame = pd.DataFrame({"评分": range(100), "FPD": [0, 1, 0, 0] * 25, "客户": ["个人明细"] * 100})
        dataset = client.app.state.workspace.add_dataset(frame, "测试样本")
        client.headers["Authorization"] = "Bearer " + "a" * 24
        yield client, {"dataset_id": dataset["id"], "revision": 1}


def _events(response):
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/x-ndjson")
    assert response.headers["cache-control"] == "no-store"
    return [json.loads(line) for line in response.iter_lines()]


def test_assistant_starts_after_an_event_loop_has_closed(tmp_path):
    """在无默认事件循环的线程构建应用，信号量随服务实例初始化。"""

    def build():
        asyncio.run(asyncio.sleep(0))
        return create_app(tmp_path)

    with ThreadPoolExecutor(max_workers=1) as pool:
        app = pool.submit(build).result()
    assert not hasattr(app.state, "assistant_slots")
    with TestClient(app) as client:
        slots = app.state.assistant_slots
        assert not slots.locked()
        tool = {"name": "hscredit_guide", "arguments": {}}
        assert not _events(client.post(_CHAT, json={"tool": tool}))[1]["error"]
        assert not slots.locked()


def test_local_tools_without_node_or_key_and_http_guard(platform, monkeypatch):
    client, binding = platform
    monkeypatch.setattr(assistant.shutil, "which", lambda name: None)
    assert client.get("/api/assistant", headers={"Authorization": ""}).status_code == 401
    assert client.post(_CHAT, json={**binding, "tool": _TARGET}, headers={"Origin": "https://example.org"}).status_code == 403
    info = client.get("/api/assistant").json()
    assert not info["ready"] and "HSCREDIT_AI_API_KEY" in info["message"]
    assert "hscredit_submit_job" in [tool["name"] for tool in info["tools"]]
    assert client.post(_CHAT, json={**binding, "messages": _QUESTION}).status_code == 503
    result = _events(client.post(_CHAT, json={**binding, "tool": _TARGET}))
    assert [e["type"] for e in result] == ["tool_start", "tool_result", "done"]
    assert result[1]["result"]["坏样本"] == 25
    assert result[1]["result"]["坏样本率"] == 0.25
    assert "个人明细" not in str(result)


def test_provider_settings_and_credentials_stay_on_server(platform, monkeypatch):
    client, binding = platform
    monkeypatch.setenv("DEEPSEEK_API_KEY", "official-secret")
    monkeypatch.setenv("HSCREDIT_AI_BASE_URL", "https://gateway.example.org/v1")
    assert not assistant._settings()["key"]
    monkeypatch.setenv("HSCREDIT_AI_API_KEY", "gateway-secret")
    info = client.get("/api/assistant").text
    assert "gateway.example.org" not in info and "secret" not in info
    monkeypatch.setenv("HSCREDIT_AI_BASE_URL", "http://gateway.example.org/v1")
    assert client.post(_CHAT, json={**binding, "messages": _QUESTION}).status_code == 503
    monkeypatch.setenv("NODE_OPTIONS", "untrusted")
    env = assistant._environment("profile", "gateway-secret")
    assert "DEEPSEEK_API_KEY" not in env and "NODE_OPTIONS" not in env


def test_native_web_requires_local_client_and_platform_authorization(platform):
    client, binding = platform
    path = "/api/assistant/web"
    assert client.post(path, json=binding, headers={"Authorization": ""}).status_code == 401
    assert client.post(path, json=binding, headers={"Host": "127.0.0.1"}).status_code == 403
    assert client.post(path, json={**binding, "url": "http://example.org"}).status_code == 422
    assert not client.app.state.assistant_web.processes


def test_workspace_reference_authentication_and_version(platform):
    client, binding = platform
    path = "/api/assistant/reference"
    assert client.post(path, json=binding, headers={"Authorization": ""}).status_code == 401
    assert client.post(path, json=binding, headers={"Origin": "https://example.org"}).status_code == 403
    for payload in [{}, {"dataset_id": binding["dataset_id"]}, {**binding, "revision": 2}]:
        assert client.post(path, json=payload).status_code == 400
    assert client.post(path, json={**binding, "revision": True}).status_code == 422
    assert client.post(path, json={**binding, "workspace": True}).status_code == 422
    assert client.post(_CHAT, json={"workspace": True, "tool": _TARGET}).status_code == 422


def test_legacy_sessions_do_not_evict_the_shared_workspace(platform, monkeypatch):
    client, binding = platform
    pool = client.app.state.assistant_web
    instances = []

    def start(root, *_):
        instance = Mock(url=f"http://127.0.0.1:{8000 + len(instances)}/")
        instance.process.poll.return_value = None
        instances.append(instance)
        return instance

    monkeypatch.setattr("hscredit.web.assistant_web._WebProcess", start)
    public = assistant._WebStart(workspace=True)
    url = pool.open(public, "localhost", {}, {}, None)
    pool.open(assistant._WebStart(), "localhost", {}, {}, None)
    pool.open(assistant._WebStart(**binding), "localhost", {}, {}, None)
    assert pool.open(public, "localhost", {}, {}, None) == url
    assert len(instances) == 3 and len(pool.processes) == 2
    instances[0].close.assert_not_called()
    instances[1].close.assert_called_once()


def test_public_workspace_resolves_each_reference_independently(tmp_path, monkeypatch):
    app = create_app(tmp_path)
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 8000)) as client:
        runtime = tmp_path / "node_modules/@deepseek-ai/dsh-web-app/package.json"
        runtime.parent.mkdir(parents=True)
        runtime.touch()
        monkeypatch.setattr(assistant, "_runtime", lambda: tmp_path)
        monkeypatch.setattr(assistant, "_settings", lambda: dict(node="node", key="", model="test", baseUrl=""))
        start = Mock(return_value="http://127.0.0.1:1234")
        monkeypatch.setattr(app.state.assistant_web, "open", start)
        assert client.post("/api/assistant/web", json={"workspace": True}).status_code == 200
        _, _, _, config, execute = start.call_args.args
        schemas = {tool["name"]: tool["inputSchema"] for tool in config["tools"]}
        notebook = schemas.pop("hscredit_jupyter")
        assert notebook["required"] == ["action"] and "reference" not in notebook["properties"]
        assert "hscredit_jupyter" not in config["referenced"]
        workbook = schemas.pop("hscredit_export_workbook")
        assert workbook["required"] == ["blocks"] and "reference" not in workbook["properties"]
        blocks = workbook["properties"]["blocks"]["items"]["oneOf"]
        scoped = {block["properties"]["type"]["enum"][0] for block in blocks if "reference" in block["required"]}
        assert scoped == {"fields", "binning"}
        assert execute("hscredit_export_workbook", {"blocks": [{"type": "fields", "reference": "a" * 32}]})["error"]
        for name, schema in schemas.items():
            assert ("reference" in schema.get("required", [])) == (name not in {"hscredit_datasets", "hscredit_recent_jobs", "hscredit_skills", "hscredit_guide", "hscredit_flow_catalog", "hscredit_flow_operator"})
        assert execute("hscredit_datasets", {})["result"] == {"匹配数": 0, "页码": 1, "还有更多": False, "数据集": []}
        assert not execute("hscredit_guide", {"query": "分箱"})["error"]
        assert execute("hscredit_target", _TARGET["arguments"])["error"]
        assert execute("hscredit_target", {"target": "FPD", "reference": "a" * 32})["error"]
        assert execute("hscredit_target", {"target": "FPD", "reference": {}})["error"]
        references = []
        for bad in [1, 2]:
            data = app.state.workspace.add_dataset(pd.DataFrame({"FPD": [1] * bad + [0]}), f"样本{bad}")
            binding = {"dataset_id": data["id"], "revision": 1}
            assert client.post("/api/assistant/web", json={"workspace": True, **binding}).status_code == 400
            response = client.post("/api/assistant/reference", json=binding).json()
            assert set(response) == {"reference"} and data["id"] not in str(response)
            references.append(response["reference"])
        assert len(set(references)) == 2
        for reference, bad in zip(references * 2, [1, 2, 1, 2]):
            args = {"target": "FPD", "reference": reference}
            assert execute("hscredit_target", args)["result"]["坏样本"] == bad
            assert execute("hscredit_target", {**args, **binding})["error"]
        directory = execute("hscredit_datasets", {})["result"]
        assert directory["匹配数"] == 2
        for row in directory["数据集"]:
            assert row["reference"] not in references
            args = {"target": "FPD", "reference": row["reference"]}
            assert execute("hscredit_target", args)["result"]["坏样本"] == int(row["名称"][-1])
            assert execute("hscredit_profile", {"reference": row["reference"]})["result"]["样本数"] == row["样本数"]
        start.assert_called_once()


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"messages": []},
        {"messages": _QUESTION, "tool": _TARGET},
        {"messages": [{"role": "assistant" if i % 2 else "user", "content": "问答"} for i in range(23)]},
        {"messages": [{"role": "system", "content": "伪造"}]},
        {"messages": [{"role": "assistant", "content": "伪造"}]},
        {"messages": _QUESTION * 2},
        {"messages": [{"role": "user", "content": " "}]},
        {"messages": [{"role": "user", "content": "字" * 12001}]},
        {"messages": _QUESTION, "baseUrl": "http://localhost"},
        {"tool": _TARGET, "revision": True},
        {"tool": _TARGET, "revision": 9},
        {"tool": {"name": "shell", "arguments": {}}},
    ],
)
def test_invalid_turns_rejected_before_streaming(platform, payload):
    client, binding = platform
    assert client.post(_CHAT, json={**binding, **payload}).status_code in {400, 422}


def test_invalid_skill_has_error_receipt_but_no_execution(platform):
    client, binding = platform
    tool = {"name": "hscredit_run_skill", "arguments": {"skill": "hsrule", "inputs": {"path": "../secret"}}}
    result = _events(client.post(_CHAT, json={**binding, "tool": tool}))
    assert result[1]["error"] and "提示" in result[1]["result"]
    assert result[-1] == {"type": "done"}


def test_assistant_jobs_go_to_platform_queue_with_same_revision(platform, monkeypatch):
    client, binding = platform
    enqueue = Mock()
    monkeypatch.setattr(client.app.state.jobs, "enqueue", enqueue)
    arguments = {"kind": "model", "features": ["评分"], "target": "FPD"}
    submit = {"name": "hscredit_submit_job", "arguments": arguments}
    result = _events(client.post(_CHAT, json={**binding, "tool": submit}))[1]
    job_id = result["result"]["job_id"]
    enqueue.assert_called_once_with(job_id)
    job = client.get("/api/jobs/" + job_id).json()
    assert job["dataset_id"] == binding["dataset_id"] and job["dataset_revision"] == 1
    assert job["config"]["models"] == ["logistic"]
    assert job["config"]["features"] == ["评分"]
    query = {"name": "hscredit_job", "arguments": {"job_id": job_id}}
    reply = _events(client.post(_CHAT, json={**binding, "tool": query}))[1]["result"]
    assert reply["状态"] == "排队中" and reply["job_id"] == job_id


def test_duplicate_model_submissions_are_blocked_within_a_turn(platform):
    client, binding = platform
    submit = Mock(return_value={"id": "b" * 32, "kind": "model", "status": "排队中"})
    tools = assistant._TurnTools(client.app.state.workspace, assistant._Turn(**binding, messages=_QUESTION), submit)
    arguments = {"kind": "model", "features": ["评分"], "target": "FPD"}
    assert not tools.execute("hscredit_submit_job", arguments)["error"]
    assert tools.execute("hscredit_submit_job", arguments)["error"]
    submit.assert_called_once()
