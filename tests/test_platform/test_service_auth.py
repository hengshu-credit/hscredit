"""验证服务账密、历史服务迁移和令牌宽限期的对外契约。"""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from fastapi.testclient import TestClient
from itsdangerous import TimestampSigner

from hscredit.web import create_app
from hscredit.web.storage import write_json

DEFAULT = {"username": "hscredit", "password": "hscreditlab"}
PAYLOAD = {"records": [{"评分": 450}]}


def create_service(client, headers=None):
    response = client.post("/api/services", headers=headers or {}, json={"name": "账密验收", "rules": [{"name": "低分", "expression": "评分 < 500"}]})
    assert response.status_code == 201
    row = response.json()
    assert row["default_credentials"] and "token" not in row and "service_auth" not in row
    return "/services/" + row["id"]


def login(client, base, credentials=DEFAULT):
    response = client.post(base + "/token", json=credentials)
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    body = response.json()
    assert body["traceId"] == response.headers["x-trace-id"] and body["code"] == "000000"
    assert body["data"]["expires_in"] == 1800 and body["data"]["grace_period"] == 180
    return {"Authorization": body["data"]["token_type"] + " " + body["data"]["access_token"]}


def test_expiry_overlap_and_restart(tmp_path, monkeypatch):
    start = 1800000000
    clock = start
    monkeypatch.setattr(TimestampSigner, "get_timestamp", lambda self: clock)
    with TestClient(create_app(tmp_path)) as client:
        base = create_service(client)
        old = login(client, base)
        clock = start + 1799
        assert client.post(base + "/predict", headers=old, json=PAYLOAD).is_success
        clock = start + 1800
        new = login(client, base)
        assert new != old
        assert client.post(base + "/predict", headers=old, json=PAYLOAD).json()["data"]["predictions"][0]["prediction"] == 1
    with TestClient(create_app(tmp_path)) as client:
        clock = start + 1979
        for headers in (old, new):
            assert client.get(base + "/openapi.json", headers=headers).is_success
        clock = start + 1980
        for response in (client.post(base + "/predict", headers=old, json=PAYLOAD), client.get(base + "/openapi.json", headers=old)):
            assert response.status_code == 401 and response.json()["code"] == "300001"
        assert client.post(base + "/predict", headers=new, json=PAYLOAD).is_success


def test_token_expiry_uses_signed_issue_time_and_checks_service(tmp_path, monkeypatch):
    start = clock = 1800000000
    monkeypatch.setattr(TimestampSigner, "get_timestamp", lambda self: clock)
    with TestClient(create_app(tmp_path)) as client:
        base, other = create_service(client), create_service(client)
        headers = login(client, base)
        clock = start + 1900
        response = client.get(base + "/token/expiry", headers=headers)
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        dates = response.json()["data"]
        assert datetime.fromisoformat(dates["expires_at"]).timestamp() == start + 1800
        assert datetime.fromisoformat(dates["valid_until"]).timestamp() == start + 1980
        assert client.get(other + "/token/expiry", headers=headers).status_code == 401
        clock = start + 1980
        assert client.get(base + "/token/expiry", headers=headers).status_code == 401


def test_legacy_credentials_and_service_isolation(tmp_path):
    admin = {"Authorization": "Bearer management-token"}
    with TestClient(create_app(tmp_path, token="management-token", local_only=True)) as client:
        base, other = create_service(client, admin), create_service(client, admin)
        workspace = client.app.state.workspace
        identifier = base.rsplit("/", 1)[1]
        metadata = workspace.get("services", identifier)
        metadata.pop("service_auth")
        metadata["token_hash"] = hashlib.sha256(b"legacy").hexdigest()
        write_json(workspace.path("services", identifier) / "metadata.json", metadata)
        assert client.get(base + "/openapi.json", headers={"Authorization": "Bearer legacy"}).status_code == 401
        with ThreadPoolExecutor(max_workers=3) as pool:
            tokens = list(pool.map(lambda _: login(client, base), range(3)))
        assert all(client.get(base + "/openapi.json", headers=t).is_success for t in tokens)
        assert client.get(other + "/openapi.json", headers=tokens[0]).status_code == 401
        other_token = login(client, other)
        updated = {"username": "模型用户", "password": "独立测试密码"}
        path = "/api" + base + "/credentials"
        assert client.put(path, headers=tokens[0], json=updated).status_code == 401
        response = client.put(path, headers=admin, json=updated)
        assert response.json()["username"] == updated["username"] and not response.json()["default_credentials"]
        for output in (response.text, client.get("/api/services", headers=admin).text):
            assert all(s not in output for s in ("signing_key", "password_hash", "token_hash", updated["password"]))
        assert updated["password"] not in str(workspace.get("services", identifier))
        assert all(client.get(base + "/openapi.json", headers=t).status_code == 401 for t in tokens)
        invalid = client.post(base + "/token", json=DEFAULT)
        assert invalid.status_code == 401 and invalid.json()["code"] == "300002"
        assert client.post(other + "/predict", headers=other_token, json=PAYLOAD).is_success
    with TestClient(create_app(tmp_path, token="management-token", local_only=True)) as client:
        current = login(client, base, updated)
        token_op = client.get(base + "/openapi.json", headers=current).json()["paths"][base + "/token"]["post"]
        assert token_op["security"] == []
        assert "300002" in token_op["responses"]["401"]["content"]["application/json"]["examples"]
        assert client.get("/api" + base + "/calls", headers=admin).json()["total"] == 0
        client.patch("/api" + base, headers=admin, json={"enabled": False})
        assert client.post(base + "/token", json=updated).json()["code"] == "900002"
        assert client.post(base + "/predict", headers=current, json=PAYLOAD).status_code == 503


def test_shared_listener_requires_credentials_for_new_and_existing_services(tmp_path):
    admin = {"Authorization": "Bearer management-token"}
    with TestClient(create_app(tmp_path)) as client:
        legacy = create_service(client)
        old_token = login(client, legacy)
    with TestClient(create_app(tmp_path, token="management-token")) as client:
        created = client.post("/api/services", headers=admin, json={"name": "共享", "rules": [{"name": "低分", "expression": "评分 < 500"}]}).json()
        assert created["credentials_required"] and not created["enabled"]
        for base in [legacy, "/services/" + created["id"]]:
            assert client.post(base + "/token", json=DEFAULT).status_code == 503
            assert client.patch("/api" + base, headers=admin, json={"enabled": True}).status_code == 400
        assert client.post(legacy + "/predict", headers=old_token, json=PAYLOAD).status_code == 503
        current = "/services/" + created["id"]
        assert client.get("/api" + current + "/calls", headers=admin).json()["retention_days"] == 30
        assert client.put("/api" + current + "/credentials", headers=admin, json=DEFAULT).status_code == 400
        creds = {"username": "风险服务", "password": "独立测试口令"}
        assert client.put("/api" + current + "/credentials", headers=admin, json=creds).status_code == 200
        assert client.patch("/api" + current, headers=admin, json={"enabled": True}).json()["enabled"]
        result = client.post(current + "/predict", headers=login(client, current, creds), json=PAYLOAD)
        assert result.json()["data"]["predictions"][0]["prediction"] == 1
        detail = client.get("/api" + current + "/calls/" + result.headers["x-request-id"], headers=admin).json()
        assert detail["request_body"]["encoding"] == detail["response_body"]["encoding"] == "omitted"
