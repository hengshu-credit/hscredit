"""核对预测调用原文、访问范围与保存期限。"""

import base64
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from fastapi.testclient import TestClient

from tests.test_platform.service_client import service_token

from hscredit.web import create_app
from hscredit.web.service_calls import DAY

ADMIN = {"Authorization": "Bearer platform-management-token"}


def test_old_call_bodies_survive_size_column_migration(tmp_path):
    from hscredit.web.service_calls import ServiceCalls
    from hscredit.web.storage import Workspace

    calls = ServiceCalls(Workspace(tmp_path))
    with calls.connection() as db:
        db.execute("CREATE TABLE calls (id TEXT PRIMARY KEY, service TEXT, started_at REAL, duration_ms REAL, status INTEGER, target TEXT, request_headers TEXT, response_headers TEXT, request_body BLOB NOT NULL, response_body BLOB NOT NULL)")
        db.execute("INSERT INTO calls VALUES (?,?,?,?,?,?,?,?,?,?)", ("old-id", "service", time.time(), 1, 200, "/predict", "[]", "[]", b'{"old":true}', b"ok"))
    calls.initialize()
    calls.initialize()
    detail = calls.detail("service", "old-id")
    assert detail["request_body"] == {"encoding": "utf-8", "text": '{"old":true}'}
    assert detail["response_body"]["text"] == "ok"


def test_response_code_table_matches_wire_and_service_document(tmp_path):
    from hscredit.web.prediction_response import PlatformCode

    with TestClient(create_app(tmp_path, token="platform-management-token", local_only=True)) as client:
        response = client.get("/api/services/response-codes", headers=ADMIN)
        response.raise_for_status()
        rows = response.json()
        assert [row["code"] for row in rows] == sorted(s.code for s in PlatformCode)
        by_code = {row["code"]: row for row in rows}
        for status in PlatformCode:
            row = by_code[status.code]
            assert (row["code"], row["message"], row["http_status"]) == status.value
            assert row["description"] and row["message"] == status.envelope("test")["message"]
        endpoint, token, admin = publish(client)
        schema = client.get(admin + "/schema", headers=ADMIN).json()
        operation = schema["paths"][endpoint]["post"]
        documented = {row["code"]: row for row in operation["x-response-codes"]}
        examples = [(http, e["value"]) for http, response in operation["responses"].items() for e in response["content"]["application/json"]["examples"].values()]
        assert set(documented) == {example["code"] for _, example in examples}
        for http, example in examples:
            row = documented[example["code"]]
            assert row == by_code[row["code"]]
            assert row["message"] == example["message"] and row["http_status"] == int(http)
        assert "200001" in documented and "202001" not in documented
        bad = client.post(endpoint, headers=token, json={"records": [{}]})
        assert (bad.json()["message"], bad.status_code) == (by_code["100002"]["message"], by_code["100002"]["http_status"])


def publish(client):
    response = client.post("/api/services", headers=ADMIN, json={"name": "规则", "rules": [{"name": "低分", "expression": "评分 < 500"}]})
    assert response.status_code == 201, response.text
    service = response.json()
    return service["endpoint"], {"Authorization": "Bearer " + service_token(client, service)}, "/api/services/" + service["id"]


@pytest.mark.parametrize("chunked", [False, True])
def test_request_and_log_budgets_preserve_wire_response_and_trace(tmp_path, monkeypatch, chunked):
    from hscredit.web import service_calls

    with TestClient(create_app(tmp_path)) as client:
        endpoint, token, admin = publish(client)
        body = '{"records":[{"评分":450}]}'.encode()
        headers = {**token, "Content-Type": "application/json"}
        monkeypatch.setattr(service_calls, "MAX_LOG_BODY_BYTES", 8)
        monkeypatch.setattr(service_calls, "MAX_PREDICTION_BYTES", len(body))
        ok = client.post(endpoint, content=body, headers=headers)
        assert ok.json()["data"]["predictions"][0]["prediction"] == 1
        detail = client.get(admin + "/calls/" + ok.headers["x-request-id"]).json()
        for field, size in (("request_body", len(body)), ("response_body", len(ok.content))):
            assert detail[field] == {"encoding": "omitted", "text": "〔未保存正文〕", "bytes": size}
        content = iter([body, b" "]) if chunked else body + b" "
        error = client.post(endpoint, headers=headers, content=content)
        assert error.status_code == 413 and error.json()["code"] == "100006"
        assert error.json()["traceId"] == error.headers["x-request-id"] == error.headers["x-trace-id"]
        detail = client.get(admin + "/calls/" + error.headers["x-request-id"]).json()
        assert detail["status"] == 413 and detail["request_body"]["bytes"] == len(body) + 1
        assert "413" in client.get(admin + "/schema").json()["paths"][endpoint]["post"]["responses"]


def test_wire_bodies_errors_and_access_scope(tmp_path):
    with TestClient(create_app(tmp_path, token="platform-management-token", local_only=True), raise_server_exceptions=False) as client:
        endpoint, token, admin = publish(client)
        _, _, other = publish(client)
        raw = ('{ "records": [{"评分":499,"流水":9876543210987654321},{"评分":500}] }\n').encode()
        headers = {**token, "Content-Type": "application/json", "Origin": "https://client.example", "Cookie": "a=secret", "X-API-Key": "secret"}
        cases = [(raw, headers, 200, "000000", "成功"), (raw, {"Content-Type": "application/json"}, 401, "300001", "Token 已过期或失效"), (b'{"records":', headers, 400, "100003", "请求格式无效"), (b'{"records":[{}]}', headers, 400, "100002", "必填字段缺失"), (b"\xff", headers, 400, "100003", "请求格式无效")]
        ids = []
        for body, auth, expected, code, message in cases:
            response = client.post(endpoint + "?channel=web&access_token=secret", headers=auth, content=body)
            assert response.status_code == expected, response.text
            call_id = response.headers["x-request-id"]
            envelope = response.json()
            assert set(envelope) == {"success", "code", "message", "detail", "traceId", "data"}
            assert envelope["success"] is (expected == 200)
            assert (envelope["code"], envelope["message"]) == (code, message)
            assert envelope["traceId"] == response.headers["x-trace-id"] == call_id
            ids.append(call_id)
            detail = client.get(admin + "/calls/" + call_id, headers=ADMIN).json()
            captured = detail["request_body"]
            encoded = base64.b64decode(captured["text"]) if captured["encoding"] == "base64" else captured["text"].encode()
            assert encoded == body
            assert detail["response_body"]["text"].encode() == response.content
            if expected == 200:
                assert envelope["detail"] is None
                assert envelope["data"]["classes"] == [0, 1]
                assert envelope["data"]["predictions"] == [{"prediction": 1, "probabilities": [0.0, 1.0]}, {"prediction": 0, "probabilities": [1.0, 0.0]}]
            else:
                assert envelope["data"] == {"errorCode": code, "errorMessage": message}
            assert detail["status"] == expected and detail["duration_ms"] >= 0
            assert detail["target"].startswith(endpoint + "?channel=web")
            assert "secret" not in str(detail)
            assert token["Authorization"] not in str(detail)
        assert len(set(ids)) == len(ids)
        assert client.get(admin + "/calls", headers=token).status_code == 401
        assert client.get(other + "/calls/" + ids[0], headers=ADMIN).status_code == 404
        page = client.get(admin + "/calls", headers=ADMIN, params={"page": 2, "page_size": 2, "failed_only": True}).json()
        assert page["retention_days"] is None and page["total"] == 4
        assert [row["id"] for row in page["items"]] == [ids[2], ids[1]]
        assert all("request_body" not in row and "response_body" not in row for row in page["items"])
        assert client.get(admin + "/calls", headers=ADMIN, params={"call_id": ids[0]}).json()["total"] == 1
        schema = client.get(endpoint.replace("/predict", "/openapi.json"), headers=token)
        assert schema.status_code == 200 and "x-request-id" not in schema.headers

        client.patch(admin, headers=ADMIN, json={"enabled": False})
        offline = client.post(endpoint, content=raw, headers=headers)
        record = client.get(admin + "/calls/" + offline.headers["x-request-id"], headers=ADMIN).json()
        assert record["status"] == offline.status_code == 503
        assert offline.json()["code"] == "900002"
        assert record["response_body"]["text"] == offline.text


def test_retention_prunes_old_rows_per_service_and_on_restart(tmp_path):
    path = tmp_path / "services" / "calls.sqlite3"
    with TestClient(create_app(tmp_path)) as client:
        endpoint, token, admin = publish(client)
        other_endpoint, other_token, other_admin = publish(client)

        def predict(i):
            response = client.post(endpoint, headers=token, json={"records": [{"评分": i}]})
            assert response.status_code == 200
            return response.headers["x-request-id"]

        with ThreadPoolExecutor(max_workers=5) as executor:
            ids = list(executor.map(predict, range(10)))
        assert len(set(ids)) == client.get(admin + "/calls").json()["total"] == 10
        other_id = client.post(other_endpoint, headers=other_token, json={"records": [{"评分": 100}]}).headers["x-request-id"]
        with sqlite3.connect(path) as db:
            db.execute("UPDATE calls SET started_at=? WHERE id IN (?,?)", (time.time() - 4 * DAY, ids[0], other_id))
        for invalid in (0, -1, True, 0.5):
            assert client.put(admin + "/retention", json={"retention_days": invalid}).status_code == 422
        assert client.put(admin + "/retention", json={}).status_code == 422
        assert client.put(admin + "/retention", json={"retention_days": 2}).status_code == 200
        assert client.get(admin + "/calls/" + ids[0]).status_code == 404
        assert client.get(other_admin + "/calls/" + other_id).status_code == 200
        with sqlite3.connect(path) as db:
            assert not db.execute("SELECT 1 FROM calls WHERE id=?", (ids[0],)).fetchone()
            db.execute("UPDATE calls SET started_at=? WHERE id=?", (time.time() - 3 * DAY, ids[1]))

    with TestClient(create_app(tmp_path)) as client:
        page = client.get(admin + "/calls").json()
        assert page["retention_days"] == 2 and page["total"] == 8
        with sqlite3.connect(path) as db:
            assert not db.execute("SELECT 1 FROM calls WHERE id=?", (ids[1],)).fetchone()
            db.execute("UPDATE calls SET started_at=? WHERE id=?", (time.time() - 3 * DAY, ids[2]))
        assert client.get(admin + "/calls/" + ids[2]).status_code == 404
        assert client.put(admin + "/retention", json={"retention_days": None}).status_code == 200
        assert client.get(admin + "/calls/" + ids[2]).status_code == 404
        assert client.get(admin + "/calls").json()["retention_days"] is None
        assert client.get(other_admin + "/calls/" + other_id).status_code == 200


def test_internal_error_keeps_actual_http_response(tmp_path, monkeypatch):
    from hscredit.web import serving

    with TestClient(create_app(tmp_path), raise_server_exceptions=False) as client:
        endpoint, token, admin = publish(client)

        def unavailable(_path):
            raise RuntimeError("制品读取失败")

        monkeypatch.setattr(serving.joblib, "load", unavailable)
        response = client.post(endpoint, headers=token, json={"records": [{"评分": 501}]})
        assert response.status_code == 500
        assert response.json()["code"] == "900001"
        assert response.json()["traceId"] == response.headers["x-trace-id"] == response.headers["x-request-id"]
        record = client.get(admin + "/calls/" + response.headers["x-request-id"]).json()
        assert record["status"] == 500
        assert record["response_body"]["text"].encode() == response.content


def test_public_errors_match_documented_codes_and_trace_headers(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        endpoint, token, admin = publish(client)
        responses = client.get(admin + "/schema").json()["paths"][endpoint]["post"]["responses"]
        payload = {"records": [{"评分": 500}]}
        cases = [
            (client.post(endpoint, headers=token, json={}), 400, "100002"),
            (client.post(endpoint, headers=token, json={"records": []}), 400, "100001"),
            (client.post(endpoint, headers=token, json={"records": [{"评分": "非数值"}]}), 422, "200001"),
            (client.post(endpoint + "?method=bad", headers=token, json=payload), 400, "100001"),
            (client.post(endpoint, headers={**token, "Content-Type": "text/plain"}, content="x"), 415, "100005"),
            (client.post(endpoint, headers={**token, "Host": "remote.example"}, json=payload), 403, "300004"),
            (client.post("/services/" + "0" * 32 + "/predict", json=payload), 404, "501001"),
            (client.get(endpoint), 405, "100004"),
        ]
        for response, status, code in cases:
            body = response.json()
            assert response.status_code == status
            example = responses[str(status)]["content"]["application/json"]["examples"][code]["value"]
            assert body.keys() == example.keys()
            assert (body["success"], body["code"], body["message"], body["data"]) == (False, code, example["message"], example["data"])
            assert body["traceId"] == response.headers["x-trace-id"]
        assert "POST" in cases[-1][0].headers["allow"]
