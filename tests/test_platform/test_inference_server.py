"""独立端口与工作台共用制品、鉴权及日志，验证并发请求之间的隔离。"""

import asyncio
import io
import threading

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from hscredit.web import create_app, create_inference_app
from hscredit.web.inference_batch import PredictionBatches, numeric_signature
from hscredit.web.prediction_response import PlatformCode, PredictionError
from tests.test_platform.service_client import service_token


def publish(admin):
    data = pd.DataFrame({"分数": [-2.0, -1.0, 1.0, 2.0]})
    model = LogisticRegression().fit(data, [0, 0, 1, 1])
    file = io.BytesIO()
    joblib.dump(model, file)
    response = admin.post("/api/services/upload", files={"file": ("信用模型.joblib", file.getvalue())}, data={"name": "信用模型", "trusted": "true"})
    assert response.status_code == 201, response.text
    return response.json(), model


def test_inference_has_no_management_and_survives_admin_restart(tmp_path):
    app = create_inference_app(tmp_path, local_only=True)
    assert not hasattr(app.state, "jobs")
    with TestClient(app, base_url="http://127.0.0.1:8766") as api:
        assert set(p.name for p in tmp_path.iterdir()) == {"services"}
        for url in ("/", "/api/health", "/api/jobs", "/api/datasets", "/api/services", "/openapi.json"):
            assert api.get(url).status_code == 404
        assert api.post("/api/services", json={"name": "禁止发布"}).status_code == 404
        with TestClient(create_app(tmp_path)) as admin:
            service, _ = publish(admin)
            prefix = "/services/" + service["id"]
            token = {"Authorization": "Bearer " + service_token(api, service)}
            body = {"records": [{"分数": 1.5}]}
            resp = api.post(service["endpoint"], json=body, headers=token)
            assert resp.status_code == 200
            assert resp.json()["traceId"] == resp.headers["X-Request-ID"]
            assert api.get(prefix + "/token/expiry", headers=token).is_success
            doc = api.get(prefix + "/openapi.json", headers=token).json()
            assert doc["servers"][0]["url"] == "http://127.0.0.1:8766"
            assert service["endpoint"] in doc["paths"]
            record = admin.get("/api" + prefix + "/calls/" + resp.headers["X-Request-ID"]).json()
            assert record["status"] == 200
            assert api.post(service["endpoint"], json=body, headers={**token, "host": "external.example"}).status_code == 403
        # 工作台退出不能释放或重置独立进程所需的服务状态。
        assert api.post(service["endpoint"], json=body, headers=token).status_code == 200
        with TestClient(create_app(tmp_path)) as restarted:
            assert restarted.patch("/api" + prefix, json={"enabled": False}).is_success
            assert api.post(service["endpoint"], json=body, headers=token).status_code == 503
            assert restarted.patch("/api" + prefix, json={"enabled": True}).is_success
            assert api.post(service["endpoint"], json=body, headers=token).is_success
            assert restarted.put("/api" + prefix + "/credentials", json={"username": "甲", "password": "新密码"}).is_success
            assert api.post(service["endpoint"], json=body, headers=token).status_code == 401
            new_token = {"Authorization": "Bearer " + service_token(api, service, "甲", "新密码")}
            assert api.post(service["endpoint"], json=body, headers=new_token).is_success
            assert restarted.get("/api" + prefix + "/calls").json()["total"] == 6


def test_standalone_shared_listener_rejects_local_default_credentials(tmp_path):
    with TestClient(create_app(tmp_path)) as admin, TestClient(create_inference_app(tmp_path)) as api:
        service, _ = publish(admin)
        token = service_token(admin, service)
        prefix = "/services/" + service["id"]
        assert api.post(prefix + "/token", json={"username": "hscredit", "password": "hscreditlab"}).status_code == 503
        assert api.post(service["endpoint"], json={"records": [{"分数": 1}]}, headers={"Authorization": "Bearer " + token}).status_code == 503
        assert admin.put("/api" + prefix + "/credentials", json={"username": "自己", "password": "独立密码"}).is_success
        token = service_token(api, service, "自己", "独立密码")
        response = api.post(service["endpoint"], json={"records": [{"分数": 1}]}, headers={"Authorization": "Bearer " + token})
        assert response.is_success
        detail = admin.get("/api" + prefix + "/calls/" + response.headers["X-Request-ID"]).json()
        assert detail["request_body"]["encoding"] == "omitted"


def test_batch_auth_order_and_error_isolation(tmp_path, monkeypatch):
    from hscredit.web import serving

    app = create_inference_app(tmp_path, local_only=True)
    with TestClient(create_app(tmp_path)) as admin, TestClient(app) as api:
        service, model = publish(admin)
        other, _ = publish(admin)
        auth = "Bearer " + service_token(api, service)
        wrong = "Bearer " + service_token(api, other)
        calls = []
        original = serving.predict_records

        def observed(model, frame, method, threshold):
            calls.append(frame["分数"].tolist())
            if (frame["分数"] == 999).any():
                raise ValueError("单笔测试错误")
            return original(model, frame, method, threshold)

        monkeypatch.setattr(serving, "predict_records", observed)
        batches = app.state.prediction_batches
        rows = [{"分数": 2.0}, {"分数": -1.0}, {"分数": 1.0}]
        items = [(rows[:2], auth), ([{"分数": -9.0}], wrong), (rows[2:], auth), ([{"其他": 1.0}], auth)]
        result = batches.execute(service["id"], "all", items)
        assert calls == [[2.0, -1.0, 1.0]]
        assert result[1].status is PlatformCode.TOKEN_INVALID
        assert result[3].status is PlatformCode.REQUIRED_FIELD_MISSING
        assert [r["prediction"] for r in result[0]["predictions"] + result[2]["predictions"]] == [1, 0, 1]
        pred = [r["probabilities"] for r in result[0]["predictions"] + result[2]["predictions"]]
        np.testing.assert_allclose(pred, model.predict_proba(pd.DataFrame(rows)))

        async def run():
            async def single(value):
                return await batches.submit(service["id"], "all", [{"分数": value}], auth, None)

            return await asyncio.gather(single(1.0), single(999.0), single(-1.0), return_exceptions=True)

        answers = asyncio.run(run())
        assert answers[0]["predictions"][0]["prediction"] == 1
        assert isinstance(answers[1], PredictionError)
        assert answers[2]["predictions"][0]["prediction"] == 0
        assert [1.0, 999.0, -1.0] in calls


def test_batch_limits_backpressure_and_cancellation():
    entered, release = threading.Event(), threading.Event()
    calls = []

    def compute(identifier, method, items):
        calls.append((identifier, method, len(items)))
        entered.set()
        assert release.wait(5)
        return [r for r, _ in items]

    async def run():
        batches = PredictionBatches(compute, max_pending=4, max_requests=2, max_rows=2)

        def call(i):
            return batches.submit("模型", "all", [{"分数": i}], "token", None)

        active = [asyncio.create_task(call(i)) for i in range(4)]
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            with pytest.raises(PredictionError) as exc:
                await call(5)
            assert exc.value.status == PlatformCode.SERVICE_UNAVAILABLE
            active[-1].cancel()
        finally:
            release.set()
        result = await asyncio.gather(*active, return_exceptions=True)
        await batches.drain()
        assert isinstance(result[-1], asyncio.CancelledError)
        assert [v[0]["分数"] for v in result[:3]] == [0, 1, 2]
        assert not batches.queues and batches.pending == 0
        assert calls == [("模型", "all", 2), ("模型", "all", 1)]

    asyncio.run(run())


def test_batch_only_composes_compatible_numeric_inputs():
    assert numeric_signature([{"a": 1}]) != numeric_signature([{"a": 1.0}])
    for x in [None, "1", True, 2**60, float("nan"), [1]]:
        assert numeric_signature([{"a": x}]) is None
    assert numeric_signature([{"a": 1}, {"a": 1.0}]) is None
    assert numeric_signature([{"a": 1}] * 129) is None


def test_inference_command(monkeypatch, tmp_path):
    from hscredit import cli, web

    calls = []
    monkeypatch.setattr(web, "launch_inference", lambda **kwargs: calls.append(kwargs))
    assert cli.main(["serve", "--data-dir", str(tmp_path)]) == 0
    assert calls == [{"host": "127.0.0.1", "port": 8766, "data_dir": str(tmp_path)}]
