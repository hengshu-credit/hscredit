"""并发请求合并、缓存失效、调度上限以及在线推理隔离的回归测试。"""

import io
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from hscredit.web import create_app
from hscredit.web.cache import ReadCache
from hscredit.web.serving import ModelCache
from tests.test_platform.service_client import service_token


def test_single_flight_lru_and_failed_read():
    cache = ReadCache(3, 5)
    entered, release = Event(), Event()
    calls = []

    def read():
        calls.append(1)
        entered.set()
        assert release.wait(10)
        return b"abc"

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(cache.get, "A", read) for _ in range(8)]
        assert entered.wait(5)
        assert cache.get("B", lambda: b"ab") == b"ab"
        release.set()
        assert [f.result() for f in futures] == [b"abc"] * 8
    assert len(calls) == 1
    cache.get("C", lambda: b"12")
    assert cache.get("B", lambda: b"new") == b"new"
    with pytest.raises(ValueError):
        cache.get("D", lambda: int("invalid"))
    assert cache.get("D", lambda: b"ok") == b"ok"


def test_preview_shared_filter_projection_and_invalidation(tmp_path, monkeypatch):
    with TestClient(create_app(tmp_path)) as client:
        ws = client.app.state.workspace
        df = pd.DataFrame({"甲": np.arange(1000, dtype="int32"), "乙": ["B", "A"] * 500, "丙": 2**55})
        asset = ws.add_dataset(df, "宽表")
        url = f"/api/datasets/{asset['id']}/preview"
        reads = []
        original = ws.read_dataset

        def read(*args, **kwargs):
            reads.append(kwargs["columns"])
            return original(*args, **kwargs)

        monkeypatch.setattr(ws, "read_dataset", read)
        body = {"filters": {"乙": ["B"]}, "columns": ["甲"]}
        with ThreadPoolExecutor(max_workers=6) as pool:
            pages = list(pool.map(lambda i: client.post(url, params={"page": i % 2 + 1}, json=body).json(), range(12)))
        assert reads == [["乙"]]
        assert pages[0]["total"] == 500 and pages[0]["rows"][0] == {"甲": 0}
        assert pages[1]["rows"][0] == {"甲": 40}
        assert client.post(url, json=dict(body, columns=["丙"])).json()["rows"][0] == {"丙": str(2**55)}
        assert client.post(url, json=dict(body, columns=["未知"])).status_code == 400
        assert client.post(url, json={"columns": ["甲"], "query": "A"}).json()["total"] == 500
        ws.replace_dataset(asset["id"], df.assign(甲=8), expected_revision=1, processing={"description": "更新"})
        assert client.post(url, json=body).json()["rows"][0] == {"甲": 8}
        assert client.post(url + "?revision=1", json=body).json()["rows"][0] == {"甲": 0}
        ws.delete_dataset(asset["id"])
        assert client.post(url, json=body).status_code == 404


def test_concurrent_admission_etag_stop_and_restart(tmp_path, monkeypatch):
    with TestClient(create_app(tmp_path)) as client:
        manager = client.app.state.jobs
        monkeypatch.setattr(manager, "enqueue", lambda key: None)
        asset = client.app.state.workspace.add_dataset(pd.DataFrame({"甲": [1, 2]}), "样本")
        empty = client.get("/api/jobs")
        assert client.get("/api/jobs", headers={"If-None-Match": empty.headers["etag"]}).status_code == 304
        body = {"kind": "interaction", "features": ["甲"], "dataset_id": asset["id"]}
        with ThreadPoolExecutor(max_workers=12) as pool:
            responses = list(pool.map(lambda _: client.post("/api/jobs", json=body), range(20)))
        assert sorted(r.status_code for r in responses) == [202] * 10 + [429] * 10
        assert manager.reserved == 0
        active = client.get("/api/jobs", headers={"If-None-Match": empty.headers["etag"]})
        assert len(active.json()) == 10
        key = active.json()[0]["id"]
        assert client.post(f"/api/jobs/{key}/stop").status_code == 202
        assert client.get("/api/jobs", headers={"If-None-Match": active.headers["etag"]}).json()[0]["status"] == "已停止"
        assert client.post("/api/jobs", json=body).status_code == 202
    with TestClient(create_app(tmp_path)) as client:
        jobs = client.get("/api/jobs").json()
        assert len(jobs) == 11 and all(row["status"] in {"已停止", "失败"} for row in jobs)


def test_cached_predictor_and_durable_concurrent_logs(tmp_path, monkeypatch):
    X = pd.DataFrame({"分数": [-1.0, 0.0, 1.0, 2.0]})
    model = LogisticRegression().fit(X, [0, 0, 1, 1])
    stream = io.BytesIO()
    joblib.dump(model, stream)
    with TestClient(create_app(tmp_path)) as client:
        service = client.post("/api/services/upload", files={"file": ("a.joblib", stream.getvalue())}, data={"name": "压测", "trusted": "true"}).json()
        auth = {"Authorization": "Bearer " + service_token(client, service)}
        loads = []
        load = joblib.load

        def count(path):
            loads.append(path)
            return load(path)

        monkeypatch.setattr(joblib, "load", count)

        def predict(i):
            result = client.post(service["endpoint"], headers=auth, json={"records": [{"分数": i % 4 - 1}]})
            assert result.status_code == 200
            body = result.json()
            assert body["data"]["predictions"][0]["prediction"] == int(i % 4 >= 2)
            return body["traceId"]

        with ThreadPoolExecutor(max_workers=16) as pool:
            ids = list(pool.map(predict, range(64)))
        assert len(loads) == 1
        admin = "/api/services/" + service["id"]
        records = client.get(admin + "/calls?page_size=100").json()
        assert len(set(ids)) == 64 and set(ids) == {r["id"] for r in records["items"]}
        client.patch(admin, json={"enabled": False})
        assert client.post(service["endpoint"], headers=auth, json={"records": [{"分数": 1}]}).status_code == 503


def test_model_file_replacement_and_private_models(tmp_path):
    path = tmp_path / "model.joblib"
    cache = ModelCache()
    joblib.dump(LogisticRegression(), path)
    first = cache.load(path, "digest")
    assert first is cache.load(path, "digest")
    replacement = tmp_path / "next.joblib"
    joblib.dump(LogisticRegression(C=2), replacement)
    replacement.replace(path)
    assert cache.load(path, "digest").C == 2
    joblib.dump(["状态"], path)
    assert cache.load(path, "other") is not cache.load(path, "other")
