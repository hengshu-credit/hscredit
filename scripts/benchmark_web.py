"""在临时工作区启动真实 HTTP 服务，压测读取、任务和带鉴权的在线推理。"""

import argparse
import asyncio
import io
import json
import math
import statistics
import tempfile
import time
from datetime import datetime

import httpx
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from hscredit.utils.datasets import hscredit_dataset
from hscredit.web import launch
from hscredit.web.service_auth import DEFAULT_PASSWORD, DEFAULT_USERNAME
from hscredit.web.storage import Workspace, now, write_json


def wide_frame(rows):
    rng = np.random.default_rng(42)
    data = pd.DataFrame(rng.integers(0, 10000, (rows, 200), dtype=np.int32), columns=[f"字段{i:03d}" for i in range(200)])
    data["字段000"] = np.arange(rows)
    return data


def setup(root, rows, history):
    ws = Workspace(root)
    start = time.perf_counter()
    table = ws.add_dataset(wide_frame(rows), "宽表")
    emit("宽表入库", 行数=rows, 列数=200, 秒=round(time.perf_counter() - start, 3))
    for i in range(history):
        key = f"{i:032x}"
        folder = ws.path("jobs", key)
        folder.mkdir()
        write_json(folder / "metadata.json", dict(id=key, kind="model", dataset_id=table["id"], dataset_revision=1, dataset_name="宽表", status="成功", progress=100, created_at=now(), message="任务完成", artifacts=[], config={"kind": "model", "features": [c["name"] for c in table["columns"][:100]]}))
    return table


def emit(name, **metrics):
    print(json.dumps({"场景": name, **metrics}, ensure_ascii=False), flush=True)


def p95(values):
    return round(sorted(values)[math.ceil(0.95 * len(values)) - 1], 2)


async def measure(name, workers, repeat, request):
    async def worker(index):
        samples = []
        for i in range(repeat):
            start = time.perf_counter()
            response = await request(index, i)
            samples.append(((time.perf_counter() - start) * 1000, response.status_code, len(response.content)))
        return samples

    start = time.perf_counter()
    samples = sum(await asyncio.gather(*(worker(k) for k in range(workers))), [])
    elapsed = time.perf_counter() - start
    durations = [v[0] for v in samples]
    errors = sum(v[1] >= 400 for v in samples)
    emit(name, 并发=workers, 请求=len(samples), 错误=errors, P50毫秒=round(statistics.median(durations), 2), P95毫秒=p95(durations), 每秒请求=round(len(samples) / elapsed, 2), 平均字节=int(statistics.mean(v[2] for v in samples)))
    if errors:
        raise RuntimeError(f"{name} 出现 {errors} 次请求错误")


async def publish(client, model, sample):
    stream = io.BytesIO()
    joblib.dump(model, stream)
    service = (await client.post("/api/services/upload", data={"name": type(model).__name__, "trusted": "true"}, files={"file": ("model.joblib", stream.getvalue())})).raise_for_status().json()
    path = "/services/" + service["id"]
    token = (await client.post(path + "/token", json={"username": DEFAULT_USERNAME, "password": DEFAULT_PASSWORD})).raise_for_status().json()["data"]["access_token"]
    headers = {"Authorization": "Bearer " + token, "Content-Type": "application/json"}
    bodies = {n: sample.iloc[:n].to_json(orient="records", double_precision=15) for n in (1, 100)}

    def predict(rows=1):
        return client.post(path + "/predict", content='{"records":' + bodies[rows] + "}", headers=headers)

    for n in bodies:
        actual = (await predict(n)).raise_for_status().json()["data"]["predictions"]
        np.testing.assert_allclose([row["probabilities"] for row in actual], model.predict_proba(sample.iloc[:n]), atol=1e-8)
    return predict, "/api" + path + "/calls"


async def schedule(client, table, count):
    async def submit(i):
        start = time.perf_counter()
        response = await client.post("/api/jobs", json={"dataset_id": table["id"], "kind": "interaction", "features": [f"字段{i+1:03d}"], "bins": 10})
        response.raise_for_status()
        return response.json()["id"], (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    submitted = await asyncio.gather(*(submit(i) for i in range(count)))
    remaining = {key for key, _ in submitted}
    waits = []
    while remaining:
        if time.perf_counter() - start > 300:
            raise TimeoutError("任务未在 300 秒内完成")
        for key in list(remaining):
            status = (await client.get(f"/api/jobs/{key}/progress")).raise_for_status().json()
            if status["status"] in ("失败", "已停止"):
                raise RuntimeError(status["message"])
            if status["status"] == "成功":
                job = (await client.get(f"/api/jobs/{key}")).raise_for_status().json()
                assert job["result"]["interaction"]["total"] == table["rows"]
                assert any(file.endswith(".xlsx") for file in job["artifacts"])
                waits.append((datetime.fromisoformat(job["started_at"]) - datetime.fromisoformat(job["created_at"])).total_seconds())
                remaining.remove(key)
        if remaining:
            await asyncio.sleep(0.15)
    emit("交互任务", 任务数=count, 提交P95毫秒=p95([v for _, v in submitted]), 平均等待秒=round(statistics.mean(waits), 3), 总耗时秒=round(time.perf_counter() - start, 3))


async def read_benchmark(url, table):
    """请求互不相同的页面，区分磁盘读取与重复命中缓存的收益。"""
    path = "/api/datasets/" + table["id"] + "/preview"
    async with httpx.AsyncClient(base_url=url, trust_env=False, timeout=90) as client:
        for projected in (False, True):

            async def fetch(worker, i):
                index = worker * 8 + i + (32 if projected else 0)
                body = {"columns": [f"字段{k:03d}" for k in range(40)]} if projected else {}
                result = await client.post(path, params={"page": 1 + index, "page_size": 100, "revision": 1}, json=body)
                assert result.json()["rows"][0]["字段000"] == index * 100
                return result

            await measure("不同页·请求前40列" if projected else "不同页·全部200列", 4, 8, fetch)


async def benchmark(url, table, tasks):
    data = hscredit_dataset(columns=["age_year", "loan_amt", "MOB1"]).dropna()
    data = data[data.MOB1.ge(0)].sample(12000, random_state=42)
    X = data[["age_year", "loan_amt"]].astype(float)
    y = data.MOB1.gt(7).astype(int)
    async with httpx.AsyncClient(base_url=url, trust_env=False, timeout=90) as client:
        lr, calls = await publish(client, LogisticRegression(max_iter=1000).fit(X, y), X)
        forest, forest_calls = await publish(client, RandomForestClassifier(n_estimators=64, max_depth=8, random_state=42, n_jobs=1).fit(X, y), X)
        path = "/api/datasets/" + table["id"] + "/preview"

        def page(_, i):
            return client.post(path, params={"page": 1 + (i * 17) % (table["rows"] // 100), "page_size": 100, "revision": 1}, json={})

        first = (await page(0, 0)).raise_for_status().json()
        assert len(first["rows"]) == 100 and first["total"] == table["rows"]
        await measure("宽表翻页", 4, 8, page)
        await measure("重复筛选", 4, 6, lambda _, i: client.post(path, json={"filters": {"字段001": ["101", "222"]}}))
        await measure("任务列表", 4, 6, lambda *_: client.get("/api/jobs"))
        for concurrency in (1, 8, 32):
            await measure("逻辑回归单笔", concurrency, 192 // concurrency, lambda *_: lr())
        await measure("逻辑回归百笔", 16, 8, lambda *_: lr(100))
        await measure("随机森林单笔", 16, 8, lambda *_: forest())
        await asyncio.gather(measure("混合推理", 12, 16, lambda *_: lr()), measure("混合翻页", 4, 8, page))
        for endpoint, expected in [(calls, 2 + 192 * 4 + 128), (forest_calls, 2 + 128)]:
            assert (await client.get(endpoint)).raise_for_status().json()["total"] == expected, "预测日志条数不一致"
        if tasks:
            await schedule(client, table, tasks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=100000)
    parser.add_argument("--history", type=int, default=500)
    parser.add_argument("--tasks", type=int, choices=range(11), default=6)
    parser.add_argument("--browser", action="store_true", help="仅启动宽表测试页面，退出时清理临时目录")
    parser.add_argument("--distinct", action="store_true", help="只压测互不重复的页面，至少需要 6400 行")
    args = parser.parse_args()
    if args.distinct and args.rows < 6400:
        parser.error("独立页面压测至少需要 6400 行")
    if not 100 <= args.rows <= 2000000 or args.history < 0:
        parser.error("行数范围 100 至 200 万，历史任务数不得为负")
    with tempfile.TemporaryDirectory(prefix="hscredit-bench-") as folder:
        table = setup(folder, args.rows, args.history)
        server = launch(port=0, background=True, open_browser=False, data_dir=folder, max_concurrent_jobs=2)
        try:
            if args.browser:
                input("按回车结束页面压测。")
            elif args.distinct:
                asyncio.run(read_benchmark(server.url, table))
            else:
                asyncio.run(benchmark(server.url, table, args.tasks))
        finally:
            server.stop()


if __name__ == "__main__":
    main()
