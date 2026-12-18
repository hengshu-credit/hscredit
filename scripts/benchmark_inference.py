"""独立客户端压测在线推理。固定并发长连接，逐笔核对概率、分类、调用编号和日志总数。"""

import argparse
import io
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import urlsplit


def host(kind, root):
    from hscredit import web

    launch = web.launch if kind == "web" else web.launch_inference
    options = {"open_browser": False, "max_concurrent_jobs": 2} if kind == "web" else {}
    server = launch(port=0, data_dir=root, background=True, **options)
    try:
        print("READY " + server.url, flush=True)
        sys.stdin.readline()
    finally:
        server.stop()


@contextmanager
def server(kind, root):
    cmd = [sys.executable, "-u", "-m", "scripts.benchmark_inference", "--host-process", kind, "--directory", str(root)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", env=dict(os.environ, PYTHONIOENCODING="utf-8"), creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0) as proc:
        try:
            for line in proc.stdout:
                if line.startswith("READY "):
                    yield line[6:].strip().rstrip("/")
                    return
            raise RuntimeError("压测服务未能启动")
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=40)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=10)


def publish(client, url, model):
    import joblib
    from hscredit.web.service_auth import DEFAULT_PASSWORD, DEFAULT_USERNAME

    stream = io.BytesIO()
    joblib.dump(model, stream)
    service = client.post("/api/services/upload", data={"name": type(model).__name__, "trusted": "true"}, files={"file": ("model.joblib", stream.getvalue())}).raise_for_status().json()
    prefix = "/services/" + service["id"]
    token = client.post(url + prefix + "/token", json={"username": DEFAULT_USERNAME, "password": DEFAULT_PASSWORD}).raise_for_status().json()["data"]["access_token"]
    return service["endpoint"], {"Authorization": "Bearer " + token, "Content-Type": "application/json"}, "/api" + prefix + "/calls"


def measure(url, service, samples, model, label, concurrency, count, batch=1):
    endpoint, headers, _ = service
    inputs = samples.iloc[: 128 + batch]
    probabilities = model.predict_proba(inputs).tolist()
    labels = model.predict(inputs).tolist()
    rows = inputs.to_dict("records")
    payloads = [json.dumps({"records": rows[i : i + batch]}, separators=(",", ":")).encode() for i in range(128)]
    barrier = threading.Barrier(concurrency, timeout=90)
    port = urlsplit(url).port

    def worker(index):
        conn = HTTPConnection("127.0.0.1", port, timeout=60)
        times, ids = [], []
        try:
            for n in range(-1, count // concurrency):
                if n == 0:
                    barrier.wait()
                offset = (index + n * concurrency) % 128
                start = time.perf_counter()
                conn.request("POST", endpoint, body=payloads[offset], headers=headers)
                response = conn.getresponse()
                data = response.read()
                end = time.perf_counter()
                if response.status != 200:
                    raise RuntimeError(f"推理失败 HTTP {response.status}，{data[:256]!r}")
                body = json.loads(data)
                assert body["traceId"] == response.getheader("X-Request-ID")
                preds = body["data"]["predictions"]
                assert len(preds) == batch
                for i, pred in enumerate(preds, offset):
                    assert pred["prediction"] == labels[i] and abs(pred["probabilities"][1] - probabilities[i][1]) < 1e-8
                ids.append(body["traceId"])
                if n >= 0:
                    times.append((start, end))
        finally:
            conn.close()
        return times, ids

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(worker, range(concurrency)))
    samples = [run for times, _ in results for run in times]
    ids = {key for _, keys in results for key in keys}
    assert len(samples) == count and len(ids) == count + concurrency
    duration = max(end for _, end in samples) - min(start for start, _ in samples)
    values = sorted((end - start) * 1000 for start, end in samples)
    print(json.dumps({"场景": label, "并发": concurrency, "每次行数": batch, "请求": count, "P50毫秒": round(statistics.median(values), 2), "P95毫秒": round(values[math.ceil(0.95 * count) - 1], 2), "P99毫秒": round(values[math.ceil(0.99 * count) - 1], 2), "每秒请求": round(count / duration, 1)}, ensure_ascii=False), flush=True)
    return len(ids)


def mixed(client, dataset_id, wide_id, run):
    job = client.post("/api/jobs", json={"kind": "model", "workflow": True, "dataset_id": dataset_id, "models": ["random_forest"], "target": "逾期", "features": ["age_year", "loan_amt"], "model_params": {"random_forest": {"n_estimators": 160}}}).raise_for_status().json()
    progress = "/api/jobs/" + job["id"] + "/progress"
    deadline = time.monotonic() + 240

    def poll():
        if time.monotonic() > deadline:
            raise TimeoutError("训练任务超时")
        state = client.get(progress).raise_for_status().json()
        if state["status"] in ("失败", "已停止"):
            raise RuntimeError(state["message"])
        return state

    while True:
        state = poll()
        if state["status"] == "成功":
            raise RuntimeError("未捕获训练阶段，请检查任务配置")
        if state["status"] == "运行中" and state["progress"] >= 5:
            break
        time.sleep(0.05)
    stop = threading.Event()
    started = threading.Event()

    def preview():
        n = 0
        while not stop.is_set():
            t = time.perf_counter()
            res = client.post(f"/api/datasets/{wide_id}/preview?page_size=100&page={1 + n % 1000}", json={}).raise_for_status()
            assert res.json()["total"] == 100000
            n += 1
            started.set()
            stop.wait(max(0, 0.1 - (time.perf_counter() - t)))
        return n

    with ThreadPoolExecutor(max_workers=1) as pool:
        work = pool.submit(preview)
        try:
            if not started.wait(30):
                raise TimeoutError("后台预览未开始")
            assert poll()["status"] == "运行中"
            result = run()
            state = poll()
        finally:
            stop.set()
        pages = work.result()
    while poll()["status"] != "成功":
        time.sleep(0.3)
    print(json.dumps({"后台训练": "成功", "推理结束时": state["status"], "预览页数": pages}, ensure_ascii=False), flush=True)
    return result


def benchmark(isolated, count):
    import httpx
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from hscredit.utils.datasets import hscredit_dataset
    from hscredit.web.storage import Workspace
    from scripts.benchmark_web import wide_frame

    data = hscredit_dataset(columns=["age_year", "loan_amt", "MOB1"]).dropna()
    data = data[data.MOB1.ge(0)].sample(12000, random_state=42).reset_index(drop=True)
    X = data[["age_year", "loan_amt"]].astype(float)
    y = data.MOB1.gt(7).astype(int)
    lr = LogisticRegression(max_iter=1000).fit(X, y)
    forest = RandomForestClassifier(n_estimators=64, max_depth=8, random_state=42, n_jobs=1).fit(X, y)
    with tempfile.TemporaryDirectory(prefix="hscredit-inference-") as root, ExitStack() as stack:
        workspace = Workspace(root)
        asset = workspace.add_dataset(X.assign(逾期=y), "训练数据")
        wide = workspace.add_dataset(wide_frame(100000), "宽表")
        admin = stack.enter_context(server("web", root))
        url = stack.enter_context(server("inference", root)) if isolated else admin
        client = stack.enter_context(httpx.Client(base_url=admin, trust_env=False, timeout=60))
        logistic = publish(client, url, lr)
        trees = publish(client, url, forest)
        print("运行模式", "独立推理" if isolated else "同进程", flush=True)
        expected = 0
        for n in (1, 8, 32, 64):
            expected += measure(url, logistic, X, lr, "逻辑回归", n, count if n > 1 else count // 2)
        expected += measure(url, logistic, X, lr, "逻辑回归", 16, count // 2, batch=100)
        tree_count = measure(url, trees, X, forest, "随机森林", 32, count)
        expected += mixed(client, asset["id"], wide["id"], lambda: measure(url, logistic, X, lr, "逻辑回归＋后台训练与宽表预览", 32, count))
        for service, total in [(logistic, expected), (trees, tree_count)]:
            actual = client.get(service[2]).raise_for_status().json()["total"]
            assert actual == total, (actual, total)
        print("预测与日志校验通过", expected + tree_count, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated", action="store_true", help="使用独立推理进程")
    parser.add_argument("--requests", type=int, default=512, help="每组请求数，64 的正整数倍")
    parser.add_argument("--host-process", choices=("web", "inference"), help=argparse.SUPPRESS)
    parser.add_argument("--directory", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.host_process:
        return host(args.host_process, Path(args.directory))
    if args.requests <= 0 or args.requests % 64:
        parser.error("请求数必须为 64 的正整数倍")
    benchmark(args.isolated, args.requests)


if __name__ == "__main__":
    main()
