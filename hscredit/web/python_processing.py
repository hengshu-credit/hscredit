"""本机脚本加工接口。预览在子进程执行，保存只发布预览时生成的数据快照。"""

import hashlib
import io
import keyword
import os
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore
from typing import Optional
from uuid import uuid4

import pandas as pd
from fastapi import HTTPException, Request
from pydantic import BaseModel, Field, StrictBool

from .jobs import terminate_process_tree
from .processing import DatasetConflict
from .storage import MAX_DATASET_COLUMNS, MAX_DATASET_ROWS, now, records

SCRIPT_TIMEOUT = 60
PREVIEW_TTL = 15 * 60
MAX_PREVIEW_BYTES = 256 * 1024**2


class PythonPreview(BaseModel):
    class Config:
        extra = "forbid"

    expected_revision: int = Field(ge=1)
    code: str = Field(min_length=1, max_length=200000)
    function_name: str = Field(min_length=1, max_length=150)
    trusted: StrictBool = False


class PythonApply(BaseModel):
    class Config:
        extra = "forbid"

    expected_revision: int = Field(ge=1)
    preview_id: str = Field(min_length=32, max_length=32)
    save_as: StrictBool = True
    name: Optional[str] = Field(default=None, max_length=150)


def run_script(data, code, name):
    """通过 Parquet 传递输入和输出，避免在服务进程执行用户代码或反序列化 Python 对象。"""
    worker = Path(__file__).with_name("_processing_worker.py").resolve()
    with TemporaryDirectory(prefix="hscredit-processing-") as tmp:
        root = Path(tmp)
        data.attrs.clear()
        data.to_parquet(root / "input.parquet", index=False)
        (root / "transform.py").write_bytes(code.encode("utf-8"))
        command = [sys.executable, "-X", "utf8", str(worker), name, str(MAX_DATASET_ROWS), str(MAX_DATASET_COLUMNS)]
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(worker.parents[2]), env.get("PYTHONPATH"))))
        with (root / "stderr.log").open("w+b") as errors:
            process = subprocess.Popen(command, cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=errors, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                status = process.wait(timeout=SCRIPT_TIMEOUT)
            except subprocess.TimeoutExpired:
                terminate_process_tree(process)
                raise ValueError(f"Python 加工超时（{SCRIPT_TIMEOUT} 秒），请检查脚本") from None
            if status:
                errors.seek(max(0, errors.tell() - 4096))
                message = errors.read(4096).decode("utf-8", errors="replace").strip()
                # 原生库退出时可能在工作进程的行号和异常之后追加诊断。
                lines = message.splitlines()
                failure = next((line for line in reversed(lines) if line.startswith("Python 加工失败")), None)
                raise ValueError(failure or (lines[-1] if lines else f"Python 加工进程异常退出（退出码 {status}）"))
        output = root / "output.parquet"
        if not output.is_file() or output.resolve().parent != root.resolve():
            raise ValueError("Python 加工未生成数据表，请检查入口方法和返回值")
        if output.stat().st_size > MAX_PREVIEW_BYTES:
            raise ValueError("加工后的 Parquet 文件超过 256 MB，请减少返回的行数或字段数")
        return output.read_bytes()


def preview_result(data, result, revision):
    """字段增删、类型变化及加工前后独立的样例，允许行数、行序不同。"""
    stats = []
    for name in result:
        series = result[name]
        stats.append({"字段": name, "处理前类型": str(data[name].dtype) if name in data else "—", "处理后类型": str(series.dtype), "缺失数": int(series.isna().sum()), "唯一值数": int(series.nunique())})
    added = [col for col in result if col not in data]
    removed = [col for col in data if col not in result]
    # 宽表优先展示变化的字段，完整输出保留在待发布快照中。
    common = [col for col in result if col in data]
    before = records(data.head(20)[(removed + common)[:50]])
    after = records(result.head(20)[(added + common)[:50]])
    return {"revision": revision, "rows": len(result), "columns": len(result.columns), "added": added, "removed": removed, "statistics": stats, "before": before, "after": after}


def python_available(connection, local_only):
    return bool(local_only and connection.client and connection.client.host in {"127.0.0.1", "::1"})


def install_python_processing(app, workspace, local_only):
    """工作区独立维护短期预览，使用一次性标识绑定源数据集与版本。"""
    snapshots = OrderedDict()
    slots = BoundedSemaphore(2)

    def check_local(connection):
        if not python_available(connection, local_only):
            raise HTTPException(403, "Python 加工仅支持通过本机回环地址访问本机模式的平台")

    def source_version(identifier, revision):
        meta = workspace.dataset_version(identifier, include_examples=False)
        if meta.get("kind") == "graph":
            raise ValueError("Python 加工仅支持表格数据集")
        if meta.get("revision", 1) != revision:
            raise DatasetConflict("数据集已更新，请刷新后重新运行脚本预览")
        return meta

    @app.post("/api/datasets/{identifier}/processing/python/preview")
    def preview(identifier: str, request: PythonPreview, connection: Request):
        check_local(connection)
        if not request.trusted:
            raise HTTPException(403, "请确认脚本可信后再运行")
        name = request.function_name.strip()
        if not name.isidentifier() or keyword.iskeyword(name):
            raise ValueError("请填写有效的 Python 入口方法名，不含括号和参数")
        if not slots.acquire(blocking=False):
            raise HTTPException(429, "正在计算其他 Python 加工预览，请稍后重试")
        try:
            revision = request.expected_revision
            source_version(identifier, revision)
            data = workspace.read_dataset(identifier, revision)
            payload = run_script(data, request.code, name)
            try:
                result = workspace.normalize_frame(pd.read_parquet(io.BytesIO(payload)))
                response = preview_result(data, result, revision)
            except (ValueError, TypeError, OverflowError) as exc:
                raise ValueError(f"无法读取加工结果，请返回可保存的普通表格字段：{exc}") from exc
            preview_id = uuid4().hex
            processing = {"engine": "Python", "function_name": name, "script_sha256": hashlib.sha256(request.code.encode("utf-8")).hexdigest(), "source_dataset_id": identifier, "source_revision": revision, "description": f"Python 加工：{name}（{len(data)} → {len(result)} 行）"}
            with workspace.lock:
                source_version(identifier, revision)
                timestamp = time.monotonic()
                while snapshots and timestamp - next(iter(snapshots.values()))[0] >= PREVIEW_TTL:
                    snapshots.popitem(last=False)
                snapshots[preview_id] = (timestamp, processing, payload)
                while len(snapshots) > 4 or sum(len(item[2]) for item in snapshots.values()) > MAX_PREVIEW_BYTES:
                    snapshots.popitem(last=False)
            return {**response, "preview_id": preview_id}
        finally:
            slots.release()

    @app.post("/api/datasets/{identifier}/processing/python/apply")
    def apply(identifier: str, request: PythonApply, connection: Request):
        check_local(connection)
        with workspace.lock:
            meta = source_version(identifier, request.expected_revision)
            snapshot = snapshots.get(request.preview_id)
            if not snapshot or time.monotonic() - snapshot[0] >= PREVIEW_TTL:
                snapshots.pop(request.preview_id, None)
                raise DatasetConflict("加工预览已失效，请重新运行脚本预览")
            _, processing, payload = snapshot
            if (identifier, request.expected_revision) != (processing["source_dataset_id"], processing["source_revision"]):
                raise DatasetConflict("加工预览与当前数据集或版本不匹配，请重新运行脚本预览")
            if request.save_as and not (request.name or "").strip():
                raise ValueError("请填写新数据集名称")
            if not request.save_as and (meta.get("storage") == "indices" or meta.get("splitting")):
                raise DatasetConflict("划分子集和中间分组只能另存为新数据集")
            result = pd.read_parquet(io.BytesIO(payload))
            processing = {**processing, "at": now()}
            if request.save_as:
                saved = workspace.add_dataset(result, request.name, processing=processing, defaults=meta)
            else:
                saved = workspace.replace_dataset(identifier, result, expected_revision=request.expected_revision, processing=processing)
            del snapshots[request.preview_id]
            return saved
