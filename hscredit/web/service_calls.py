"""持久化推理调用，在管理端按服务检索并按保留期限清理。"""

import asyncio
import base64
import json
import logging
import re
import sqlite3
import time
from contextlib import asynccontextmanager, closing, contextmanager, suppress
from urllib.parse import unquote_plus
from uuid import uuid4

from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException
from starlette.requests import Request

from .prediction_response import PlatformCode, platform_response

logger = logging.getLogger(__name__)
DAY = 86400
MAX_PREDICTION_BYTES = 8 * 1024**2
MAX_LOG_BODY_BYTES = 64 * 1024
_PREDICTION = re.compile(r"/([a-f0-9]{32})/predict$")
CREDENTIAL_NAME = re.compile(r"authorization|cookie|token|api[-_]?key|password|secret|credential|signature", re.I)


def _safe_headers(headers):
    # 使用键值对列表保留重复头，凭据只留名称。
    pairs = [(key.decode("latin-1"), value.decode("latin-1")) for key, value in headers]
    return [(key, "〔已隐藏〕" if CREDENTIAL_NAME.search(key) else value) for key, value in pairs]


def _safe_query(raw):
    parts = raw.decode("latin-1").split("&")
    for index, item in enumerate(parts):
        key, separator, _ = item.partition("=")
        if separator and CREDENTIAL_NAME.search(unquote_plus(key)):
            parts[index] = key + "=〔已隐藏〕"
    return "&".join(parts)


def _body_view(body, size):
    if size == -1:
        return {"encoding": "omitted", "text": "〔超限正文未读取〕", "bytes": None}
    if size is not None and size > len(body):
        return {"encoding": "omitted", "text": "〔未保存正文〕", "bytes": size}
    try:
        return {"encoding": "utf-8", "text": body.decode("utf-8")}
    except UnicodeDecodeError:
        return {"encoding": "base64", "text": base64.b64encode(body).decode("ascii")}


class ServiceCalls:
    """保存调用摘要和按策略采集的正文。"""

    def __init__(self, workspace):
        self.path = workspace.root / "services" / "calls.sqlite3"
        self._queue = None

    @asynccontextmanager
    async def running(self, app):
        """两种入口共用限流、日志写入及保留期限清理的生命周期。"""
        from anyio import CapacityLimiter

        app.state.prediction_slots = CapacityLimiter(8)
        await asyncio.to_thread(self.initialize)
        await self.start_writer()
        cleanup = asyncio.create_task(self.maintain())
        try:
            yield
        finally:
            await app.state.prediction_batches.drain()
            cleanup.cancel()
            with suppress(asyncio.CancelledError):
                await cleanup
            await self.close_writer()

    async def start_writer(self):
        """单写者按已到达的请求合并提交，队列满时反压，响应前仍等待事务完成。"""
        self._queue = asyncio.Queue(maxsize=128)
        self._writer = asyncio.create_task(self._write_batches(self._queue))

    async def close_writer(self):
        if self._queue is not None:
            queue, self._queue = self._queue, None
            await queue.put(None)
            await self._writer

    async def record(self, *args):
        queue = self._queue
        if queue is None:
            return await run_in_threadpool(self.append, *args)
        done = asyncio.get_running_loop().create_future()
        await queue.put((args, done))
        await done

    async def _write_batches(self, queue):
        connection = None

        def save(batch):
            nonlocal connection
            if connection is None:
                connection = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
            with connection:
                connection.executemany(self.INSERT, [self._values(*args) for args, _ in batch])

        try:
            while True:
                item = await queue.get()
                if item is None:
                    return
                batch = [item]
                stopping = False
                while len(batch) < 64 and not queue.empty():
                    item = queue.get_nowait()
                    if item is None:
                        stopping = True
                        break
                    batch.append(item)
                try:
                    await asyncio.to_thread(save, batch)
                except Exception as exc:
                    for _, done in batch:
                        if not done.done():
                            done.set_exception(exc)
                else:
                    for _, done in batch:
                        if not done.done():
                            done.set_result(None)
                if stopping:
                    return
        finally:
            if connection is not None:
                await asyncio.to_thread(connection.close)

    @contextmanager
    def connection(self):
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            db.row_factory = sqlite3.Row
            with db:
                yield db

    def initialize(self):
        with self.connection() as db:
            db.execute("PRAGMA auto_vacuum=FULL")
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS retention (
                    service TEXT PRIMARY KEY, days INTEGER NOT NULL CHECK(days > 0)
                );
                CREATE TABLE IF NOT EXISTS calls (
                    id TEXT PRIMARY KEY, service TEXT NOT NULL, started_at REAL NOT NULL,
                    duration_ms REAL NOT NULL, status INTEGER NOT NULL, target TEXT NOT NULL,
                    request_headers TEXT NOT NULL, response_headers TEXT NOT NULL,
                    request_body BLOB NOT NULL, response_body BLOB NOT NULL
                );
                CREATE INDEX IF NOT EXISTS calls_by_service ON calls(service, started_at DESC, id DESC);
            """,
            )
            # 工作台与独立服务可能同时升级同一个日志库。
            db.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(calls)")}
            for column in ("request_size", "response_size"):
                if column not in columns:
                    db.execute(f"ALTER TABLE calls ADD COLUMN {column} INTEGER")
        self.purge()

    @staticmethod
    def _days(db, service):
        policy = db.execute("SELECT days FROM retention WHERE service=?", (service,)).fetchone()
        return policy["days"] if policy else None

    def set_retention(self, service, days):
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            previous = self._days(db, service)
            limits = [value for value in (previous, days) if value is not None]
            if limits:
                # 延长期限时也先清理旧策略下已过期的记录。
                db.execute("DELETE FROM calls WHERE service=? AND started_at<=?", (service, time.time() - min(limits) * DAY))
            if days is None:
                db.execute("DELETE FROM retention WHERE service=?", (service,))
            else:
                db.execute("INSERT OR REPLACE INTO retention VALUES (?, ?)", (service, days))

    def purge(self):
        now = time.time()
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            policies = db.execute("SELECT service, days FROM retention").fetchall()
            db.executemany("DELETE FROM calls WHERE service=? AND started_at<=?", [(row["service"], now - row["days"] * DAY) for row in policies])

    async def maintain(self):
        while True:
            await asyncio.sleep(3600)
            try:
                await run_in_threadpool(self.purge)
            except sqlite3.Error:
                logger.exception("清理过期推理调用记录失败")

    INSERT = "INSERT INTO calls (id,service,started_at,duration_ms,status,target,request_headers,response_headers,request_body,response_body,request_size,response_size) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)"

    @staticmethod
    def _values(identifier, service, started, duration, status, target, request_headers, response_headers, request_body, response_body, request_size, response_size):
        return (identifier, service, started, duration, status, target, json.dumps(request_headers, ensure_ascii=False), json.dumps(response_headers, ensure_ascii=False), request_body, response_body, request_size, response_size)

    def append(self, *args):
        with self.connection() as db:
            db.execute(self.INSERT, self._values(*args))

    def page(self, service, page, page_size, failed_only, call_id):
        with self.connection() as db:
            db.execute("BEGIN")
            days = self._days(db, service)
            where = "service=?"
            args = [service]
            if days is not None:
                where += " AND started_at>?"
                args.append(time.time() - days * DAY)
            if failed_only:
                where += " AND status>=400"
            if call_id:
                where += " AND id=?"
                args.append(call_id)
            total = db.execute("SELECT COUNT(*) FROM calls WHERE " + where, args).fetchone()[0]
            rows = db.execute("SELECT id, started_at, duration_ms, status FROM calls WHERE " + where + " ORDER BY started_at DESC, id DESC LIMIT ? OFFSET ?", [*args, page_size, (page - 1) * page_size])
            return {"total": total, "items": [dict(r) for r in rows], "retention_days": days}

    def detail(self, service, call_id):
        with self.connection() as db:
            row = db.execute(
                """
                SELECT calls.* FROM calls LEFT JOIN retention USING(service)
                WHERE service=? AND id=? AND (days IS NULL OR started_at>?-days*86400)
            """,
                (service, call_id, time.time()),
            ).fetchone()
        if row is None:
            raise FileNotFoundError("调用记录不存在或已过期")
        return {
            "id": call_id,
            "method": "POST",
            "target": row["target"],
            "started_at": row["started_at"],
            "status": row["status"],
            "duration_ms": row["duration_ms"],
            "request_headers": json.loads(row["request_headers"]),
            "response_headers": json.loads(row["response_headers"]),
            "request_body": _body_view(row["request_body"], row["request_size"]),
            "response_body": _body_view(row["response_body"], row["response_size"]),
        }


class PredictionBodyLimit:
    """在 FastAPI 解析 JSON 前限制请求字节，包括未声明长度的分块请求。"""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        length = Headers(scope=scope).get("content-length", "").lstrip("0")
        if length.isascii() and length.isdecimal() and (len(length) > 18 or int(length) > MAX_PREDICTION_BYTES):
            # 极端长度不转换成 Python 整数或写入 SQLite INTEGER。
            scope.setdefault("state", {})["declared_body_size"] = int(length) if len(length) <= 18 else -1
            response = platform_response(Request(scope), PlatformCode.PAYLOAD_TOO_LARGE)
            return await response(scope, receive, send)
        size = 0

        async def limited_receive():
            nonlocal size
            message = await receive()
            size += len(message.get("body", b""))
            if size > MAX_PREDICTION_BYTES:
                raise HTTPException(status_code=413)
            return message

        await self.app(scope, limited_receive, send)


class _CapturedBody:
    """小报文保留原文，超过日志预算后仅记录大小，避免把片段伪装成完整正文。"""

    def __init__(self, limit):
        self.limit = limit
        self.data = bytearray()
        self.size = 0

    def append(self, data):
        self.size += len(data)
        if self.size <= self.limit:
            self.data.extend(data)
        elif self.data:
            self.data.clear()


class RecordPrediction:
    """记录已发布预测接口的 HTTP 消息，包括参数校验及鉴权失败的响应。"""

    def __init__(self, app, workspace, calls, *, record_bodies=True):
        self.app, self.workspace, self.calls = app, workspace, calls
        self.record_bodies = record_bodies

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        root = scope.get("root_path", "").rstrip("/")
        path = scope["path"].removeprefix(root)
        match = _PREDICTION.fullmatch(path)
        if not match or not (self.workspace.path("services", match[1]) / "metadata.json").is_file():
            return await self.app(scope, receive, send)
        identifier = uuid4().hex
        scope.setdefault("state", {})["prediction_call_id"] = identifier
        started, clock = time.time(), time.perf_counter()
        limit = MAX_LOG_BODY_BYTES if self.record_bodies else 0
        request_body, response_body = _CapturedBody(limit), _CapturedBody(limit)
        status, response_headers = None, []
        target = root + path
        if scope["query_string"]:
            target += "?" + _safe_query(scope["query_string"])

        async def capture_request():
            message = await receive()
            if message["type"] == "http.request":
                request_body.append(message.get("body", b""))
            return message

        async def capture_response(message):
            nonlocal status, response_headers
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["X-Request-ID"] = identifier
                response_headers = _safe_headers(message["headers"])
                status = message["status"]
            elif message["type"] == "http.response.body":
                response_body.append(message.get("body", b""))
                if not message.get("more_body", False):
                    try:
                        request_size = scope["state"].get("declared_body_size", request_body.size)
                        await self.calls.record(identifier, match[1], started, (time.perf_counter() - clock) * 1000, status, target, _safe_headers(scope["headers"]), response_headers, request_body.data, response_body.data, request_size, response_body.size)
                    except sqlite3.Error:
                        logger.exception("保存推理调用 %s 失败", identifier)
            await send(message)

        await self.app(scope, capture_request, capture_response)
