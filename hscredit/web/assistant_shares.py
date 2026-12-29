"""在本机工作台管理会话快照，凭随机链接匿名读取分享者确认的内容。"""

import json
import re
import secrets
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from typing import List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, Field, StrictStr, conint

from .assistant_share_viewer import install_viewer

_HOURS = {"1h": 1, "24h": 24, "7d": 168, "30d": 720}
_HEADERS = {
    "Cache-Control": "private, no-store",
    "Vary": "Accept",
    "Referrer-Policy": "no-referrer",
    "X-Robots-Tag": "noindex, nofollow, noarchive",
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
}


def _now():
    return datetime.now(timezone.utc)


class _Validity(BaseModel, extra="forbid"):
    validity: Literal["1h", "24h", "7d", "30d", "never", "custom"] = "7d"
    expires_at: Optional[datetime] = None

    def deadline(self, now):
        if self.validity == "custom":
            if not self.expires_at or self.expires_at.tzinfo is None or self.expires_at <= now:
                raise HTTPException(422, "请选择将来的到期时间并指定时区")
            try:
                utc = self.expires_at.astimezone(timezone.utc)
                utc.astimezone(timezone(timedelta(hours=8)))
            except OverflowError:
                raise HTTPException(422, "到期时间超出有效日期范围") from None
            return utc.isoformat()
        if self.expires_at is not None:
            raise HTTPException(422, "仅自定义有效期可指定到期时间")
        if self.validity == "never":
            return None
        return (now + timedelta(hours=_HOURS[self.validity])).isoformat()


class _Event(BaseModel, extra="forbid"):
    """只接受展示字段，不接收 DSH 原始消息、请求头或附件。"""

    kind: Literal["question", "answer", "message", "tool", "result", "retry", "error", "step", "finish", "event"]
    title: StrictStr = Field(min_length=1, max_length=160)
    text: StrictStr
    time: Optional[conint(strict=True, ge=0, le=253402214399999)] = None
    pair: Optional[conint(strict=True, ge=1, le=2**31 - 1)] = None


class _Create(_Validity):
    text: Optional[StrictStr] = None
    events: Optional[List[_Event]] = None

    def content(self):
        if self.events and self.text is None:
            if any(not e.title.strip() or "\x00" in e.title or "\x00" in e.text for e in self.events):
                raise HTTPException(422, "请检查过程标题和内容")
            # 只从勾选的记录生成列表摘要，避免通过原会话标题泄露未分享的提问。
            excerpt = next((e.text for e in self.events if e.kind == "question" and e.text.strip()), self.events[0].title)
            return excerpt[:90], [{key: value for key, value in event if value is not None} for event in self.events]
        if self.events is None and self.text and self.text.strip() and "\x00" not in self.text:
            return self.text, None
        raise HTTPException(422, "请选择要分享的会话内容")


class _Change(_Validity):
    id: conint(strict=True, gt=0, le=2**63 - 1)


def _owner(request: Request):
    # /api 先经平台令牌和 Origin 检查。本机 AI 工作台以外的请求不能列举或管理链接。
    if not request.client or request.client.host not in {"127.0.0.1", "::1"} or request.url.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise HTTPException(403, "只能从本机工作台管理分享")


@contextmanager
def _manage(path):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not path.exists():
        path.touch(mode=0o600)
    with closing(sqlite3.connect(path)) as db, db:
        db.row_factory = sqlite3.Row
        # 初始化独立提交，首个管理请求失败时，访客仍能正常得到统一的失效提示。
        db.execute("""CREATE TABLE IF NOT EXISTS shares (
            id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, token TEXT UNIQUE NOT NULL,
            text TEXT NOT NULL, events TEXT, created_at TEXT NOT NULL, expires_at TEXT
        )""")
        db.execute("CREATE INDEX IF NOT EXISTS shares_session ON shares(session_id, id)")
        db.execute("BEGIN IMMEDIATE")
        now = _now()
        db.execute("DELETE FROM shares WHERE expires_at <= ?", (now.isoformat(),))
        yield db, now


def _describe(row):
    if row is None:
        return None
    info = dict(row)
    # 宿主浏览器按当前 origin 拼接，避免带入平台凭据、代理主机或临时 Harness 端口。
    info["url"] = "/share/" + info.pop("token")
    if info.get("events"):
        info["events"] = json.loads(info["events"])
    return info


def install_shares(app, workspace):
    """管理接口只由本机调用。公开路由仅凭完整链接读取一份不可变快照。"""
    install_viewer(app)
    path = workspace.root / "assistant" / "shares.sqlite3"
    manager = APIRouter(prefix="/api/assistant/shares", dependencies=[Depends(_owner)])

    @app.get("/share/{token}")
    def read_share(token: str, request: Request):
        if re.fullmatch(r"[A-Za-z0-9_-]{43}", token) and path.is_file() and path.stat().st_size:
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
                row = db.execute("SELECT text, events, expires_at FROM shares WHERE token = ?", (token,)).fetchone()
            if row:
                text, events, expiry = row
                deadline = datetime.fromisoformat(expiry) if expiry else None
                if deadline is None or deadline > _now():
                    # 普通浏览器导航回到平台页面，不透传原始查询参数和代理地址。
                    if "text/html" in request.headers.get("accept", "").lower():
                        return RedirectResponse("/#share/" + token, headers=_HEADERS)
                    timeline = json.loads(events) if events else [{"kind": "message", "title": "会话内容", "text": text}]
                    return JSONResponse({"events": timeline, "expires_at": expiry}, headers=_HEADERS)
        return JSONResponse({"detail": "此分享不可用"}, status_code=404, headers=_HEADERS)

    @manager.get("")
    def list_links():
        with _manage(path) as (db, _):
            rows = db.execute("SELECT id, session_id, token, substr(text,1,90) AS excerpt, created_at, expires_at FROM shares ORDER BY id DESC")
            return [_describe(row) for row in rows]

    @manager.get("/{session_id}")
    def current(session_id: str, id: Optional[int] = Query(None, gt=0, le=2**63 - 1)):
        with _manage(path) as (db, _):
            row = db.execute("SELECT * FROM shares WHERE session_id = ? AND (? IS NULL OR id = ?) ORDER BY id DESC LIMIT 1", (session_id, id, id)).fetchone()
            return {"share": _describe(row)}

    @manager.post("/{session_id}")
    def create(session_id: str, payload: _Create):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,160}", session_id):
            raise HTTPException(422, "请检查会话标识")
        text, events = payload.content()
        timeline = json.dumps(events, ensure_ascii=False, separators=(",", ":")) if events else None
        with _manage(path) as (db, now):
            cursor = db.execute(
                "INSERT INTO shares(session_id, token, text, created_at, expires_at, events) VALUES(?,?,?,?,?,?)",
                (session_id, secrets.token_urlsafe(32), text, now.isoformat(), payload.deadline(now), timeline),
            )
            return _describe(db.execute("SELECT * FROM shares WHERE id = ?", (cursor.lastrowid,)).fetchone())

    @manager.patch("/{session_id}")
    def change_expiry(session_id: str, payload: _Change):
        with _manage(path) as (db, now):
            cursor = db.execute("UPDATE shares SET expires_at = ? WHERE session_id = ? AND id = ?", (payload.deadline(now), session_id, payload.id))
            if not cursor.rowcount:
                raise HTTPException(404, "分享已失效，请刷新列表")
            return _describe(db.execute("SELECT * FROM shares WHERE id = ?", (payload.id,)).fetchone())

    @manager.delete("/{session_id}")
    def revoke(session_id: str, id: int = Query(gt=0, le=2**63 - 1)):
        with _manage(path) as (db, _):
            if not db.execute("DELETE FROM shares WHERE session_id = ? AND id = ?", (session_id, id)).rowcount:
                raise HTTPException(404, "分享已失效，请刷新列表")
        return {"revoked": True}

    app.include_router(manager)
