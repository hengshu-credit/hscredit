"""验证会话分享在平台内的匿名阅读、管理隔离、并发和生效边界。"""

import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from hscredit.web import assistant_shares, create_app

_API = "/api/assistant/shares"
_LOCAL = "http://127.0.0.1:5173"
_TOKEN = "only-for-platform-management"
_AUTH = {"Authorization": "Bearer " + _TOKEN}
_START = datetime(2030, 1, 1, 12, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def clock(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(assistant_shares, "_now", lambda: _START)

    def advance(seconds):
        monkeypatch.setattr(assistant_shares, "_now", lambda: _START + timedelta(seconds=seconds))

    return advance


def _owner(root):
    return TestClient(create_app(root, token=_TOKEN), base_url=_LOCAL, client=("127.0.0.1", 9000), headers=_AUTH)


def _publish(owner, session_id, text="提问\n测试", validity="7d"):
    result = owner.post(f"{_API}/{session_id}", json={"text": text, "validity": validity})
    assert result.status_code == 200, result.text
    data = result.json()
    assert data["session_id"] == session_id and data["text"] == text
    assert isinstance(data["id"], int)
    return data


def test_anonymous_timeline_has_only_the_selected_snapshot(tmp_path):
    session = "session-" + str(uuid4())
    path = f"{_API}/{session}"
    html = '<img src="https://example.org/private" onerror="alert(1)">'
    events = [
        {"kind": "question", "title": "提问", "text": "核对指标", "time": 1234},
        {"kind": "step", "title": "第 1 步开始", "text": ""},
        {"kind": "tool", "title": "调用工具", "text": '{"目标":"FPD"}'},
        {"kind": "result", "title": "工具返回", "text": '{"样本数":970}'},
        {"kind": "answer", "title": "回答", "text": html},
    ]
    with _owner(tmp_path) as owner:
        guest = TestClient(owner.app, base_url="https://share.example.org", client=("192.0.2.3", 1234))
        snapshot = {"events": events}
        assert owner.post(_API + "/preview/html", json=snapshot).status_code in (404, 405)
        assert owner.get(_API).json() == [] and owner.get(path).json()["share"] is None
        published = owner.post(path, headers={"X-Forwarded-Host": "other.example.org"}, json=snapshot)
        assert published.status_code == 200
        share = published.json()
        url = share["url"]
        assert re.fullmatch(r"/share/[A-Za-z0-9_-]{43}", url)
        assert share["events"] == events
        assert owner.get(path).json()["share"] == share
        rows = owner.get(_API).json()
        assert len(rows) == 1 and rows[0]["excerpt"] == "核对指标"
        assert "events" not in rows[0] and "text" not in rows[0]
        page = guest.get(url, headers={"Accept": "application/json"})
        assert page.status_code == 200 and page.headers["content-type"].startswith("application/json")
        assert "no-store" in page.headers["cache-control"]
        assert "default-src 'none'" in page.headers["content-security-policy"]
        assert page.headers["referrer-policy"] == "no-referrer"
        assert page.headers["x-content-type-options"] == "nosniff"
        assert page.json() == {"events": events, "expires_at": share["expires_at"]}
        for private in (_TOKEN, session, "other.example.org", url):
            assert private not in page.text
        navigation = guest.get(url + "?from=private", headers={"Accept": "text/html,application/xhtml+xml", "X-Forwarded-Host": "other.example.org"}, follow_redirects=False)
        assert navigation.status_code == 307 and navigation.headers["location"] == "/#" + url[1:]
        assert "no-store" in navigation.headers["cache-control"] and not navigation.content
        for invalid in (session, str(share["id"]), ("A" if url[7] != "A" else "B") + url[8:]):
            missing = guest.get("/share/" + invalid, headers={"Accept": "text/html"}, follow_redirects=False)
            assert missing.status_code == 404 and missing.json() == {"detail": "此分享不可用"}
            assert "no-store" in missing.headers["cache-control"]
        assert guest.post(url, json={"text": "修改"}).status_code == 405
        assert guest.delete(url).status_code == 405
        assert guest.get(url).text == page.text


def test_management_requires_local_owner_and_platform_auth(tmp_path):
    session = "session-" + str(uuid4())
    path = f"{_API}/{session}"
    with _owner(tmp_path) as owner:
        share = _publish(owner, session)
        anonymous = TestClient(owner.app, base_url=_LOCAL, client=("127.0.0.1", 9001))
        remote = TestClient(owner.app, base_url=_LOCAL, client=("192.0.2.80", 9002), headers=_AUTH)
        for client, status in [(anonymous, 401), (remote, 403)]:
            assert client.get(share["url"]).status_code == 200
            assert client.get(_API).status_code == status
            assert client.get(path).status_code == status
            assert client.post(path, json={"text": "正文"}).status_code == status
            assert client.patch(path, json={"id": share["id"], "validity": "never"}).status_code == status
            assert client.delete(path, params={"id": share["id"]}).status_code == status
        assert owner.delete(path, params={"id": share["id"]}, headers={"Origin": "https://other.example.org"}).status_code == 403
        assert owner.get(share["url"]).status_code == 200


def test_expiry_and_revoke_across_restarts(tmp_path, clock):
    session = "session-" + str(uuid4())
    path = f"{_API}/{session}"
    with _owner(tmp_path) as owner:
        original = _publish(owner, session, "原副本", "1h")
        assert original["expires_at"] == (_START + timedelta(hours=1)).isoformat()
        for validity, days in (("24h", 1), ("7d", 7), ("30d", 30)):
            result = owner.patch(path, json={"id": original["id"], "validity": validity})
            assert result.status_code == 200 and result.json()["url"] == original["url"]
            assert result.json()["expires_at"] == (_START + timedelta(days=days)).isoformat()
        deadline = (_START + timedelta(minutes=3)).astimezone(timezone(timedelta(hours=8)))
        result = owner.patch(path, json={"id": original["id"], "validity": "custom", "expires_at": deadline.isoformat()})
        assert result.status_code == 200 and datetime.fromisoformat(result.json()["expires_at"]) == deadline
    with _owner(tmp_path) as owner:
        url = original["url"]
        clock(179)
        assert owner.get(url).json() == {"events": [{"kind": "message", "title": "会话内容", "text": "原副本"}], "expires_at": result.json()["expires_at"]}
        clock(180)
        expired = owner.get(url)
        assert expired.status_code == 404 and "原副本" not in expired.text
        assert expired.json() == {"detail": "此分享不可用"}
        assert owner.get(url, headers={"Accept": "text/html"}, follow_redirects=False).status_code == 404
        assert owner.get(path).json()["share"] is None
        fresh = _publish(owner, session, "新副本", "never")
        assert fresh["id"] != original["id"] and fresh["url"] != url and fresh["expires_at"] is None
        assert owner.delete(path, params={"id": original["id"]}).status_code == 404
        assert owner.patch(path, json={"id": original["id"], "validity": "1h"}).status_code == 404
        clock(400 * 86400)
        assert "新副本" in owner.get(fresh["url"]).text and owner.get(url).status_code == 404
        assert owner.delete(path, params={"id": fresh["id"]}).status_code == 200
        revoked = owner.get(fresh["url"])
        assert revoked.status_code == 404 and revoked.text == expired.text
        assert "no-store" in revoked.headers["cache-control"]
        assert owner.get(_API).json() == []
        db = sqlite3.connect(tmp_path / "assistant/shares.sqlite3")
        try:
            assert db.execute("SELECT COUNT(*) FROM shares").fetchone()[0] == 0
        finally:
            db.close()


def test_parallel_links_are_independent_even_for_one_session(tmp_path):
    session = "session-" + str(uuid4())
    path = _API + "/" + session
    with _owner(tmp_path) as owner, ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(lambda text: _publish(owner, session, text), ("甲窗口", "乙窗口"))
        assert first["url"] != second["url"] and first["id"] != second["id"]
        newest, oldest = sorted((first, second), key=lambda row: -row["id"])
        assert owner.get(path).json()["share"] == newest
        assert owner.get(path, params={"id": oldest["id"]}).json()["share"] == oldest
        assert [row["id"] for row in owner.get(_API).json()] == [newest["id"], oldest["id"]]
        assert owner.patch(path, json={"id": oldest["id"], "validity": "never"}).json()["expires_at"] is None
        assert owner.get(path).json()["share"] == newest
        assert owner.delete(path, params={"id": newest["id"]}).status_code == 200
        assert owner.get(newest["url"]).status_code == 404
        page = owner.get(oldest["url"])
        assert page.status_code == 200 and oldest["text"] in page.text and newest["text"] not in page.text
        assert page.json()["expires_at"] is None
        assert owner.get(path).json()["share"]["id"] == oldest["id"]


def test_validation_and_session_isolation(tmp_path):
    first, second = ("session-" + str(uuid4()) for _ in range(2))
    path = f"{_API}/{first}"
    with _owner(tmp_path) as owner:
        for body in (
            {"text": "测试", "validity": "custom"},
            {"text": "   \n "},
            {"text": "测试", "validity": "unknown"},
            {"text": "测试", "validity": "custom", "expires_at": "9999-12-31T23:59:59Z"},
            {"text": "测试", "validity": "custom", "expires_at": "2031-01-01T12:00:00"},
            {"text": "测试", "validity": "never", "expires_at": "2031-01-01T12:00:00+00:00"},
            {"text": "测试", "validity": "custom", "expires_at": _START.isoformat()},
            {"text": "测试", "validity": "custom", "expires_at": "2020-01-01T00:00:00+00:00"},
            {"events": []},
            {"text": "多余正文", "events": [{"kind": "step", "title": "开始", "text": ""}]},
            {"events": [{"kind": "step", "title": "开始", "text": "", "headers": {"secret": "不应保存"}}]},
            {"events": [{"kind": "unknown", "title": "开始", "text": ""}]},
        ):
            assert owner.post(path, json=body).status_code in {400, 422}
            assert owner.get("/share/" + "A" * 43).status_code == 404
        assert owner.get(_API).json() == []
        a, b = _publish(owner, first, "第一段"), _publish(owner, second, "第二段")
        assert owner.get(path, params={"id": b["id"]}).json()["share"] is None
        assert owner.delete(path, params={"id": b["id"]}).status_code == 404
        assert owner.patch(path, json={"id": b["id"], "validity": "never"}).status_code == 404
        assert "第一段" in owner.get(a["url"]).text and "第二段" in owner.get(b["url"]).text
