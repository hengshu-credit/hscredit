"""匿名 DSH 窗口只开放固定的浏览器资源，与会话和管理权限隔离。"""

import json

import pytest
from fastapi.testclient import TestClient

from hscredit.web import assistant_share_viewer as viewer
from hscredit.web import create_app


@pytest.fixture
def guest(tmp_path):
    viewer._viewer_assets.cache_clear()
    app = create_app(tmp_path, token="private-management-only")
    with TestClient(app, base_url="https://share.example.org", headers={"Origin": "null"}) as client:
        yield client
    viewer._viewer_assets.cache_clear()


def test_missing_viewer_does_not_disclose_host_configuration(guest, monkeypatch, tmp_path):
    monkeypatch.setattr(viewer, "_runtime", lambda: tmp_path / "empty")
    result = guest.get("/share/viewer/index.html")
    assert result.status_code == 503
    assert result.json() == {"detail": "服务端尚未安装 DSH Web"}
    assert guest.get("/api/assistant/shares").status_code == 401


def test_anonymous_viewer_only_serves_browser_assets(guest, monkeypatch, tmp_path):
    dist = tmp_path / "node_modules/@deepseek-ai/dsh-web-frontend/dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text('<head><script type="module" src="./assets/index-test.js"></script></head>')
    entry = dist / "assets/index-test.js"
    entry.write_text("console.log('DSH Web')")
    (dist / "assets/index-test.js.map").write_text("private")
    monkeypatch.setattr(viewer, "_runtime", lambda: tmp_path)
    monkeypatch.setenv("HSCREDIT_AI_API_KEY", "private-test-key")
    monkeypatch.setattr(viewer.shutil, "which", lambda key: "node")
    calls = []

    def manifest(args, *, env, cwd, **kwargs):
        calls.append(args)
        assert args == ["node", str(viewer._ASSETS / "viewer-assets.mjs")]
        assert cwd == tmp_path
        assert "HSCREDIT_AI_API_KEY" not in env
        return json.dumps({"boot": "boot()", "bootstrap": str(entry), "modules": [str(entry)], "chunks": {}})

    monkeypatch.setattr(viewer.subprocess, "check_output", manifest)
    page = guest.get("/share/viewer/index.html?token=forged")
    assert page.status_code == 200
    assert "forged" not in page.text
    assert page.text.index("boot.js") < page.text.index("client-modules.js") < page.text.index("viewer.js")
    csp = page.headers["content-security-policy"]
    assert "sandbox allow-scripts" in csp and "allow-same-origin" not in csp
    assert "connect-src 'none'" in csp and "frame-ancestors 'self'" in csp
    assert "access-control-allow-origin" not in page.headers
    for path in ("assets/index-test.js", "boot.js", "viewer.js", "reader.js", "modules.js", "theme.css"):
        response = guest.get("/share/viewer/" + path)
        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == "*"
        assert response.headers["content-type"].startswith("text/css" if path.endswith(".css") else "text/javascript")
        assert "private-test-key" not in response.text
    for name in ("assets/index-test.js.map", "worker.mjs", "package.json", "client.node.js", "%2e%2e/assistant"):
        assert guest.get("/share/viewer/" + name).status_code == 404
    assert guest.post("/share/viewer/modules.js").status_code == 405
    assert guest.get("/api/assistant/shares").status_code == 401
    assert len(calls) == 1
