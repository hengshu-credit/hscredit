"""开发时由 Vite 提供页面，常规 Python 启动仍可独立访问工作台。"""

from fastapi.testclient import TestClient

from hscredit.web import create_app
from hscredit.web.dev import create_dev_app


def test_dev_api_does_not_serve_platform(tmp_path, monkeypatch):
    monkeypatch.setenv("HSCREDIT_PLATFORM_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("HSCREDIT_PLATFORM_TOKEN", raising=False)
    with TestClient(create_dev_app()) as client:
        health = client.get("/api/health").json()
        assert health["status"] == "正常" and health["instance"]
        assert client.get("/api/datasets").json() == []
        for path in ("/", "/index.html", "/fonts/font.woff2"):
            assert client.get(path).status_code == 404


def test_standalone_app_still_serves_platform(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/api/health").json() == {"status": "正常"}
        for path in ("/", "/index.html"):
            response = client.get(path)
            assert response.status_code == 200
            assert '<div id="app">' in response.text
