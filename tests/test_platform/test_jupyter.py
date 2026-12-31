"""嵌入式 JupyterLab 的启动、鉴权、同源隔离和文件持久化。"""

from importlib.metadata import version

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from hscredit.web import create_app
from hscredit.web import jupyter

ORIGIN = "http://127.0.0.1:8765"
AUTH = {"Authorization": "Bearer " + "a" * 24}
LOCAL = {"base_url": ORIGIN, "client": ("127.0.0.1", 1234)}


def test_platform_starts_lab_before_menu_and_guards_http_and_websocket(tmp_path):
    app = create_app(tmp_path, token="a" * 24, local_only=True)
    lab = app.state.jupyter
    with TestClient(app, **LOCAL) as client:
        assert client.get("/api/health", headers=AUTH).status_code == 200
        assert lab.alive
        process = lab.process
        assert client.post("/api/jupyter/session").status_code == 401
        assert client.get("/jupyter/lab", headers=AUTH).status_code == 403
        assert client.post("/api/jupyter/session", headers={**AUTH, "Origin": "http://localhost:8765"}).status_code == 403
        remote = TestClient(app, base_url=ORIGIN, client=("192.0.2.2", 1000), headers=AUTH)
        assert remote.post("/api/jupyter/session").status_code == 403
        remote.close()
        session = client.post("/api/jupyter/session", headers=AUTH)
        assert session.status_code == 200, session.text
        assert "Path=/jupyter/" in session.headers["set-cookie"]
        assert "samesite=strict" in session.headers["set-cookie"].lower()
        assert lab.process is process
        page = client.get(session.json()["url"], headers={"Origin": ORIGIN})
        assert page.status_code == 200
        assert "jupyter-config-data" in page.text and lab.token not in page.text
        for extension, resources in {
            "hscredit-theme": ("remoteEntry.js", "theme.css", "completion.js", "tables.js", "drag.js", "MapleMono-VF.woff2", "MapleMono-OFL.txt", "hscredit-logo.svg", "standalone.js", "standalone.css", "HSCredit-FangYuan.woff2"),
            "hscredit-snippets": ("remoteEntry.js", "panel.css", "panel.js", "dataset-tree.js", "notebook.js", "assistant-notebook.js", "code.js", "editor.js", "resize.js", "hscredit-logo.svg"),
        }.items():
            assert extension in page.text
            for resource in resources:
                asset = client.get(f"/jupyter/lab/extensions/{extension}/static/{resource}")
                assert asset.status_code == 200 and asset.content
                assert lab.token.encode() not in asset.content
                if resource.endswith(".woff2"):
                    assert asset.content.startswith(b"wOF2")
                if resource.endswith("OFL.txt"):
                    assert b"The Maple Mono Project Authors" in asset.content
        assert "set-cookie" not in page.headers
        assert "frame-ancestors 'self'" in page.headers["content-security-policy"]

        # 从 Lab 实际加载的 schema 核对默认值，确保用户设置仍可独立覆盖。
        def defaults(plugin):
            settings = client.get("/jupyter/lab/api/settings/@jupyterlab/" + plugin)
            assert settings.status_code == 200, settings.text
            return {key: field.get("default") for key, field in settings.json()["schema"]["properties"].items()}

        manager = defaults("extensionmanager-extension:plugin")
        assert manager["enabled"] is True
        # 只有 enabled 时只显示侧栏图标，目录仍然需要先点击「启用」。
        assert manager["disclaimed"] is True
        for plugin, option in [
            ("notebook-extension:tracker", "codeCellConfig"),
            ("console-extension:tracker", "promptCellConfig"),
            ("fileeditor-extension:plugin", "editorConfig"),
        ]:
            default = defaults(plugin)[option]
            assert default["autoClosingBrackets"] is True and default["matchBrackets"] is True
        if int(version("jupyterlab").split(".")[0]) >= 4:
            completion = defaults("completer-extension:manager")
            assert completion["autoCompletion"] is True and completion["showDocumentationPanel"] is True
        for headers in ({"Origin": "http://127.0.0.1:9999"}, {"Sec-Fetch-Site": "same-site"}, {"Sec-Fetch-Site": "cross-site"}):
            assert client.get("/jupyter/api/contents", headers=headers).status_code == 403
        for origin in ("http://127.0.0.1:9999", "null", "https://example.org"):
            with pytest.raises(WebSocketDisconnect), client.websocket_connect("ws://127.0.0.1:8765/jupyter/api/events/subscribe", headers={"Origin": origin}):
                pytest.fail("跨站 WebSocket 不应连接成功")
        saved = client.put("/jupyter/api/contents/分析.txt", json={"type": "file", "format": "text", "content": "样本分析"})
        assert saved.status_code == 201, saved.text
        assert client.get("/jupyter/api/contents/分析.txt").json()["content"] == "样本分析"
    assert process.poll() is not None
    assert (tmp_path / "notebooks" / "分析.txt").read_text(encoding="utf-8") == "样本分析"


def test_shared_platform_does_not_spawn_lab(tmp_path):
    app = create_app(tmp_path, token="a" * 24, local_only=False)
    with TestClient(app, headers=AUTH, **LOCAL) as client:
        assert not app.state.jupyter.alive
        assert client.post("/api/jupyter/session").status_code == 403
        assert client.get("/jupyter/api/contents").status_code == 403
        assert client.get("/api/datasets").status_code == 200
        assert not (tmp_path / "jupyter").exists()


def test_editor_defaults_preserve_existing_user_choices(tmp_path, monkeypatch):
    path = tmp_path / "jupyter/settings/@jupyterlab/notebook-extension/tracker.jupyterlab-settings"
    path.parent.mkdir(parents=True)
    saved = '{\n// 个人设置\n"codeCellConfig": {"autoClosingBrackets": false, "lineNumbers": true}\n}'
    path.write_text(saved, encoding="utf-8")
    monkeypatch.setenv("JUPYTER_CONFIG_PATH", str(tmp_path / "其他配置"))
    env = jupyter._environment(tmp_path, "test")
    assert env["JUPYTER_CONFIG_PATH"].split(jupyter.os.pathsep)[0] == str(tmp_path / "其他配置")
    assert path.read_text(encoding="utf-8") == saved


def test_missing_lab_preserves_platform_and_reports_install_command(tmp_path, monkeypatch):
    monkeypatch.setattr(jupyter, "find_spec", lambda name: None)
    app = create_app(tmp_path)
    with TestClient(app, **LOCAL) as client:
        assert client.get("/api/health").json() == {"status": "正常"}
        assert client.get("/api/datasets").json() == []
        response = client.post("/api/jupyter/session")
        assert response.status_code == 503
        assert "hscredit[web]" in response.json()["detail"]
        assert not app.state.jupyter.alive


def test_conda_discovery_from_unactivated_named_environment(tmp_path, monkeypatch):
    prefix = tmp_path / "envs" / "模型验证"
    (prefix / "conda-meta").mkdir(parents=True)
    executable = tmp_path / ("Scripts/conda.exe" if jupyter.os.name == "nt" else "bin/conda")
    executable.parent.mkdir()
    executable.touch()
    monkeypatch.delenv("CONDA_EXE", raising=False)
    monkeypatch.setattr(jupyter.sys, "prefix", str(prefix))
    monkeypatch.setattr(jupyter.shutil, "which", lambda name: None)
    assert jupyter._conda_executable() == str(executable)


def test_conda_plugins_are_private_and_optional(tmp_path, monkeypatch):
    import os
    from zipfile import ZipFile

    monkeypatch.setenv("CONDA_EXE", "不存在的程序")
    monkeypatch.setattr(jupyter, "_conda_executable", lambda: None)
    env = jupyter._environment(tmp_path, "test-token")
    assert "CONDA_EXE" not in env
    assert os.environ["CONDA_EXE"] == "不存在的程序"
    with ZipFile(env["PYTHONPATH"].split(os.pathsep)[0]) as plugins:
        assert plugins.testzip() is None
        assert {"nb_conda/__init__.py", "nb_conda_kernels/manager.py", "nb_conda_kernels/runner.py"} <= set(plugins.namelist())
    with TestClient(create_app(tmp_path), **LOCAL) as client:
        assert client.post("/api/jupyter/session").status_code == 200
        specs = client.get("/jupyter/api/kernelspecs").json()["kernelspecs"]
        assert specs["python3"]["spec"]["display_name"] == "Python 3 (HSCredit)"
