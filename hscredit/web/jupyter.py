"""本机工作区的 JupyterLab 进程，以及只向同源页面开放的 HTTP 和内核通道。"""

import asyncio
import atexit
import hmac
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
from contextlib import asynccontextmanager, suppress
from importlib.util import find_spec
from pathlib import Path, PureWindowsPath
from urllib.parse import quote

import httpx
from fastapi import HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask

from .assistant_jupyter import NotebookBridge, _CHANNEL
from .jobs import terminate_process_tree
from .python_processing import python_available
from .storage import write_json

_PREFIX = "/jupyter/"
_INSTALL = '请在启动平台的 Python 环境运行 pip install "hscredit[web]"，然后重启平台'
_UNAVAILABLE = "JupyterLab 服务未就绪，请重试"
_LOCAL = "JupyterLab 仅支持通过本机回环地址访问本机模式的平台"


def _terminal_options(documents):
    """仅允许启动工作区解释器。缺少运行环境时关闭终端，避免使用系统默认 Shell。"""
    node = shutil.which(os.getenv("HSCREDIT_AI_NODE") or "node")
    assistant = Path(__file__).resolve().parents[1] / "resources" / "assistant"
    console, paths = assistant / "workspace-console.mjs", assistant / "workspace-path.mjs"
    if not node or not console.is_file() or not paths.is_file() or documents.resolve() != documents.absolute():
        return "--ServerApp.terminals_enabled=False"
    root = str(documents.resolve())
    argv = [
        str(Path(node).resolve()),
        "--permission",
        f"--allow-fs-read={console}",
        f"--allow-fs-read={paths}",
        f"--allow-fs-read={root}",
        f"--allow-fs-write={root}",
        str(console),
        root,
        ".",
        "notebooks",
    ]
    return "--ServerApp.terminado_settings=" + json.dumps({"shell_command": argv}, ensure_ascii=False)


def _terminal_request(documents, body):
    """终端 API 会把请求参数透传给 PTY。只允许指定笔记本目录下的起始位置。"""
    try:
        data = json.loads(body or b"{}")
        if not isinstance(data, dict) or data.keys() - {"cwd"}:
            raise ValueError
        cwd = data.get("cwd", "")
        if not isinstance(cwd, str) or PureWindowsPath(cwd).anchor or ".." in PureWindowsPath(cwd).parts:
            raise ValueError
        directory = documents.absolute() / cwd
        if not directory.is_dir() or directory.resolve(strict=True) != directory:
            raise ValueError
        return json.dumps({"cwd": str(directory)}).encode()
    except (OSError, RuntimeError, ValueError):
        raise HTTPException(400, "终端仅可在笔记本工作区内打开，不能指定其他启动参数。") from None


def _conda_executable():
    """兼容从未激活 Conda 的桌面启动器或虚拟环境启动平台。"""
    configured = os.environ.get("CONDA_EXE")
    if configured and Path(configured).is_file():
        return configured
    executable = "Scripts/conda.exe" if os.name == "nt" else "bin/conda"
    for prefix in (Path(sys.prefix), Path(sys.base_prefix)):
        path = prefix / executable
        if path.is_file():
            return str(path)
        # 从 IDE 直接运行 <base>/envs/<name>/python 时，PATH 未必包含 base。
        if prefix.parent.name == "envs" and (prefix / "conda-meta").is_dir():
            path = prefix.parent.parent / executable
            if path.is_file():
                return str(path)
    return shutil.which("conda.exe" if os.name == "nt" else "conda")


def _environment(root, token):
    # 单独维护文档、设置及内核定义，不改动用户独立启动的 JupyterLab。
    home = root / "jupyter"
    kernel = home / "data" / "kernels" / "python3"
    kernel.mkdir(mode=0o700, parents=True, exist_ok=True)
    spec = {
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "Python 3 (HSCredit)",
        "language": "python",
        "metadata": {"debugger": True},
    }
    write_json(kernel / "kernel.json", spec)
    for logo in Path(find_spec("ipykernel").origin).with_name("resources").glob("logo-*"):
        if not (kernel / logo.name).exists():
            shutil.copyfile(logo, kernel / logo.name)
    defaults = {"apputils-extension/notification": {"fetchNews": "false", "checkForUpdates": False}}
    if find_spec("jupyterlab_language_pack_zh_CN"):
        defaults["translation-extension/plugin"] = {"locale": "zh_CN"}
    for plugin, options in defaults.items():
        path = home / "settings" / "@jupyterlab" / (plugin + ".jupyterlab-settings")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, options)
    env = os.environ.copy()
    env.pop("HSCREDIT_PLATFORM_TOKEN", None)
    # 仅向平台的子进程注册预构建扩展，独立运行的 JupyterLab 不加载平台主题。
    extensions = Path(__file__).resolve().parents[1] / "resources" / "jupyter"
    paths = [str(extensions), str(home / "data"), env.get("JUPYTER_PATH")]
    # --system-site-packages 可继承模块，但 Jupyter 默认只在 sys.prefix 查找静态资源和导出模板。
    if sys.prefix != sys.base_prefix:
        shared = Path(sys.base_prefix) / "share" / "jupyter"
        local = Path(sys.prefix) / "share" / "jupyter"
        if not (local / "lab" / "static" / "index.html").is_file() and (shared / "lab" / "static" / "index.html").is_file():
            env.setdefault("JUPYTERLAB_DIR", str(shared / "lab"))
        if not (local / "nbconvert").exists() and (shared / "nbconvert").is_dir():
            paths.append(str(shared))
    # 插件随 Web 包离线分发，仅在平台进程树中可见。切换内核时不能把宿主的全部
    # site-packages 放到另一个 Python 的搜索路径前面，否则可能混用二进制依赖。
    python_paths = [str(extensions / "conda-plugins.zip")]
    source = Path(__file__).resolve().parents[2]
    if (source / "pyproject.toml").is_file():
        python_paths.append(str(source))
    python_paths.append(env.get("PYTHONPATH"))
    conda = _conda_executable()
    if conda:
        env["CONDA_EXE"] = conda
    else:
        env.pop("CONDA_EXE", None)
    env.update(
        HSCREDIT_PLATFORM_DIR=str(root),
        PYTHONPATH=os.pathsep.join(filter(None, python_paths)),
        JUPYTER_TOKEN=token,
        JUPYTER_CONFIG_DIR=str(home / "config"),
        # 通过 Lab 的默认值层加载编辑器和扩展选项，保留用户已保存的设置以及 JSONC 注释。
        JUPYTER_CONFIG_PATH=os.pathsep.join(filter(None, (env.get("JUPYTER_CONFIG_PATH"), str(extensions)))),
        JUPYTER_RUNTIME_DIR=str(home / "runtime"),
        JUPYTER_PATH=os.pathsep.join(filter(None, paths)),
        JUPYTERLAB_SETTINGS_DIR=str(home / "settings"),
        JUPYTERLAB_WORKSPACES_DIR=str(home / "workspaces"),
    )
    return env


class JupyterLab:
    """每个本机平台预启动一个独立服务。启动检查与平台其他功能并行。"""

    def __init__(self, root, local_only):
        self.root = root
        self.local_only = local_only
        self.process = self.client = self.startup = None
        self.cookie = None

    @asynccontextmanager
    async def running(self):
        if not self.local_only:
            yield
            return
        async with httpx.AsyncClient(trust_env=False, timeout=120) as self.client:
            self.cookie = secrets.token_urlsafe(32)
            # launch(background=True) 的调用者也可能在未调用 stop() 时退出解释器。
            atexit.register(self._terminate)
            self.startup = asyncio.create_task(self._start())
            try:
                yield
            finally:
                if not self.startup.done():
                    self.startup.cancel()
                with suppress(asyncio.CancelledError):
                    await self.startup
                await self._stop(graceful=not self.startup.cancelled())
                atexit.unregister(self._terminate)
                self.client = self.startup = self.cookie = None

    @property
    def alive(self):
        return self.process is not None and self.process.poll() is None

    async def _start(self):
        if any(find_spec(package) is None for package in ("jupyterlab", "ipykernel", "websockets")):
            return _INSTALL
        try:
            documents = self.root / "notebooks"
            documents.mkdir(mode=0o700, exist_ok=True)
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
            self.origin = f"http://127.0.0.1:{port}"
            self.token = secrets.token_hex(32)
            self.auth = {"Authorization": "token " + self.token}
            command = [
                sys.executable,
                "-X",
                "utf8",
                "-m",
                "jupyterlab",
                "--no-browser",
                "--ServerApp.ip=127.0.0.1",
                f"--ServerApp.port={port}",
                "--ServerApp.port_retries=0",
                f"--ServerApp.base_url={_PREFIX}",
                f"--ServerApp.root_dir={documents}",
                "--ServerApp.allow_root=True",
                _terminal_options(documents),
            ]
            env = _environment(self.root, self.token)
            if env.get("CONDA_EXE"):
                command.append("--ServerApp.kernel_spec_manager_class=nb_conda_kernels.CondaKernelSpecManager")
            self.process = subprocess.Popen(
                command,
                cwd=self.root,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError:
            return "无法启动 JupyterLab，请检查平台目录权限和 Python 环境"
        deadline = asyncio.get_running_loop().time() + 45
        while self.alive and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.2)
            with suppress(httpx.HTTPError):
                response = await self.client.get(self.origin + _PREFIX + "lab", headers=self.auth, timeout=3)
                if response.status_code == 200:
                    if b"jupyter-config-data" in response.content:
                        return None
                    await self._stop(graceful=True)
                    return "未找到 JupyterLab 页面资源，" + _INSTALL
        if self.alive:
            await self._stop(graceful=False)
            return "JupyterLab 启动超时，请重试"
        return "JupyterLab 子进程启动失败，" + _INSTALL

    def _terminate(self):
        if self.alive:
            terminate_process_tree(self.process)

    async def _stop(self, *, graceful):
        # 优先让 Server 关闭所有内核和终端。初始化中或无响应时回收整棵进程树。
        if self.alive and graceful:
            with suppress(httpx.HTTPError, subprocess.TimeoutExpired):
                await self.client.post(self.origin + _PREFIX + "api/shutdown", headers=self.auth, timeout=2)
                await asyncio.to_thread(self.process.wait, timeout=5)
        if self.alive:
            await asyncio.to_thread(self._terminate)
        self.process = None

    async def ready(self):
        if not self.startup:
            raise HTTPException(503, _UNAVAILABLE)
        if self.startup.done() and not self.alive:
            self.startup = asyncio.create_task(self._start())
        error = await asyncio.shield(self.startup)
        if error:
            raise HTTPException(503, error)


def _same_origin(connection, local_only):
    host = connection.headers.get("host", "")
    if not python_available(connection, local_only) or connection.url.hostname not in {"127.0.0.1", "localhost", "::1"}:
        return False
    if connection.headers.get("sec-fetch-site") not in (None, "same-origin"):
        return False
    origin = connection.headers.get("origin")
    if not origin:
        return connection.scope["type"] == "http"
    scheme = "https" if connection.url.scheme in ("https", "wss") else "http"
    return origin == f"{scheme}://{host}"


def _cookie_name(connection):
    # 浏览器 Cookie 在端口间共享，同一主机可以同时打开多个平台工作区。
    return f"hscredit-lab-{connection.url.port or 0}"


def _authorized(connection, lab):
    if not lab.cookie or not _same_origin(connection, lab.local_only):
        return False
    cookie = connection.cookies.get(_cookie_name(connection), "")
    return hmac.compare_digest(cookie.encode(), lab.cookie.encode())


def _target(connection, lab, path):
    # 只向当前实例的回环端口发请求。路径和查询参数不能覆盖代理目标。
    return httpx.URL(lab.origin + _PREFIX + quote(path, safe="/@:+,="), query=connection.scope["query_string"] or None)


async def _relay(browser, upstream):
    async def to_kernel():
        while True:
            event = await browser.receive()
            if event["type"] == "websocket.disconnect":
                return
            await upstream.send(event["bytes"] if event.get("bytes") is not None else event["text"])

    async def to_browser():
        async for message in upstream:
            if isinstance(message, bytes):
                await browser.send_bytes(message)
            else:
                await browser.send_text(message)

    tasks = [asyncio.create_task(to_kernel()), asyncio.create_task(to_browser())]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def install_jupyter(app, workspace, local_only):
    """浏览器只持有本次平台签发的同源 Cookie，Jupyter 令牌留在反向代理。"""
    lab = app.state.jupyter = JupyterLab(workspace.root, local_only)
    lab.assistant = NotebookBridge()

    @app.websocket(_CHANNEL)
    async def notebook_assistant(websocket: WebSocket):
        if not _same_origin(websocket, local_only):
            await websocket.close(code=1008)
            return
        await lab.assistant.connect(websocket)

    @app.post("/api/jupyter/session")
    async def open_session(request: Request, response: Response):
        if not _same_origin(request, local_only):
            raise HTTPException(403, _LOCAL)
        await lab.ready()
        response.set_cookie(_cookie_name(request), lab.cookie, httponly=True, secure=request.url.scheme == "https", samesite="strict", path=_PREFIX)
        return {"url": _PREFIX + "lab"}

    @app.api_route(_PREFIX + "{path:path}", methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
    async def proxy(path: str, request: Request):
        if not _authorized(request, lab):
            raise HTTPException(403, "请从本机平台的 JupyterLab 菜单进入")
        if not lab.alive:
            raise HTTPException(503, _UNAVAILABLE)
        headers = {key: request.headers[key] for key in ("accept", "accept-language", "content-type", "range", "if-none-match", "if-modified-since") if key in request.headers}
        body = await request.body()
        if request.method == "POST" and path.strip("/") == "api/terminals":
            body = _terminal_request(lab.root / "notebooks", body)
        upstream = httpx.Request(request.method, _target(request, lab, path), headers={**headers, **lab.auth}, content=body)
        try:
            result = await lab.client.send(upstream, stream=True)
        except httpx.HTTPError:
            raise HTTPException(502, _UNAVAILABLE) from None
        # 不向浏览器透传上游登录 Cookie、跨域许可和私有端口。
        headers = {key: result.headers[key] for key in ("content-type", "content-disposition", "content-range", "accept-ranges", "etag", "last-modified", "content-security-policy") if key in result.headers}
        headers["cache-control"] = "no-store"
        headers["x-frame-options"] = "SAMEORIGIN"
        if "location" in result.headers:
            location = result.headers["location"].removeprefix(lab.origin)
            if location.startswith(_PREFIX):
                headers["location"] = location
        if headers.get("content-type", "").startswith("text/html"):
            # Lab 会在页面启动配置中填入自己的 API token，浏览器端不需要它。
            body = (await result.aread()).replace(lab.token.encode(), b"")
            return Response(body, result.status_code, headers)
        return StreamingResponse(result.aiter_bytes(), result.status_code, headers, background=BackgroundTask(result.aclose))

    @app.websocket(_PREFIX + "{path:path}")
    async def channels(path: str, websocket: WebSocket):
        if not _authorized(websocket, lab) or not lab.alive:
            await websocket.close(code=1008)
            return
        from websockets.asyncio.client import connect
        from websockets.exceptions import WebSocketException

        url = str(_target(websocket, lab, path).copy_with(scheme="ws"))
        try:
            async with connect(url, origin=lab.origin, additional_headers=lab.auth, subprotocols=websocket.scope["subprotocols"] or None, proxy=None, max_size=None, close_timeout=2) as upstream:
                await websocket.accept(subprotocol=upstream.subprotocol)
                await _relay(websocket, upstream)
        except (OSError, WebSocketException, WebSocketDisconnect, asyncio.TimeoutError):
            await websocket.close(code=1011)
            return
        await websocket.close()
