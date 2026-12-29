"""从已安装的 DSH Web 提供匿名只读视图需要的静态文件。"""

import json
import os
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from threading import Lock

from fastapi import HTTPException, Response
from fastapi.responses import FileResponse

from .assistant import _ASSETS, _runtime

_LOCK = Lock()
# 原生 Cordis 加载器初始化时会构造 Function。只在无同源权限、无网络连接的沙箱内允许。
_CSP = "; ".join(
    [
        "default-src 'none'",
        "script-src 'self' 'unsafe-eval'",
        "style-src 'self' 'unsafe-inline'",
        "font-src 'self' blob: data:",
        "img-src data: blob:",
        "connect-src 'none'",
        "frame-ancestors 'self'",
        "base-uri 'none'",
        "form-action 'none'",
        "sandbox allow-scripts",
    ]
)
_HEADERS = {"Access-Control-Allow-Origin": "*", "Cache-Control": "no-cache"}
_SCRIPTS = '<link rel="stylesheet" href="theme.css">' + "".join(f'<script src="{name}.js"></script>' for name in ("boot", "client-modules", "viewer"))


@lru_cache(maxsize=1)
def _viewer_assets():
    """每个进程只构建一次静态模块清单。子进程不接收请求参数、工作区或服务凭据。"""
    runtime = _runtime()
    node = shutil.which(os.getenv("HSCREDIT_AI_NODE") or "node")
    dist = runtime / "node_modules/@deepseek-ai/dsh-web-frontend/dist"
    if not node or not (dist / "index.html").is_file():
        raise HTTPException(503, "服务端尚未安装 DSH Web")
    manifest = json.loads(
        subprocess.check_output(
            [node, str(_ASSETS / "viewer-assets.mjs")],
            cwd=runtime,
            env={k: os.environ[k] for k in ("PATH", "SystemRoot") if k in os.environ},
            stderr=subprocess.PIPE,
            timeout=15,
        )
    )
    # 保留 DSH 的入口、样式和挂载点，去掉分享页不使用的桌面图标和 PWA 清单。
    html = (dist / "index.html").read_text(encoding="utf-8")
    html = re.sub(r'<link rel="(?:manifest|apple-touch-icon|icon)"[^>]*>', "", html)
    files = {
        "index.html": html.replace("</head>", _SCRIPTS + "</head>").encode(),
        "boot.js": manifest["boot"].encode(),
        "client-modules.js": Path(manifest["bootstrap"]),
        "modules.js": b"\n;\n".join(Path(path).read_bytes() for path in manifest["modules"]),
        "viewer.js": _ASSETS / "viewer.mjs",
        "reader.js": _ASSETS / "reader.mjs",
        "theme.css": _ASSETS / "plugin/theme.css",
        **{name: Path(path) for name, path in manifest["chunks"].items()},
    }
    for pattern in ("assets/index-*.js", "assets/index-*.css", "assets/fonts/*.woff2"):
        for path in dist.glob(pattern):
            files[path.relative_to(dist).as_posix()] = path
    return files


def install_viewer(app):
    """只按清单查找，禁止以访客提交的路径访问运行时目录或代理 Harness 请求。"""

    @app.get("/share/viewer/{name:path}", include_in_schema=False)
    def share_viewer(name: str):
        try:
            with _LOCK:
                asset = _viewer_assets().get(name)
        except (OSError, subprocess.SubprocessError, ValueError):
            raise HTTPException(503, "DSH Web 资源加载失败") from None
        if asset is None:
            raise HTTPException(404, "分享资源不存在")
        if name == "index.html":
            headers = {"Content-Security-Policy": _CSP, "Cache-Control": "no-store"}
            return Response(asset, media_type="text/html", headers=headers)
        mime = {".woff2": "font/woff2", ".css": "text/css"}.get(Path(name).suffix, "text/javascript")
        if isinstance(asset, bytes):
            return Response(asset, media_type=mime, headers=_HEADERS)
        return FileResponse(asset, media_type=mime, headers=_HEADERS)
