"""工作台和独立推理服务共用的访问检查与 HTTP 响应头。"""

import hmac
from urllib.parse import urlsplit

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.datastructures import MutableHeaders

from .downloads import DOWNLOAD_HEADER


def install_guard(app, *, local_only, token=None):
    def reject_request(request):
        host = request.headers.get("host", "")
        hostname = urlsplit("http://" + host).hostname
        if local_only and hostname not in {"localhost", "127.0.0.1", "::1", "testserver"}:
            if request.url.path.startswith("/services/"):
                from .prediction_response import PlatformCode, platform_response

                return platform_response(request, PlatformCode.DOMAIN_RESTRICTED, detail="仅允许本机地址访问")
            return JSONResponse({"detail": "仅允许本机地址访问"}, status_code=403)
        if request.url.path.startswith("/api/"):
            if request.headers.get(DOWNLOAD_HEADER) and request.method not in {"GET", "HEAD"}:
                return JSONResponse({"detail": "链接取数不能代为执行平台管理操作"}, status_code=403)
            if token and not hmac.compare_digest(request.headers.get("authorization", ""), "Bearer " + token):
                return JSONResponse({"detail": "访问令牌无效，请使用完整的启动链接"}, status_code=401)
            origin = request.headers.get("origin")
            if origin and urlsplit(origin).netloc != host:
                return JSONResponse({"detail": "不允许跨站请求"}, status_code=403)
            if request.headers.get("sec-fetch-site") == "cross-site":
                return JSONResponse({"detail": "不允许跨站请求"}, status_code=403)
        return None

    class Protect:
        """原生 ASGI 中间件，避免为每个请求额外复制流和调度转发任务。"""

        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            if scope["type"] != "http":
                return await self.app(scope, receive, send)
            request = Request(scope)
            rejected = reject_request(request)
            if rejected is not None:
                return await rejected(scope, receive, send)
            management = request.url.path.startswith("/api/")

            async def secured(message):
                if message["type"] == "http.response.start":
                    headers = MutableHeaders(scope=message)
                    headers["X-Content-Type-Options"] = "nosniff"
                    headers["Referrer-Policy"] = "no-referrer"
                    if management:
                        headers["Cache-Control"] = "no-store"
                await send(message)

            return await self.app(scope, receive, secured)

    app.add_middleware(Protect)
