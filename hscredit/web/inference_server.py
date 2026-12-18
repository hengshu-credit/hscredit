"""只读已发布制品的独立推理应用，不启动分析调度器或占用工作台目录锁。"""

import json
import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from .http_guard import install_guard
from .serving import install_serving


class ServiceDirectory:
    """只提供服务元数据和制品路径，工作台通过原子替换发布变更。"""

    service_epoch = 0

    def __init__(self, root):
        self.root = Path(root or Path.home() / ".hscredit" / "platform").expanduser().resolve()
        (self.root / "services").mkdir(parents=True, exist_ok=True)

    def path(self, kind, identifier):
        if kind != "services" or not re.fullmatch(r"[0-9a-f]{32}", identifier):
            raise ValueError("服务标识不合法")
        return self.root / "services" / identifier

    def get(self, kind, identifier):
        return json.loads((self.path(kind, identifier) / "metadata.json").read_text(encoding="utf-8"))


def create_inference_app(data_dir=None, *, local_only=False, record_prediction_bodies=None):
    """仅开放取令牌、查有效期、预测和服务文档，日志与工作台共用 SQLite。"""
    if not isinstance(local_only, bool) or record_prediction_bodies is not None and not isinstance(record_prediction_bodies, bool):
        raise ValueError("local_only 和 record_prediction_bodies 必须是布尔值")
    directory = ServiceDirectory(data_dir)

    @asynccontextmanager
    async def lifespan(app):
        async with calls.running(app):
            yield

    app = FastAPI(title="hscredit 独立推理服务", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.workspace = directory
    install_guard(app, local_only=local_only)
    calls = install_serving(app, directory, local_only=local_only, record_bodies=local_only if record_prediction_bodies is None else record_prediction_bodies, inference_only=True)
    return app
