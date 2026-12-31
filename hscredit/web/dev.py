"""为本地热更新服务创建带实例标识的平台应用。"""

import multiprocessing
import os
import sys
from uuid import uuid4


def create_dev_app():
    """开发时仅提供接口和重载标识，页面统一由 Vite 提供。"""
    from .server import create_app

    app = create_app(data_dir=os.environ.get("HSCREDIT_PLATFORM_DATA_DIR"), token=os.environ.get("HSCREDIT_PLATFORM_TOKEN"), serve_frontend=False)
    # 仅 uvicorn --reload 启动的开发实例共享常驻监控进程，普通关闭仍终止任务。
    parent = multiprocessing.parent_process()
    if parent is not None and "--reload" in sys.argv:
        import psutil

        supervisor = psutil.Process(parent.pid)
        app.state.jobs.dev_supervisor = [supervisor.pid, supervisor.create_time()]
    app.state.dev_instance = uuid4().hex
    return app
