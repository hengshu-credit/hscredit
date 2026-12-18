"""风控平台的前台、Notebook 后台启动与停止接口。"""

import ipaddress
import socket
import threading
import time
import webbrowser
from pathlib import Path
from urllib.parse import quote


class PlatformServer:
    """后台服务句柄。

    **参数**

    :param server: Uvicorn 服务。
    :param sock: 已绑定的监听套接字。
    :param url: 工作台访问链接。

    **属性**

    :ivar url: 可直接在浏览器访问的链接。

    **参考样例**

    >>> server = launch(background=True)  # doctest: +SKIP
    >>> server.stop()  # doctest: +SKIP
    """

    def __init__(self, server, sock, url):
        self.server, self.sock, self.url = server, sock, url
        self.thread = None

    def stop(self):
        """停止服务和未完成任务，保留配置供重新执行。"""
        self.server.should_exit = True
        if self.thread:
            self.thread.join(timeout=30)
            if self.thread.is_alive():
                raise RuntimeError("后台任务仍在结束中，请稍后再次调用 stop()")
        self.sock.close()

    def add_dataset(self, data, name="Python 数据集"):
        """将内存中的 DataFrame 注册到工作台。"""
        workspace = self.server.config.app.state.workspace
        if not hasattr(workspace, "add_dataset"):
            raise RuntimeError("请通过风控平台管理数据集")
        return workspace.add_dataset(data, name)

    def __repr__(self):
        return f"hscredit 风控平台：{self.url}"


def launch(host="127.0.0.1", port=8765, *, data_dir=None, background=False, open_browser=True, token=None, demo=False, max_concurrent_jobs=None):
    """启动风控平台，返回带有 ``url``、``add_dataset`` 和 ``stop`` 的服务句柄。

    :param host: 监听地址，默认使用本机回环地址。
    :param port: 监听端口，设为 0 时自动选择空闲端口。
    :param data_dir: 数据集、任务与报告的存储目录，默认使用用户主目录下的 ``.hscredit/platform``。
    :param background: 是否在后台线程运行。在 Notebook 中设为 True 可继续执行其他单元格。
    :param open_browser: 服务就绪后是否打开浏览器。
    :param token: 平台访问令牌。监听非回环地址时须提供至少 16 位令牌。
    :param demo: 是否在启动时加载 hscredit 示例数据。
    :param max_concurrent_jobs: 同时运行的任务数，范围为 1 至 10，默认 2。
    :return: 服务句柄。后台模式在服务就绪后返回，前台模式在服务停止后返回。
    """
    from . import create_app

    if not isinstance(port, int) or not 0 <= port <= 65535:
        raise ValueError("端口必须在 0 到 65535 之间")
    try:
        loopback = host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = False
    if not loopback and (not token or len(token) < 16):
        raise ValueError("非本机监听必须设置至少 16 位的访问令牌 token")
    app = create_app(data_dir=data_dir, token=token, max_concurrent_jobs=max_concurrent_jobs, local_only=loopback)
    if demo:
        from .demo import load_demo

        load_demo(app.state.workspace)
    return _listen(app, host, port, background, open_browser, token, "风控平台")


def launch_inference(host="127.0.0.1", port=8766, *, data_dir=None, background=False, record_prediction_bodies=None):
    """仅监听服务接口。在另一个 Python 进程调用，即可与后台分析任务独立运行。"""
    from . import create_inference_app

    if not isinstance(port, int) or not 0 <= port <= 65535:
        raise ValueError("端口必须在 0 到 65535 之间")
    try:
        local_only = host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        local_only = False
    app = create_inference_app(data_dir=data_dir, local_only=local_only, record_prediction_bodies=record_prediction_bodies)
    return _listen(app, host, port, background, False, None, "独立推理服务")


def _listen(app, host, port, background, open_browser, token, title):
    try:
        import uvicorn
    except ImportError as exc:
        raise ImportError('请先运行 pip install "hscredit[web]"') from exc

    sock = socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET)
    try:
        sock.bind((host, port))
        sock.listen(128)
    except OSError:
        sock.close()
        raise
    bound_port = sock.getsockname()[1]
    address = "127.0.0.1" if host == "0.0.0.0" else "[::1]" if host == "::" else f"[{host}]" if ":" in host else host
    url = f"http://{address}:{bound_port}/" + (f"#token={quote(token, safe='')}" if token else "")
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    handle = PlatformServer(server, sock, url)

    def show_when_ready():
        for _ in range(200):
            if server.started:
                if open_browser:
                    webbrowser.open(url)
                return
            if server.should_exit:
                return
            time.sleep(0.05)

    if background:
        handle.thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        handle.thread.start()
        show_when_ready()
        if not server.started:
            handle.stop()
            raise RuntimeError("平台未能正常启动，请检查服务日志")
    else:
        threading.Thread(target=show_when_ready, daemon=True).start()
    print(f"hscredit {title}：{url}")
    print(f"数据目录：{Path(app.state.workspace.root)}")
    if not background:
        try:
            server.run(sockets=[sock])
        finally:
            sock.close()
    return handle
