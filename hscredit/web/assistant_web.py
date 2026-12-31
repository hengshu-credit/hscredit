"""复用公共工作台与旧版快照的原生 DSH Web，使用私有管道处理本机 MCP 调用。"""

import json
import secrets
import subprocess
import threading
from collections import OrderedDict
from concurrent.futures import Future
from contextlib import suppress
from urllib.parse import urlsplit

from fastapi import HTTPException

from .assistant import _ASSETS, _environment, _json, _runtime
from .jobs import terminate_process_tree


class _WebProcess:
    def __init__(self, root, settings, config, execute):
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.url = None
        self.ready = threading.Event()
        self.execute = execute
        self.pending = {}
        self.pipe_lock = threading.Lock()
        self.process = subprocess.Popen(
            [settings["node"], str(_ASSETS / "worker.mjs")],
            cwd=_runtime(),
            env=_environment(str(root), settings["key"]),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.reader = threading.Thread(target=self._listen, daemon=True, name="hscredit-dsh-web")
        self.reader.start()
        try:
            self._send(dict(config, web=True, root=str(root)))
            if not self.ready.wait(50) or not self.url:
                raise HTTPException(503, "DSH Web 启动失败或超时，请检查 Node.js 和助手依赖")
        except BaseException:
            self.close()
            raise

    def _send(self, message):
        with self.pipe_lock:
            self.process.stdin.write((_json(message) + "\n").encode())
            self.process.stdin.flush()

    def _complete(self, identifier, future):
        self.pending.pop(identifier, None)
        if future.cancelled():
            return
        result = {"result": {"提示": "笔记本通信失败，请核对实际状态"}, "error": True} if future.exception() else future.result()
        with suppress(OSError, ValueError):
            self._send({"id": identifier, **result})

    def _listen(self):
        try:
            with self.process.stdout as pipe:
                while True:
                    line = pipe.readline(262144)
                    if not line:
                        return
                    event = json.loads(line)
                    if event["type"] == "ready":
                        url = urlsplit(event["url"])
                        if url.scheme != "http" or url.hostname != "127.0.0.1" or not url.port or url.username is not None:
                            return
                        self.url = event["url"]
                        self.ready.set()
                    elif event["type"] == "call" and self.url:
                        result = self.execute(event["name"], event["arguments"], event.get("notebook"))
                        if isinstance(result, Future):
                            # 等待笔记本确认或内核运行时，仍需处理停止请求和其他会话。
                            self.pending[event["id"]] = result
                            result.add_done_callback(lambda future, identifier=event["id"]: self._complete(identifier, future))
                        else:
                            self._send({"id": event["id"], **result})
                    elif event["type"] == "cancel":
                        pending = self.pending.pop(event["id"], None)
                        if pending is not None:
                            pending.cancel()
                    else:
                        return
        except (OSError, ValueError, KeyError, TypeError):
            # 不将含有临时登录地址或工具数据的协议行写入日志。
            pass
        finally:
            for future in list(self.pending.values()):
                future.cancel()
            self.ready.set()

    def close(self):
        for future in list(self.pending.values()):
            future.cancel()
        with suppress(OSError):
            self.process.stdin.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            terminate_process_tree(self.process)
        self.reader.join(timeout=2)


class HarnessWeb:
    """常驻公共工作台。旧版快照共用剩余实例名额，按原目录恢复。"""

    def __init__(self, workspace):
        self.root = workspace.root / "assistant"
        self.lock = threading.Lock()
        self.processes = OrderedDict()
        self.references = OrderedDict()
        self.reference_lock = threading.Lock()
        self.closed = False

    def reference(self, binding, graph):
        """仅保留当前平台进程签发的引用，不在对话中传递数据路径或快照内容。"""
        identifier = secrets.token_hex(16)
        with self.reference_lock:
            if len(self.references) >= 1024:
                self.references.popitem(last=False)
            self.references[identifier] = (binding, graph)
        return identifier

    def resolve(self, identifier):
        # MCP 在子进程读线程中回调，不能与等待子进程退出的 close() 共用进程锁。
        with self.reference_lock:
            return self.references.get(identifier) if isinstance(identifier, str) else None

    def open(self, binding, hostname, settings, config, execute):
        key = f"{binding.dataset_id}-{binding.revision}" if binding.dataset_id else "general"
        if binding.workspace:
            key = "workspace"
        with self.lock:
            if self.closed:
                raise HTTPException(503, "工作台正在停止")
            instance = self.processes.pop(key, None)
            if instance and (binding.restart or instance.process.poll() is not None or not instance.reader.is_alive()):
                instance.close()
                instance = None
            if instance is None:
                if len(self.processes) >= 2:
                    oldest = next(name for name in self.processes if name != "workspace")
                    self.processes.pop(oldest).close()
                instance = _WebProcess(self.root / key, settings, config, execute)
            self.processes[key] = instance
            return instance.url.replace("http://127.0.0.1:", "http://" + hostname + ":", 1)

    def close(self):
        """停止全部 Web 子进程并使本次启动地址失效。"""
        with self.lock:
            self.closed = True
            for instance in self.processes.values():
                instance.close()
            self.processes.clear()
            with self.reference_lock:
                self.references.clear()
