"""任务队列与可终止的独立计算进程，主进程独占任务状态的发布权。"""

import json
import logging
import os
import subprocess
import sys
import threading
import time
from collections import deque
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import psutil

from .cache import ReadCache
from .job_output import PREVIEW_FILE, SUMMARY_FILE
from .storage import now, write_json

ACTIVE_STATUSES = {"排队中", "运行中", "停止中"}
MAX_ACTIVE_JOBS = 10
STAGED_RESULT = "result.pending"
CHART_INDEX = "chart-index.json"


def _chart_index(result):
    images = [{"title": image["title"], "file": image["file"]} for image in result.get("images", [])]
    for key, model in result.get("visuals", {}).items():
        for image in model.get("images", []):
            images.append({"title": f"{model.get('name') or key} / {image['title']}", "file": image["file"]})
    return images


def read_chart_index(directory):
    """按需读取图表目录。历史任务及目录损坏时从原结果回退。"""
    try:
        images = json.loads((directory / CHART_INDEX).read_text(encoding="utf-8"))
        if isinstance(images, list) and all(isinstance(item, dict) and item.keys() == {"title", "file"} for item in images):
            return images
    except (OSError, ValueError):
        pass
    return _chart_index(json.loads((directory / "result.json").read_text(encoding="utf-8")))


def stage_result(directory, outcome):
    """子进程只写一次完整结果，调度器仅需读取发布状态和产物清单。"""
    result = outcome["result"]
    if result is None:
        return outcome
    # 私有文件在子进程正常退出且调度器确认未取消前不可见。紧凑 JSON 保留原始精度及键顺序。
    (directory / STAGED_RESULT).write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    if outcome["ok"]:
        images = _chart_index(result)
        if images:
            # 目录只是可重建的缓存，写入失败不能影响正式结果。
            with suppress(OSError):
                write_json(directory / CHART_INDEX, images)
    summary = {key: result[key] for key in ("artifacts", "completion_message") if key in result}
    return {**outcome, "staged": True, "result": summary}


def _running(process):
    """重载后接管的是经身份核对的 psutil 进程，不再持有原 Popen 句柄。"""
    if isinstance(process, psutil.Process):
        try:
            return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return False
    return process is not None and process.poll() is None


def terminate_process_tree(process):
    """终止当前任务及其派生进程，等待进程实际退出后才返回。"""
    try:
        root = psutil.Process(process.pid)
        if getattr(process, "_hscredit_created", root.create_time()) != root.create_time():
            process.wait()
            return
        children = root.children(recursive=True)
    except psutil.NoSuchProcess:
        process.wait()
        return
    # 先暂停计算进程，防止退出期间继续启动子任务或发布结果。
    for item in [root, *children]:
        try:
            item.suspend()
        except psutil.NoSuchProcess:
            pass
    for item in children[::-1] + [root]:
        try:
            item.kill()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(children + [root], timeout=5)
    if any(item.is_running() and item.status() != psutil.STATUS_ZOMBIE for item in alive):
        raise RuntimeError("计算进程尚未退出，请稍后再次停止")
    process.wait(timeout=5)


def read_progress(directory):
    try:
        return json.loads((directory / "progress.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


class JobIndex:
    """仅由独占工作区的主进程更新，持久化成功后才切换列表版本。"""

    def __init__(self, workspace):
        self.workspace = workspace
        self.active = {}
        self.version = uuid4().hex
        self.rows = {}
        self.size = 0
        self.snapshots = ReadCache(1, 16 * 1024**2)

    def publish(self, jobs):
        # 持有 workspace.lock 时调用；终态只保留紧凑的序列化结果。
        for job in jobs:
            identifier = job["id"]
            if job["status"] in ACTIVE_STATUSES:
                self.active[identifier] = job
            else:
                self.active.pop(identifier, None)
            old = self.rows.get(identifier)
            if old and old[1]:
                self.size -= len(old[1])
            body = json.dumps(job, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
            if self.size + len(body) > 32 * 1024**2 and identifier not in self.active:
                body = None
            self.rows[identifier] = (job["created_at"], body)
            self.size += len(body or b"")
        self.version = uuid4().hex

    def snapshot(self, previous):
        with self.workspace.lock:
            version = self.version
            etag = '"' + version + '"'
            if previous == etag:
                return etag, None
            rows = tuple(self.rows.items())

        def encode():
            ordered = sorted(rows, key=lambda item: item[1][0], reverse=True)
            return b"[" + b",".join(body or (self.workspace.path("jobs", key) / "metadata.json").read_bytes() for key, (_, body) in ordered) + b"]"

        return etag, self.snapshots.get(version, encode)


class JobManager:
    """按并发上限调度独立任务进程，支持取消排队任务及中止运行任务。

    **参数**
    :param workspace: 当前平台工作区。
    :param max_concurrent_jobs: 同时运行的任务数，默认 2。

    **属性**
    :ivar processes: 已领取任务的标识及对应的计算进程。

    **参考样例**
    >>> manager = JobManager(workspace)  # doctest: +SKIP
    >>> manager.start()  # doctest: +SKIP
    """

    def __init__(self, workspace, max_concurrent_jobs=None):
        self.max_concurrent_jobs = 2 if max_concurrent_jobs is None else max_concurrent_jobs
        if type(self.max_concurrent_jobs) is not int or not 1 <= self.max_concurrent_jobs <= MAX_ACTIVE_JOBS:
            raise ValueError(f"并发任务数必须是 1 到 {MAX_ACTIVE_JOBS} 之间的整数")
        self.workspace = workspace
        self.index = JobIndex(workspace)
        self.condition = threading.Condition(workspace.lock)
        self.queue = deque()
        self.reserved = 0
        self.validation_slots = threading.BoundedSemaphore(self.max_concurrent_jobs)
        self.stop_requested = set()
        self.closed = False
        self.processes = {}
        self.threads = []
        self.dev_supervisor = None

    def restore(self, history):
        """仅在持有工作区独占锁且仍属同一开发重载进程时恢复任务。"""
        running, queued = [], []
        for i, job in enumerate(history):
            status = job["status"]
            if status not in ACTIVE_STATUSES:
                continue
            identifier = job["id"]
            if self.dev_supervisor and job.get("dev_supervisor") == self.dev_supervisor:
                if status == "排队中":
                    queued.append(identifier)
                else:
                    running.append(identifier)
                    if status == "停止中":
                        self.stop_requested.add(identifier)
                continue
            history[i] = self.workspace.update("jobs", identifier, status="失败", message="上次服务退出，任务中断，请重新提交", finished_at=now())
        # 历史清单按提交时间倒排，先接管已在计算的任务，再按原顺序领取队列。
        self.queue.extend(reversed(running))
        self.queue.extend(reversed(queued))
        self.index.publish(history)
        self.workspace.job_index = self.index

    def _resume_worker(self, job):
        """确认原进程仍是当前工作区的同一任务，身份不符时绝不向该 PID 发送信号。"""
        pid = job.get("worker_pid")
        if not pid:
            raise RuntimeError("开发服务重载时计算进程尚未登记，未重复启动任务")
        try:
            process = psutil.Process(pid)
            if not _running(process):
                return None
            if process.create_time() != job.get("worker_created") or process.cmdline()[1:] != self._command(job["id"])[1:]:
                raise RuntimeError("开发服务重载后计算进程身份不符，未接管该进程")
            process._hscredit_created = process.create_time()
            return process
        except psutil.NoSuchProcess:
            # 已在重载间隙退出，由调度线程核对原子写入的完成清单。
            return None

    def start(self):
        for index in range(self.max_concurrent_jobs):
            thread = threading.Thread(target=self._loop, name=f"hscredit-job-manager-{index + 1}", daemon=True)
            thread.start()
            self.threads.append(thread)

    def enqueue(self, identifier):
        with self.condition:
            if self.closed:
                raise RuntimeError("服务正在关闭，不能提交新任务")
            wake = not self.queue
            self.queue.append(identifier)
            if wake:
                self.condition.notify_all()

    def stop(self, identifier):
        with self.condition:
            metadata = self.workspace.get("jobs", identifier)
            if metadata["status"] not in ACTIVE_STATUSES:
                return metadata
            self.stop_requested.add(identifier)
            if metadata["status"] == "排队中":
                self.queue = deque(item for item in self.queue if item != identifier)
                self.stop_requested.discard(identifier)
                return self.workspace.update("jobs", identifier, status="已停止", message="已取消排队，可重新执行", artifacts=[], finished_at=now())
            self.condition.notify_all()
            return self.workspace.update("jobs", identifier, status="停止中", message="正在终止计算进程，请稍候", artifacts=[])

    def close(self):
        with self.condition:
            self.closed = True
            if not self.dev_supervisor:
                for identifier in list(self.queue):
                    self.stop(identifier)
                for identifier in self.processes:
                    self.stop(identifier)
            self.condition.notify_all()
        deadline = time.monotonic() + 20
        for thread in self.threads:
            thread.join(timeout=max(0, deadline - time.monotonic()))
            if thread.is_alive():
                raise RuntimeError("后台计算仍在关闭，请稍后检查任务状态")

    def _command(self, identifier):
        return [sys.executable, "-m", f"{__package__}._worker", str(self.workspace.root), identifier]

    def _loop(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.closed or bool(self.queue))
                if self.closed:
                    return
                identifier = self.queue.popleft()
                job = self.workspace.get("jobs", identifier)
                if job["status"] not in ACTIVE_STATUSES:
                    continue
                self.processes[identifier] = None
            started = time.monotonic()
            try:
                if job["status"] == "排队中":
                    process = self._spawn(identifier)
                    if process is None:
                        continue
                else:
                    process = self._resume_worker(job)
                    started -= max(0, time.time() - datetime.fromisoformat(job["started_at"]).timestamp())
                    with self.condition:
                        self.processes[identifier] = process
                    action = "接管原进程" if process is not None else "核对原进程完成清单"
                    logging.getLogger("uvicorn.error").info("开发服务重载，任务 %s %s（PID %s）", identifier, action, job["worker_pid"])
                self._monitor(identifier, started, process)
            except Exception as exc:
                process = self.processes[identifier]
                if _running(process):
                    terminate_process_tree(process)
                with self.condition:
                    self._finish(identifier, started, status="失败", message=f"任务执行异常：{exc}", artifacts=[])
            finally:
                with self.condition:
                    # 仍在计算的任务由下一实例接管，不能在交接窗口删除预览或待发布结果。
                    if identifier not in self.index.active:
                        for name in (SUMMARY_FILE, PREVIEW_FILE, STAGED_RESULT):
                            with suppress(OSError):
                                (self.workspace.path("jobs", identifier) / name).unlink(missing_ok=True)
                    del self.processes[identifier]
                    self.stop_requested.discard(identifier)

    def _finish(self, identifier, started, *, status, message, artifacts, **changes):
        """锁内发布终态，并在最后一次轮询可见之前补齐日志。"""
        self.workspace.update("jobs", identifier, status=status, message=message, artifacts=artifacts, finished_at=now(), **changes)
        if status == "成功":
            books = sum(name.endswith(".xlsx") for name in artifacts)
            message = f"100%  {message} · {books} 份工作簿 · {len(artifacts)} 个产物"
        line = f"[{time.strftime('%H:%M:%S')}] {message} · 耗时 {time.monotonic() - started:.1f} 秒\n"
        # 日志写入失败不能覆盖已发布的结果。子进程的最后一条输出可能没有换行。
        with suppress(OSError, UnicodeError), (self.workspace.path("jobs", identifier) / "worker.log").open("a+b") as stream:
            if stream.seek(0, 2):
                stream.seek(-1, 2)
                if stream.read(1) != b"\n":
                    stream.write(b"\n")
            stream.write(line.encode("utf-8"))

    def _spawn(self, identifier):
        directory = self.workspace.path("jobs", identifier)
        environment = os.environ.copy()
        from hscredit.utils.parallel import get_physical_cpu_count

        cpu_budget = max(1, get_physical_cpu_count() // self.max_concurrent_jobs)
        environment["HSCREDIT_PLATFORM_CPU_BUDGET"] = str(cpu_budget)
        environment["LOKY_MAX_CPU_COUNT"] = str(cpu_budget)
        # 在子进程导入数值库前分配预算，已有更小的线程数仍生效。
        for name in ("OMP_THREAD_LIMIT", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
            configured = environment.get(name, "")
            limit = min(int(configured), cpu_budget) if configured.isdigit() and int(configured) > 0 else cpu_budget
            environment[name] = str(limit)
        environment.update(HSCREDIT_LIGHT_IMPORT="1", MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
        # 开发模式的 API 会被替换，计算进程只随稳定的重载父进程退出。
        pid, created = self.dev_supervisor or (os.getpid(), psutil.Process().create_time())
        environment["HSCREDIT_PLATFORM_PARENT_PID"] = str(pid)
        environment["HSCREDIT_PLATFORM_PARENT_CREATED"] = str(created)
        package_root = str(Path(__file__).resolve().parents[2])
        environment["PYTHONPATH"] = package_root + os.pathsep + environment.get("PYTHONPATH", "")
        with self.condition:
            if identifier in self.stop_requested or self.closed or self.workspace.get("jobs", identifier)["status"] != "排队中":
                return
            if self.dev_supervisor:
                # 在创建进程前持久化领取状态，异常退出也不能将已领取的任务再次入队。
                self.workspace.update("jobs", identifier, status="运行中", message="正在启动计算")
            with (directory / "worker.log").open("wb") as log:
                options = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
                process = subprocess.Popen(self._command(identifier), cwd=directory, env=environment, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **options)
                self.processes[identifier] = process
                try:
                    process._hscredit_created = psutil.Process(process.pid).create_time()
                except psutil.NoSuchProcess:
                    pass
                identity = {"worker_created": getattr(process, "_hscredit_created", None)} if self.dev_supervisor else {}
                self.workspace.update("jobs", identifier, status="运行中", started_at=now(), worker_pid=process.pid, cpu_budget=cpu_budget, message="正在启动计算", **identity)
                return process

    def _monitor(self, identifier, started, process):
        directory = self.workspace.path("jobs", identifier)
        last_progress = None
        last_stamp = None
        progress_path = directory / "progress.json"
        while _running(process):
            with self.condition:
                if self.closed and self.dev_supervisor and identifier not in self.stop_requested:
                    return
                stopping = identifier in self.stop_requested or self.closed
            if stopping:
                try:
                    terminate_process_tree(process)
                except (psutil.Error, RuntimeError, subprocess.TimeoutExpired) as exc:
                    self.workspace.update("jobs", identifier, status="停止中", message=f"仍在停止计算：{exc}")
                    with self.condition:
                        self.condition.wait(timeout=0.5)
                    continue
                break
            try:
                stamp = progress_path.stat().st_mtime_ns
            except FileNotFoundError:
                stamp = None
            progress = read_progress(directory) if stamp is not None and stamp != last_stamp else None
            if progress:
                last_stamp = stamp
            if progress and progress != last_progress:
                with self.condition:
                    if identifier not in self.stop_requested:
                        node_state = {"flow_execution": progress["flow_execution"]} if "flow_execution" in progress else {}
                        self.workspace.update("jobs", identifier, progress=progress["progress"], message=progress["message"], **node_state)
                last_progress = progress
            with self.condition:
                self.condition.wait(timeout=0.1)
        # 兼容仍在信封内嵌完整结果的独立计算脚本。托管进程只传回清单，不再解析和重写大表。
        outcome_path = directory / "outcome.json"
        outcome = None
        # 非原父进程无法可靠获得退出码，只接受 worker 最后一步原子写入的完成清单。
        code = getattr(process, "returncode", None)
        if code in (0, None) and outcome_path.is_file():
            outcome = json.loads(outcome_path.read_text(encoding="utf-8"))
            if outcome.get("result") is not None and not outcome.get("staged"):
                write_json(directory / STAGED_RESULT, outcome["result"])
        with self.condition:
            if identifier in self.stop_requested or (self.closed and not self.dev_supervisor):
                # 结果发布与停止共享同一锁；停止后永远不再发布成功状态。
                (directory / "outcome.json").unlink(missing_ok=True)
                progress = read_progress(directory)
                node_state = {"flow_execution": progress["flow_execution"]} if "flow_execution" in progress else {}
                self._finish(identifier, started, status="已停止", message="计算已停止，可按原配置重新执行", artifacts=[], **node_state)
                return
            if outcome is None:
                if code is None:
                    raise RuntimeError("开发服务重载后计算进程已退出，未找到完成清单，请检查任务日志")
                raise RuntimeError(f"计算进程异常退出（退出码 {code}），请检查任务日志")
            if outcome.get("result") is not None:
                staged, published = directory / STAGED_RESULT, directory / "result.json"
                # 重载可能落在结果原子改名与终态登记之间。
                if staged.exists() or code is not None or not published.exists():
                    staged.replace(published)
            # 即使短节点在两次轮询之间结束，也随任务终态发布完整节点快照。
            node_state = {"flow_execution": outcome["flow_execution"]} if "flow_execution" in outcome else {}
            if outcome["ok"]:
                result = outcome["result"]
                self._finish(identifier, started, status="成功", progress=100, message=result.get("completion_message", "任务完成"), artifacts=result["artifacts"], **node_state)
            else:
                self._finish(identifier, started, status="失败", message=outcome["message"], artifacts=[], **node_state)
