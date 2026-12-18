"""在同一事件循环中合并已到达的同类预测请求，不为凑批定时等待。"""

import asyncio
import math
from collections import deque

from anyio.to_thread import run_sync

from .prediction_response import PlatformCode, PredictionError


def numeric_signature(records):
    """只合并同一字段布局、同一数值类型的请求，避免跨请求隐式类型转换。"""
    if not 1 <= len(records) <= 128 or not 1 <= len(records[0]) <= 256:
        return None
    layout = tuple((name, type(value)) for name, value in records[0].items())
    for row in records:
        if len(row) != len(layout):
            return None
        for name, dtype in layout:
            value = row.get(name)
            if type(value) is not dtype:
                return None
            if dtype is int and -(2**53) < value < 2**53:
                continue
            if dtype is not float or not math.isfinite(value):
                return None
    return layout


class PredictionBatches:
    """按服务、请求方法与字段布局分组，逐个请求完成响应或错误。"""

    def __init__(self, execute, *, max_pending=512, max_rows=512, max_requests=64):
        self.execute = execute
        self.max_pending = max_pending
        self.max_rows = max_rows
        self.max_requests = max_requests
        self.queues = {}
        self.pending = 0
        self.workers = set()

    async def drain(self):
        if self.workers:
            await asyncio.gather(*tuple(self.workers), return_exceptions=True)

    async def submit(self, identifier, method, records, authorization, limiter):
        if self.pending >= self.max_pending:
            raise PredictionError(PlatformCode.SERVICE_UNAVAILABLE, "预测请求已满，请稍后重试")
        self.pending += 1
        try:
            layout = numeric_signature(records)
            if layout is not None:
                loop = asyncio.get_running_loop()
                key = (loop, identifier, method, layout)
                future = loop.create_future()
                queue = self.queues.get(key)
                if queue is None:
                    queue = self.queues[key] = deque([(future, records, authorization)])
                    task = loop.create_task(self._drain(key, queue, limiter))
                    self.workers.add(task)
                    task.add_done_callback(self.workers.discard)
                else:
                    queue.append((future, records, authorization))
                result = await future
                if isinstance(result, Exception):
                    raise result
                if result is not None:
                    return result
            # 包含文本、缺失值、大批量数据或有状态模型的请求单独执行。
            (result,) = await run_sync(self.execute, identifier, method, [(records, authorization)], limiter=limiter)
            if isinstance(result, Exception):
                raise result
            return result
        finally:
            self.pending -= 1

    async def _drain(self, key, queue, limiter):
        _, identifier, method, _ = key
        batch = []
        try:
            while queue:
                batch = []
                rows = 0
                while queue and len(batch) < self.max_requests:
                    if batch and rows + len(queue[0][1]) > self.max_rows:
                        break
                    item = queue.popleft()
                    if not item[0].cancelled():
                        batch.append(item)
                        rows += len(item[1])
                if not batch:
                    continue
                try:
                    results = await run_sync(self.execute, identifier, method, [(r, auth) for _, r, auth in batch], limiter=limiter)
                    if len(results) != len(batch):
                        raise RuntimeError("预测批次的返回数量不匹配")
                except Exception as exc:
                    results = [exc] * len(batch)
                for (future, _, _), result in zip(batch, results):
                    if not future.done():
                        future.set_result(result)
        finally:
            self.queues.pop(key, None)
            for future, _, _ in [*batch, *queue]:
                if not future.done():
                    future.cancel()
