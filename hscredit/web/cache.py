"""单工作区的有界缓存，相同键的并发请求共享一次计算。"""

from collections import OrderedDict
from concurrent.futures import Future
from threading import Lock


class ReadCache:
    """按条目数量和总权重淘汰最近最少使用的结果，调用方只读共享值。"""

    def __init__(self, entries, budget):
        self.entries = entries
        self.budget = budget
        self._used = 0
        self._items = OrderedDict()
        self._pending = {}
        self._lock = Lock()

    def get(self, key, load, weight=len):
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key][0]
            pending = self._pending.get(key)
            owner = pending is None
            if owner:
                pending = self._pending[key] = Future()
        if not owner:
            return pending.result()
        try:
            value = load()
            size = weight(value)
            if size <= self.budget:
                with self._lock:
                    self._items[key] = (value, size)
                    self._used += size
                    while len(self._items) > self.entries or self._used > self.budget:
                        _, (_, cost) = self._items.popitem(last=False)
                        self._used -= cost
            pending.set_result(value)
            return value
        except BaseException as exc:
            pending.set_exception(exc)
            raise
        finally:
            with self._lock:
                self._pending.pop(key, None)
