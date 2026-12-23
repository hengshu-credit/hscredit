"""构建原生依赖时重试下载连接失败，确保不拼接残缺源码。"""

import hashlib
from io import BytesIO
from unittest.mock import Mock
from urllib.error import HTTPError, URLError

import pytest

from scripts import build_python315_wheels as build


def test_source_download_restarts_after_handshake_timeout_and_partial_read(tmp_path, monkeypatch):
    class Interrupted(BytesIO):
        def read(self, size):
            if self.tell():
                raise ConnectionResetError()
            return super().read(size)

    fetch = Mock(side_effect=[URLError(TimeoutError()), Interrupted(b"incomplete download"), BytesIO(b"source")])
    sleep = Mock()
    monkeypatch.setattr(build, "urlopen", fetch)
    monkeypatch.setattr(build.time, "sleep", sleep)
    path = tmp_path / "source.tar.gz"
    digest = build._download_source("https://example.org/source.tar.gz", path)
    assert path.read_bytes() == b"source"
    assert digest.hexdigest() == hashlib.sha256(b"source").hexdigest()
    assert fetch.call_count == 3 and sleep.call_count == 2


@pytest.mark.parametrize("failure,attempts", [("timeout", 3), ("http-404", 1)])
def test_source_download_propagates_failure(tmp_path, monkeypatch, failure, attempts):
    # Python 3.9 的 HTTPError 会把 pytest 查询的 __name__ 转发给响应流。
    error = URLError(TimeoutError()) if failure == "timeout" else HTTPError("url", 404, "missing", {}, BytesIO())
    fetch = Mock(side_effect=error)
    monkeypatch.setattr(build, "urlopen", fetch)
    monkeypatch.setattr(build.time, "sleep", Mock())
    with pytest.raises(URLError) as raised:
        build._download_source("https://example.org/source.tar.gz", tmp_path / "source.tar.gz")
    assert raised.value is error
    assert fetch.call_count == attempts
