"""通过平台代理在真实 Python 内核中读取数据管理快照并计算逾期金额。"""

import json
from time import monotonic

import httpx
import pandas as pd
import pytest
from jupyter_client.session import Session
from websockets.sync.client import connect

from hscredit.web import launch


def _shell(socket, kernel, command, content, timeout):
    """按请求 ID 等待内核回复，其他通道的活动不会重置截止时间。"""
    request = kernel.msg(command + "_request", content)
    request["header"]["date"] = request["header"]["date"].isoformat()
    socket.send(json.dumps({**request, "channel": "shell"}))
    deadline = monotonic() + timeout
    observed = set()
    while monotonic() < deadline:
        try:
            message = json.loads(socket.recv(timeout=max(0, deadline - monotonic())))
        except TimeoutError:
            break
        kind = message["header"]["msg_type"]
        observed.add(kind)
        if message["parent_header"].get("msg_id") == request["msg_id"] and kind == command + "_reply":
            return message["content"]
    pytest.fail(f"等待内核 {command}_reply 超过 {timeout} 秒，已收到的消息类型为 {sorted(observed)}")


@pytest.fixture
def platform(tmp_path):
    server = launch(port=0, data_dir=tmp_path, background=True, open_browser=False)
    try:
        yield server
    finally:
        server.stop()


def test_jupyter_kernel_reads_current_workspace(platform):
    origin = platform.url.rstrip("/")
    dataset = platform.add_dataset(pd.DataFrame({"放款金额": [100, 200, 250], "FPD": [1, 0, 1]}), "放款明细")
    with httpx.Client(base_url=origin, headers={"Origin": origin}, trust_env=False, timeout=30) as client:
        session = client.post("/api/jupyter/session", timeout=60)
        assert session.status_code == 200, session.text
        assert session.json()["url"] == "/jupyter/lab"
        assert "httponly" in session.headers["set-cookie"].lower()
        created = client.post("/jupyter/api/kernels", json={"name": "python3"})
        assert created.status_code == 201, created.text
        path = "/jupyter/api/kernels/" + created.json()["id"]
        try:
            kernel = Session()
            code = f"""from hscredit.web import list_datasets, read_dataset
item = list_datasets().iloc[0]
assert item["数据集ID"] == "{dataset['id']}"
df = read_dataset(item["数据集ID"], revision=item["版本"], columns=["放款金额", "FPD"])
"""
            expressions = {"逾期金额": "int(df.loc[df['FPD'] == 1, '放款金额'].sum())"}
            channels = client.build_request("GET", path + "/channels", params={"session_id": kernel.session})
            url = str(channels.url.copy_with(scheme="ws"))
            with connect(url, origin=origin, additional_headers={"Cookie": channels.headers["cookie"]}, proxy=None, open_timeout=30, close_timeout=5) as socket:
                info = _shell(socket, kernel, "kernel_info", {}, timeout=30)
                assert info["language_info"]["name"] == "python", info
                content = {"code": code, "silent": False, "allow_stdin": False, "user_expressions": expressions}
                result = _shell(socket, kernel, "execute", content, timeout=60)
                assert result["status"] == "ok", result
                assert result["user_expressions"]["逾期金额"]["data"]["text/plain"] == "350", result
        finally:
            deleted = client.delete(path)
            assert deleted.status_code == 204, deleted.text
