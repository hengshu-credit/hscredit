"""通过平台代理在真实 Python 内核中读取数据管理快照并计算逾期金额。"""

import anyio
import pandas as pd
from fastapi.testclient import TestClient
from jupyter_client.session import Session

from hscredit.web import create_app


def test_jupyter_kernel_reads_current_workspace(tmp_path):
    app = create_app(tmp_path)

    async def bounded(scope, receive, send):
        # TestClient 的 WebSocket 接收没有 timeout 参数，直接限制每次 ASGI 调用。
        with anyio.fail_after(120):
            await app(scope, receive, send)

    origin = "http://127.0.0.1"
    with TestClient(bounded, base_url=origin, client=("127.0.0.1", 1234), headers={"Origin": origin}) as client:
        dataset = app.state.workspace.add_dataset(pd.DataFrame({"放款金额": [100, 200, 250], "FPD": [1, 0, 1]}), "放款明细")
        session = client.post("/api/jupyter/session")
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
            request = kernel.msg("execute_request", {"code": code, "silent": False, "allow_stdin": False, "user_expressions": expressions})
            request["header"]["date"] = request["header"]["date"].isoformat()
            with client.websocket_connect(f"ws://127.0.0.1{path}/channels?session_id={kernel.session}") as socket:
                socket.send_json({**request, "channel": "shell"})
                while True:
                    message = socket.receive_json()
                    if message["parent_header"].get("msg_id") == request["msg_id"] and message["header"]["msg_type"] == "execute_reply":
                        result = message["content"]
                        assert result["status"] == "ok", result
                        assert result["user_expressions"]["逾期金额"]["data"]["text/plain"] == "350", result
                        break
        finally:
            deleted = client.delete(path)
            assert deleted.status_code == 204, deleted.text
