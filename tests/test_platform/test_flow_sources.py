"""核对画布取数的表内容、版本绑定和来源重读。"""

import io
import gzip
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hscredit.web import create_app
from hscredit.web.flow import FlowGraph, flow_code, plan_graph
from hscredit.web.flow_sources import DownloadRequest, download_frame, load_datasets
from hscredit.web import downloads
from tests.test_platform import test_database_import

source = test_database_import.source


def source_graph(op, asset, features, target, recipe=None):
    nodes = [
        (op, {"dataset_id": asset["id"], "revision": asset["revision"], "acquisition": recipe or {}}),
        ("read_source", {"features": features, "target": target}),
        ("split_samples", {}),
        ("train_model", {}),
        ("evaluate_report", {}),
    ]
    return FlowGraph(nodes=[dict(id=str(i), op=op, params=p, x=i * 200, y=100) for i, (op, p) in enumerate(nodes)], edges=[dict(source=str(i), target=str(i + 1)) for i in range(4)])


def source_block(workspace, asset, op, features, target, recipe=None):
    graph = source_graph(op, asset, features, target, recipe)
    steps = plan_graph(graph, set(workspace.read_dataset(asset["id"])), (asset["id"], asset["revision"]))
    return flow_code(steps[:1], workspace.root, asset["id"], asset["revision"])


def run_source(script):
    namespace = {}
    exec(compile(script, "<流程取数回放>", "exec"), namespace)
    return namespace["source_data"]


@pytest.fixture
def download_api():
    state = {"requests": [], "score": 93}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            state["requests"].append((self.command, dict(self.headers), body))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"scores": [state["score"], 78]}).encode())

        def do_GET(self):
            state["requests"].append((self.command, dict(self.headers), b""))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(gzip.compress("评分,坏\n61,0\n82,1\n".encode("gb18030")))

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/export", state
        finally:
            server.shutdown()
            thread.join()


def test_post_transform_snapshot_and_refresh(download_api, tmp_path, monkeypatch):
    url, state = download_api
    body = '{"样本":"测试集"}'
    script = "from pathlib import Path\nimport sys, json\n" "scores = json.loads(Path(sys.argv[1]).read_bytes())['scores']\n" "Path(sys.argv[2]).write_text('评分,坏\\n'+f'{scores[0]},1\\n{scores[1]},0\\n',encoding='utf8')"
    request = dict(url=url + "?ticket=query-secret", method="POST", body=body, headers={"Authorization": "Bearer test-secret", "X-Sample": "test"}, processor="python", script=script, output_file="清洗 结果/样本.csv")
    with TestClient(create_app(tmp_path / "ws"), client=("127.0.0.1", 12345)) as client:
        endpoint = "/api/flow/sources/download"
        response = client.post(endpoint, json=request)
        assert response.status_code == 200, response.text
        asset = response.json()
        method, headers, raw = state["requests"][-1]
        assert method == "POST" and headers["Authorization"] == "Bearer test-secret" and headers["X-Sample"] == "test"
        assert headers["Content-Type"] == "application/json" and raw == body.encode()
        recipe = asset["download_recipe"]
        assert recipe["headers"] == {} and recipe["url"] == recipe["body"] == ""
        assert set(recipe["required_headers"]) == {"Authorization", "X-Sample"} and recipe["require_body"]
        workspace = client.app.state.workspace
        code = source_block(workspace, asset, "download_table", ["评分"], "坏", recipe)
        assert "test-secret" not in code and "query-secret" not in code and body not in code
        monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
        assert run_source(code)["评分"].tolist() == [93, 78] and len(state["requests"]) == 1
        monkeypatch.setenv("HSCREDIT_FLOW_REFRESH", "1")
        monkeypatch.setenv("HSCREDIT_FLOW_URL", url)
        with pytest.raises(ValueError, match="HSCREDIT_FLOW_HEADERS"):
            run_source(code)
        monkeypatch.setenv("HSCREDIT_FLOW_HEADERS", json.dumps({"authorization": "Bearer refresh", "X-Sample": "oot"}))
        with pytest.raises(ValueError, match="HSCREDIT_FLOW_BODY"):
            run_source(code)
        monkeypatch.setenv("HSCREDIT_FLOW_BODY", "refreshed=1")
        state["score"] = 99
        assert run_source(code)["评分"].tolist() == [99, 78]
        assert state["requests"][-1][2] == b"refreshed=1"
        assert workspace.read_dataset(asset["id"])["评分"].tolist() == [93, 78]
        config = downloads.saved_download(DownloadRequest(**request, save_request=True))
        assert config["headers"] == {"X-Sample": "test"} and config["required_headers"] == ["Authorization"]
        assert config["body"] == body and not config["require_body"]


def test_shell_decompress_then_read_csv(download_api):
    url, _ = download_api
    try:
        downloads._bash()
    except ValueError:
        pytest.skip("本机未安装 Bash")
    request = DownloadRequest(url=url, processor="shell", script='set -e\ngzip -dc -- "$1" > "$2"', output_file="groups/data with spaces.csv", encoding="gb18030")
    assert download_frame(request).to_dict("list") == {"评分": [61, 82], "坏": [0, 1]}


@pytest.mark.parametrize(
    "extension,write",
    [
        ("xlsx", "frame.to_excel(sys.argv[2], sheet_name='结果', index=False)"),
        ("parquet", "frame.to_parquet(sys.argv[2], index=False)"),
    ],
)
def test_reads_processed_file_format(download_api, extension, write):
    url, _ = download_api
    script = "import pandas as pd, sys\nframe = pd.read_csv(sys.argv[1], compression='gzip', encoding='gb18030')\n" + write
    request = DownloadRequest(url=url, processor="python", script=script, output_file="result." + extension, sheet="结果")
    assert download_frame(request).to_dict("list") == {"评分": [61, 82], "坏": [0, 1]}


@pytest.mark.parametrize("output", ["orders/NUL.csv", "AUX/data.csv", "total?.csv", "orders./data.csv"])
def test_processing_output_rejects_reserved_windows_names_on_every_platform(output):
    request = downloads.DownloadOptions(processor="python", script="pass", output_file=output)
    with pytest.raises(ValueError, match="相对路径"):
        downloads.processing_output(request)


def test_processing_failure_keeps_workspace_unchanged(download_api, tmp_path, monkeypatch):
    url, state = download_api
    base = dict(url=url, processor="python", script="pass", output_file="result.csv")
    with TestClient(create_app(tmp_path / "ws")) as remote:
        assert remote.post("/api/flow/sources/download", json=base).status_code == 403
        assert not state["requests"]
    with TestClient(create_app(tmp_path / "ws"), client=("127.0.0.1", 1)) as local:
        for changes, message in [({}, "未在指定位置"), ({"script": "raise ValueError('转换错误')"}, "退出码"), ({"output_file": "../other.csv"}, "相对路径"), ({"output_file": "input.bin"}, "冲突")]:
            response = local.post("/api/flow/sources/download", json={**base, **changes})
            assert response.status_code == 400 and message in response.json()["detail"]
        monkeypatch.setattr(downloads, "SCRIPT_TIMEOUT", 0.2)
        response = local.post("/api/flow/sources/download", json={**base, "script": "import time; time.sleep(20)"})
        assert response.status_code == 400 and "超时" in response.json()["detail"]
        assert local.get("/api/datasets").json() == []


def test_download_redirect_does_not_forward_private_headers(monkeypatch):
    import httpx

    received = []

    def handle(request):
        received.append(request)
        if request.url.host == "source.test":
            return httpx.Response(303, headers={"Location": "https://file.test/dataset.csv"})
        return httpx.Response(200, content=b"x\n1\n")

    client_class = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: client_class(transport=httpx.MockTransport(handle), **kw))
    request = DownloadRequest(url="https://source.test/export", method="POST", body="private", headers={"X-Private": "secret"})
    assert download_frame(request)["x"].tolist() == [1]
    last = received[-1]
    assert last.method == "GET" and last.content == b"" and "X-Private" not in last.headers


@pytest.mark.slow
def test_large_download_and_processed_output_are_not_truncated(tmp_path, monkeypatch):
    import httpx

    def blocks():
        yield b"field\n"
        block = (b"x" * 1023 + b"\n") * 1024
        for _ in range(101):
            yield block
        yield b"last\n"

    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=blocks()))
    client_class = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: client_class(transport=transport, **kw))
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    request = DownloadRequest(url="https://source.test/export", processor="python", script="import shutil, sys\nshutil.copyfile(sys.argv[1], sys.argv[2])")
    data = download_frame(request)
    assert len(data) == 101 * 1024 + 1
    assert data["field"].iloc[-1] == "last"
    assert not list(tmp_path.glob("hscredit-download-*"))


def test_unconfigured_source_can_be_previewed_and_blocks_execution(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        asset = client.app.state.workspace.add_dataset(pd.DataFrame({"分数": [1, 2], "坏": [0, 1]}), "训练样本")
        graph = source_graph("pandas_frame", asset, ["分数"], "坏").dict()
        graph["nodes"].append(dict(id="later", op="download_table", title="外部名单", params={}, x=300, y=200))
        payload = dict(dataset_id=asset["id"], dataset_revision=asset["revision"], flow_graph=graph)
        preview = client.post("/api/flow/preview", json=payload)
        assert preview.status_code == 200
        assert "外部名单" in preview.json()["error"] and "配置数据来源" in preview.json()["error"]
        assert preview.json()["code"]
        assert client.post("/api/jobs", json={"kind": "flow", **payload}).status_code == 400


def test_database_node_uses_snapshot_and_optional_direct_query(source, tmp_path, monkeypatch):
    import json

    client, state, body = source
    asset = client.post("/api/datasets/database", json=body).json()
    recipe = {"db_type": "mysql", "sql": body["sql"]}
    script = source_block(client.app.state.workspace, asset, "query_database", ["评分"], "客户编号", recipe)
    assert body["password"] not in script
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    frame = run_source(script)
    assert frame["客户编号"].tolist() == ["0001", "0002"]
    state.rows[:] = [("0003", 800)]
    monkeypatch.setenv("HSCREDIT_FLOW_REFRESH", "1")
    monkeypatch.setenv("HSCREDIT_FLOW_DB_CONNECTION", json.dumps({k: v for k, v in body.items() if k not in {"name", "sql"}}))
    assert run_source(script).to_dict("records") == [{"客户编号": "0003", "评分": 800}]
    assert frame.shape == (2, 2)


def test_pickle_import_requires_dataframe_and_preserves_types(tmp_path, monkeypatch):
    frame = pd.DataFrame({"类别": ["01", "02"], "坏": [1, 0]})
    path = tmp_path / "信用.pkl.gz"
    frame.to_pickle(path)
    with TestClient(create_app(tmp_path / "ws"), client=("127.0.0.1", 12345)) as client:
        url = "/api/flow/sources/pickle"
        files = {"file": (path.name, path.read_bytes())}
        assert client.post(url, files=files).status_code == 400
        obj = io.BytesIO()
        pd.to_pickle(["不是数据表"], obj)
        assert client.post(url, files={"file": ("x.pkl", obj.getvalue())}, data={"trusted": "true"}).status_code == 400
        res = client.post(url, files=files, data={"trusted": "true"})
        assert res.status_code == 200, res.text
        asset = res.json()
        ws = client.app.state.workspace
        script = source_block(ws, asset, "load_pickle", ["类别"], "坏", {"filename": path.name})
        monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
        pd.testing.assert_frame_equal(run_source(script), frame)
        monkeypatch.setenv("HSCREDIT_FLOW_REFRESH", "1")
        monkeypatch.setenv("HSCREDIT_FLOW_FILE", str(path))
        pd.testing.assert_frame_equal(run_source(script), frame)
        with pytest.raises(ValueError, match="版本不同"):
            plan_graph(source_graph("load_pickle", asset, ["类别"], "坏"), set(frame), ("other", 1))


def test_download_and_builtin_frames(tmp_path):
    payload = "城市,标签\n上海,1\n北京,0\n".encode("gb18030")

    class TableHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), TableHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        req = DownloadRequest(url=f"http://127.0.0.1:{server.server_port}/data", format="csv", encoding="gb18030")
        with TestClient(create_app(tmp_path)) as client:
            res = client.post("/api/flow/sources/download", json=req.dict())
            assert res.status_code == 200, res.text
            frame = client.app.state.workspace.read_dataset(res.json()["id"])
            assert frame.to_dict("records") == [{"城市": "上海", "标签": 1}, {"城市": "北京", "标签": 0}]
            built = client.post("/api/flow/sources/builtin/germancredit").json()
            pd.testing.assert_frame_equal(client.app.state.workspace.read_dataset(built["id"]), load_datasets("germancredit"))
        with pytest.raises(ValueError, match="HTTP"):
            download_frame(DownloadRequest(url="file:///no.csv"))
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


@pytest.mark.parametrize("wrapper", [bytes, bytearray, memoryview])
def test_pickle_binary_content_and_compressed_name(wrapper):
    import gzip
    import pickle

    from hscredit.utils.io import load_pickle
    from hscredit.web.flow_sources import pickle_dataframe

    frame = pd.DataFrame({"编号": ["001", "002"], "评分": [510.0, None]})
    payload = pickle.dumps(frame)
    pd.testing.assert_frame_equal(load_pickle(wrapper(payload)), frame)
    pd.testing.assert_frame_equal(load_pickle(wrapper(payload), engine="pickle"), frame)
    pd.testing.assert_frame_equal(pickle_dataframe(wrapper(gzip.compress(payload)), source_name="信用.pkl.gz"), frame)


def test_full_builtin_keeps_order_and_outcomes_out_of_training(tmp_path, monkeypatch):
    from hscredit.utils import datasets
    from hscredit.web.flow import Acquisition

    frame = pd.DataFrame({"放款编码": [1, 2, 3], "用户编码": ["甲", "乙", "丙"], "授信时间": [1, 2, 3], "loan_amt": [900, 750, 800], "DPD": [0, 35, 0], "MOB6": [30, 31, None], "MOB12": [1, 45, 1], "CURRENT_DPD": [0, 0, 1], "全量独有": [5, 2, 3]})

    def loader(columns):
        assert columns is None
        return frame.copy()

    monkeypatch.setattr(datasets, "hscredit_dataset", loader)
    with TestClient(create_app(tmp_path)) as client:
        key = Acquisition(builtin="hscredit_full").builtin
        response = client.post("/api/flow/sources/builtin/" + key)
        assert response.status_code == 200, response.text
        meta = response.json()
        assert meta["default_features"] == ["全量独有"]
        saved = client.app.state.workspace.read_dataset(meta["id"])
        pd.testing.assert_frame_equal(saved[list(frame)], frame)
        assert saved[meta["default_target"]].iloc[:2].tolist() == [0, 1]
        assert pd.isna(saved[meta["default_target"]].iloc[2])
