"""核对画布取数的表内容、版本绑定和来源重读。"""

import io
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hscredit.web import create_app
from hscredit.web.flow import FlowGraph, flow_code, plan_graph
from hscredit.web.flow_sources import DownloadRequest, download_frame, load_datasets
from tests.test_platform.test_database_import import source


def source_graph(op, asset, features, target, recipe=None):
    nodes = [
        (op, {"dataset_id": asset["id"], "revision": asset["revision"], "acquisition": recipe or {}}),
        ("read_source", {"features": features, "target": target}),
        ("split_samples", {}), ("train_model", {}), ("evaluate_report", {}),
    ]
    return FlowGraph(nodes=[dict(id=str(i), op=op, params=p, x=i*200, y=100) for i,(op,p) in enumerate(nodes)],
                     edges=[dict(source=str(i), target=str(i+1)) for i in range(4)])


def source_block(workspace, asset, op, features, target, recipe=None):
    graph = source_graph(op, asset, features, target, recipe)
    steps = plan_graph(graph, set(workspace.read_dataset(asset["id"])), (asset["id"], asset["revision"]))
    return flow_code(steps[:1], workspace.root, asset["id"], asset["revision"])


def run_source(script):
    namespace = {}
    exec(compile(script, "<流程取数回放>", "exec"), namespace)
    return namespace["source_data"]


def test_unconfigured_source_can_be_previewed_and_blocks_execution(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        asset = client.app.state.workspace.add_dataset(pd.DataFrame({"分数":[1,2],"坏":[0,1]}),"训练样本")
        graph = source_graph("pandas_frame",asset,["分数"],"坏").dict()
        graph["nodes"].append(dict(id="later",op="download_table",title="外部名单",params={},x=300,y=200))
        payload = dict(dataset_id=asset["id"],dataset_revision=asset["revision"],flow_graph=graph)
        preview = client.post("/api/flow/preview",json=payload)
        assert preview.status_code == 200
        assert "外部名单" in preview.json()["error"] and "配置数据来源" in preview.json()["error"]
        assert preview.json()["code"]
        assert client.post("/api/jobs",json={"kind":"flow",**payload}).status_code == 400


def test_database_node_uses_snapshot_and_optional_direct_query(source, tmp_path, monkeypatch):
    import json
    client, state, body = source
    asset = client.post("/api/datasets/database", json=body).json()
    recipe = {"db_type":"mysql", "sql":body["sql"]}
    script = source_block(client.app.state.workspace,asset,"query_database",["评分"],"客户编号",recipe)
    assert body["password"] not in script
    monkeypatch.setattr("tempfile.tempdir",str(tmp_path))
    frame = run_source(script)
    assert frame["客户编号"].tolist() == ["0001","0002"]
    state.rows[:] = [("0003", 800)]
    monkeypatch.setenv("HSCREDIT_FLOW_REFRESH","1")
    monkeypatch.setenv("HSCREDIT_FLOW_DB_CONNECTION",json.dumps({k:v for k,v in body.items() if k not in {"name","sql"}}))
    assert run_source(script).to_dict("records") == [{"客户编号":"0003","评分":800}]
    assert frame.shape == (2,2)


def test_pickle_import_requires_dataframe_and_preserves_types(tmp_path, monkeypatch):
    frame = pd.DataFrame({"类别":["01","02"],"坏":[1,0]})
    path = tmp_path/"信用.pkl.gz"
    frame.to_pickle(path)
    with TestClient(create_app(tmp_path/"ws"),client=("127.0.0.1",12345)) as client:
        url="/api/flow/sources/pickle"
        files={"file":(path.name,path.read_bytes())}
        assert client.post(url,files=files).status_code==400
        obj=io.BytesIO()
        pd.to_pickle(["不是数据表"],obj)
        assert client.post(url,files={"file":("x.pkl",obj.getvalue())},data={"trusted":"true"}).status_code==400
        res=client.post(url,files=files,data={"trusted":"true"})
        assert res.status_code==200,res.text
        asset=res.json()
        ws=client.app.state.workspace
        script=source_block(ws,asset,"load_pickle",["类别"],"坏",{"filename":path.name})
        monkeypatch.setattr("tempfile.tempdir",str(tmp_path))
        pd.testing.assert_frame_equal(run_source(script),frame)
        monkeypatch.setenv("HSCREDIT_FLOW_REFRESH","1")
        monkeypatch.setenv("HSCREDIT_FLOW_FILE",str(path))
        pd.testing.assert_frame_equal(run_source(script),frame)
        with pytest.raises(ValueError,match="版本不同"):
            plan_graph(source_graph("load_pickle",asset,["类别"],"坏"),set(frame),("other",1))


def test_download_and_builtin_frames(tmp_path):
    payload="城市,标签\n上海,1\n北京,0\n".encode("gb18030")
    class TableHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(payload)

    server=ThreadingHTTPServer(("127.0.0.1",0),TableHandler)
    thread=threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    try:
        req=DownloadRequest(url=f"http://127.0.0.1:{server.server_port}/data",format="csv",encoding="gb18030")
        with TestClient(create_app(tmp_path)) as client:
            res=client.post("/api/flow/sources/download",json=req.dict())
            assert res.status_code==200,res.text
            frame=client.app.state.workspace.read_dataset(res.json()["id"])
            assert frame.to_dict("records")==[{"城市":"上海","标签":1},{"城市":"北京","标签":0}]
            built=client.post("/api/flow/sources/builtin/germancredit").json()
            pd.testing.assert_frame_equal(client.app.state.workspace.read_dataset(built["id"]),load_datasets("germancredit"))
        with pytest.raises(ValueError,match="HTTP"):
            download_frame(DownloadRequest(url="file:///no.csv"))
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
