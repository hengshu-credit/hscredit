"""检查命名流程的持久化、独立副本和并发更新。"""

from fastapi.testclient import TestClient

from hscredit.web.server import create_app


def test_named_flow_lifecycle(tmp_path):
    identifier="a"*32
    url="/api/flows/"+identifier
    graph={"version":2,"direction":"TB","nodes":[{"id":"a","op":"field_set","params":{"fields":["金额"]},"x":145,"y":90},
            {"id":"b","op":"derive_feature","params":{},"x":145,"y":210}],
           "edges":[{"source":"a","target":"b","source_port":"out","target_port":"in"}],
           "groups":[{"id":"g","title":"预处理","children":["a","b"],"x":145,"y":150,"width":250,"height":300}]}
    payload={"name":" 草稿一 ","expected_revision":0,"graph":graph,"hint":{"id":"sample","revision":2}}
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/api/flows").json()==[]
        first=client.put(url,json=payload).json()
        assert first["name"]=="草稿一" and first["revision"]==1
        assert client.put(url,json=payload).json()==first
        assert client.put("/api/flows/"+"b"*32,json=payload).status_code==409
        second=dict(payload,name="草稿一",expected_revision=1,hint=None)
        assert client.put(url,json=second).json()["revision"]==2
        assert client.put(url,json=dict(payload,expected_revision=1)).status_code==409
        assert client.put("/api/flows/"+"b"*32,json=dict(payload,name="独立副本")).status_code==200
        assert client.put("/api/flows/"+"c"*32,json=dict(payload,name=" ")).status_code==400
    with TestClient(create_app(tmp_path)) as client:
        assert len(client.get("/api/flows").json())==2
        reopened=client.get(url).json()
        assert reopened["graph"]==graph and reopened["hint"] is None and reopened["revision"]==2
        assert client.get("/api/flows/"+"b"*32).json()["hint"]==payload["hint"]

def test_edited_python_is_saved_as_document_content(tmp_path):
    graph={"version":2,"nodes":[],"edges":[]}
    url="/api/flows/"+"e"*32
    body={"name":"脚本草稿","expected_revision":0,"graph":graph}
    with TestClient(create_app(tmp_path)) as client:
        assert client.put(url,json=body).status_code==200
        script="print('已修改')\n"
        assert client.put(url,json=dict(body,expected_revision=1,script_draft=script)).json()["revision"]==2
        assert client.get(url).json()["script_draft"]==script
        # 旧版客户端更新其他字段时也保留脚本。
        assert client.put(url,json=dict(body,expected_revision=2,name="改名")).status_code==200
        assert client.get(url).json()["script_draft"]==script
        assert client.put(url,json=dict(body,expected_revision=3,script_draft="")).status_code==200
        assert client.get(url).json()["script_draft"]==""
        assert client.put(url,json=dict(body,expected_revision=4,script_draft=None)).status_code==200
        assert client.get(url).json()["script_draft"] is None
        api=client.get("/api/flow/python-api").json()
        assert {"fields","group","labels"}<=set(api["flow"]["field_set"]["params"])
        assert "dataset_version" in api["workspace"] and "read_table" in api["sources"]
