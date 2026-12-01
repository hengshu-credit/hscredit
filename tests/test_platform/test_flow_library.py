"""检查命名流程的持久化、独立副本和并发更新。"""

from fastapi.testclient import TestClient

from hscredit.web.server import create_app


def test_named_flow_lifecycle(tmp_path):
    identifier = "a" * 32
    url = "/api/flows/" + identifier
    graph = {"version": 2, "direction": "TB", "nodes": [{"id": "a", "op": "field_set", "params": {"fields": ["金额"]}, "x": 145, "y": 90}, {"id": "b", "op": "derive_feature", "params": {}, "x": 145, "y": 210}], "edges": [{"source": "a", "target": "b", "source_port": "out", "target_port": "in"}], "groups": [{"id": "g", "title": "预处理", "children": ["a", "b"], "x": 145, "y": 150, "width": 250, "height": 300}]}
    payload = {"name": " 草稿一 ", "expected_revision": 0, "graph": graph, "hint": {"id": "sample", "revision": 2}}
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/api/flows").json() == []
        first = client.put(url, json=payload).json()
        assert first["name"] == "草稿一" and first["revision"] == 1
        assert client.put(url, json=payload).json() == first
        assert client.put("/api/flows/" + "b" * 32, json=payload).status_code == 409
        second = dict(payload, name="草稿一", expected_revision=1, hint=None)
        assert client.put(url, json=second).json()["revision"] == 2
        assert client.put(url, json=dict(payload, expected_revision=1)).status_code == 409
        assert client.put("/api/flows/" + "b" * 32, json=dict(payload, name="独立副本")).status_code == 200
        assert client.put("/api/flows/" + "c" * 32, json=dict(payload, name=" ")).status_code == 400
    with TestClient(create_app(tmp_path)) as client:
        assert len(client.get("/api/flows").json()) == 2
        reopened = client.get(url).json()
        assert reopened["graph"] == graph and reopened["hint"] is None and reopened["revision"] == 2
        assert client.get("/api/flows/" + "b" * 32).json()["hint"] == payload["hint"]


def test_edited_python_is_saved_as_document_content(tmp_path):
    graph = {"version": 2, "nodes": [], "edges": []}
    url = "/api/flows/" + "e" * 32
    body = {"name": "脚本草稿", "expected_revision": 0, "graph": graph}
    with TestClient(create_app(tmp_path)) as client:
        assert client.put(url, json=body).status_code == 200
        script = "print('已修改')\n"
        assert client.put(url, json=dict(body, expected_revision=1, script_draft=script)).json()["revision"] == 2
        assert client.get(url).json()["script_draft"] == script
        # 旧版客户端更新其他字段时也保留脚本。
        assert client.put(url, json=dict(body, expected_revision=2, name="改名")).status_code == 200
        assert client.get(url).json()["script_draft"] == script
        assert client.put(url, json=dict(body, expected_revision=3, script_draft="")).status_code == 200
        assert client.get(url).json()["script_draft"] == ""
        assert client.put(url, json=dict(body, expected_revision=4, script_draft=None)).status_code == 200
        assert client.get(url).json()["script_draft"] is None
        api = client.get("/api/flow/python-api").json()
        assert {"fields", "group", "labels"} <= set(api["flow"]["field_set"]["params"])
        assert "dataset_version" in api["workspace"] and "read_table" in api["sources"]


def test_library_summary_and_delete_only_selected_revision(tmp_path):
    flow_id, copy_id, job_id = "a" * 32, "b" * 32, "c" * 32
    url = "/api/flows/" + flow_id
    graph = {"nodes": [{"id": "n", "op": "field_set", "x": 0, "y": 0}], "edges": []}
    with TestClient(create_app(tmp_path)) as client:
        workspace = client.app.state.workspace
        from hscredit.web.storage import write_json

        report_folder = workspace.path("jobs", job_id)
        report_folder.mkdir()
        write_json(report_folder / "metadata.json", {"id": job_id, "kind": "flow", "status": "成功", "created_at": "2026-01-01", "artifacts": []})
        payload = {"name": "规则画布", "graph": graph, "expected_revision": 0, "job_id": job_id, "script_draft": "print(1)"}
        client.put(url, json=payload).raise_for_status()
        [row] = client.get("/api/flows").json()
        assert (row["node_count"], row["edge_count"], row["job_id"]) == (1, 0, job_id)
        client.put("/api/flows/" + copy_id, json=dict(payload, name="规则副本", job_id="")).raise_for_status()
        client.put(url, json=dict(payload, name="新名称", expected_revision=1)).raise_for_status()
        assert client.delete(url + "?expected_revision=1").status_code == 409
        assert client.get(url).json()["name"] == "新名称"
        assert client.delete(url + "?expected_revision=2").json() == {"id": flow_id}
        assert client.get(url).status_code == 404
        assert client.put(url, json=dict(payload, expected_revision=2)).status_code == 409
        [remaining] = client.get("/api/flows").json()
        assert remaining["id"] == copy_id and remaining["job_id"] == ""
        assert client.get("/api/flows/" + copy_id).json()["script_draft"] == "print(1)"
        assert client.get("/api/jobs/" + job_id).status_code == 200


def test_library_runs_saved_snapshot_and_links_job(tmp_path):
    import pandas as pd

    app = create_app(tmp_path)
    workspace = app.state.workspace
    table = pd.DataFrame({"年龄": [20, 30, 40]})
    dataset = workspace.add_dataset(table, "客户")
    workspace.replace_dataset(dataset["id"], table.iloc[:2], expected_revision=1, processing={"description": "取前两行"})
    graph = {
        "version": 2,
        "nodes": [
            {"id": "s", "op": "pandas_frame", "params": {"dataset_id": dataset["id"], "revision": 1}, "x": 0, "y": 0},
            {"id": "f", "op": "field_set", "params": {"mode": "keep", "fields": ["年龄"]}, "x": 200, "y": 0},
        ],
        "edges": [{"source": "s", "target": "f"}],
    }
    url = "/api/flows/" + "a" * 32
    client = TestClient(app)
    saved = client.put(url, json={"name": "客户字段", "expected_revision": 0, "graph": graph}).json()
    assert saved["source"] == {"id": dataset["id"], "revision": 1}
    assert saved["created_at"] and (saved["node_count"], saved["edge_count"], saved["group_count"]) == (2, 1, 0)
    response = client.post(url + "/run?expected_revision=1")
    assert response.status_code == 202, response.text
    job = response.json()["job"]
    state = client.get("/api/jobs/" + job["id"] + "/progress").json()
    assert state == {k: job[k] for k in ("id", "status", "progress", "message")}
    assert (job["dataset_id"], job["dataset_revision"]) == (dataset["id"], 1)
    assert job["config"]["flow_graph"]["nodes"][1]["params"] == {"mode": "keep", "fields": ["年龄"]}
    assert client.get(url).json()["job_id"] == job["id"]
    assert client.post(url + "/run?expected_revision=1").status_code == 409
    invalid = dict(graph, edges=[])
    client.put(url, json={"name": "未连线", "expected_revision": 2, "graph": invalid, "job_id": job["id"]}).raise_for_status()
    assert client.post(url + "/run?expected_revision=3").status_code == 400
    assert len(client.get("/api/jobs").json()) == 1
    assert client.get(url).json()["job_id"] == job["id"]
