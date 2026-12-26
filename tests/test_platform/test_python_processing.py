"""校验本机 Python 数据加工、保存预览快照和数据集版本隔离。"""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hscredit.web import create_app
from hscredit.web.storage import Workspace


@pytest.fixture
def local(tmp_path):
    with TestClient(create_app(tmp_path), client=("127.0.0.1", 12345)) as client:
        ws = client.app.state.workspace
        source = ws.add_dataset(pd.DataFrame({"序号": range(60), "客户": [i // 2 for i in range(60)]}), "明细")
        yield client, ws, source


def endpoint(source):
    return f"/api/datasets/{source['id']}/processing/python/"


def script(code, name="clean", revision=1):
    return {"expected_revision": revision, "function_name": name, "code": code, "trusted": True}


def test_full_data_preview_saves_exact_result_and_can_restore(local):
    client, ws, source = local
    url = endpoint(source)
    code = """import pandas as pd
import uuid
def helper(df):
    return df.drop_duplicates('客户', keep='last')

def 清洗(data: pd.DataFrame) -> pd.DataFrame:
    data['批号'] = uuid.uuid4().hex
    return helper(data).sort_values('序号', ascending=False)
"""
    response = client.post(url + "preview", json=script(code, "清洗"))
    assert response.status_code == 200, response.text
    preview = response.json()
    assert preview["rows"] == 30 and len(preview["after"]) == 20 and preview["after"][0]["序号"] == 59
    assert "批号" not in preview["before"][0] and len(ws.list("datasets")) == 1
    save = {"expected_revision": 1, "preview_id": preview["preview_id"], "save_as": False}
    result = client.post(url + "apply", json=save)
    assert result.status_code == 200, result.text
    meta = result.json()
    assert meta["revision"] == 2 and meta["processing"]["function_name"] == "清洗"
    assert code not in result.text and "清洗" in meta["history"][-1]["description"]
    frame = Workspace(ws.root).read_dataset(source["id"])
    assert frame["批号"].eq(preview["after"][0]["批号"]).all()
    assert frame["序号"].tolist() == list(range(59, 0, -2))
    assert client.post(url + "apply", json=save).status_code == 409
    restored = client.post(f"/api/datasets/{source['id']}/processing/restore", json={"expected_revision": 2, "revision": 1})
    assert restored.status_code == 200 and restored.json()["revision"] == 3
    pd.testing.assert_frame_equal(ws.read_dataset(source["id"]), ws.read_dataset(source["id"], 1))


def test_subset_copy_revision_and_preview_binding(local):
    client, ws, source = local
    parts = [{"name": "开发", "ratio": 0.7}, {"name": "验证", "ratio": 0.3}]
    subset = client.post(f"/api/datasets/{source['id']}/split/apply", json={"expected_revision": 1, "parts": parts}).json()["datasets"][0]
    url = endpoint(subset)
    preview = client.post(url + "preview", json=script("def clean(df):\n    return df.iloc[:5].copy()")).json()
    save = {"expected_revision": 1, "preview_id": preview["preview_id"], "name": "抽样"}
    assert client.post(endpoint(source) + "apply", json=save).status_code == 409
    assert client.post(url + "apply", json={**save, "save_as": False}).status_code == 409
    copied = client.post(url + "apply", json=save)
    assert copied.status_code == 200, copied.text
    assert copied.json()["id"] != subset["id"] and copied.json()["rows"] == 5
    pd.testing.assert_frame_equal(ws.read_dataset(copied.json()["id"]), ws.read_dataset(subset["id"]).head())
    assert client.post(url + "apply", json=save).status_code == 409
    assert client.post(url + "preview", json=script("def clean(df): return df", revision=2)).status_code == 409


@pytest.mark.parametrize(
    "code,fragment",
    [
        ("def other(df): return df", "clean"),
        ("def clean(df, extra): return df", "参数"),
        ("def clean(df)\n    return df", "第 1 行"),
        ("def clean(df):\n    raise RuntimeError('缺少订单')", "第 2 行"),
        ("def clean(df): return df.iloc[:,0]", "DataFrame"),
        ("def clean(df): return df.iloc[:0]", "非空"),
        ("def clean(df):\n    df.columns=['列','列']\n    return df", "唯一"),
    ],
)
def test_invalid_scripts_do_not_publish(local, code, fragment):
    client, ws, source = local
    response = client.post(endpoint(source) + "preview", json=script(code))
    assert response.status_code == 400 and fragment in response.json()["detail"], response.text
    assert ws.list("datasets") == [source]


def test_script_error_survives_native_shutdown_diagnostic():
    from hscredit.web.python_processing import run_script

    code = """def clean(df):
    import atexit, sys
    atexit.register(print, 'terminate called without an active exception', file=sys.stderr)
    raise RuntimeError('缺少订单\\n请检查输入')
"""
    with pytest.raises(ValueError, match="第 4 行.*RuntimeError.*缺少订单 请检查输入"):
        run_script(pd.DataFrame({"订单": [1]}), code, "clean")


def test_python_requires_local_trusted_request_and_times_out(local, monkeypatch):
    from hscredit.web import python_processing

    client, ws, source = local
    url = endpoint(source) + "preview"
    config = script("def clean(df):\n    import time\n    time.sleep(10)\n    return df")
    assert client.post(url, json={**config, "trusted": False}).status_code == 403
    assert client.post(url, json=config, headers={"Origin": "https://example.org"}).status_code == 403
    assert TestClient(client.app, client=("192.0.2.1", 12)).post(url, json=config).status_code == 403
    monkeypatch.setattr(python_processing, "SCRIPT_TIMEOUT", 0.2)
    result = client.post(url, json=config)
    assert result.status_code == 400 and "超时" in result.text
    assert ws.list("datasets") == [source]


def test_script_output_is_materialized_and_restore_keeps_original_fx(local):
    client, ws, source = local
    url = endpoint(source)
    rule = {"mode": "add", "target": "标记", "expression": {"kind": "LITERAL", "value_type": "NUMBER", "value": 1}}
    fx = client.post(f"/api/datasets/{source['id']}/processing/apply", json={"expected_revision": 1, "rules": [rule]}).json()
    assert fx["inference_steps"]
    config = script("def clean(df): return df.groupby('客户',as_index=False)['标记'].sum()", revision=2)
    preview = client.post(url + "preview", json=config).json()
    assert preview["removed"] == ["序号"] and preview["rows"] == 30
    save = {"preview_id": preview["preview_id"], "expected_revision": 2, "save_as": False}
    meta = client.post(url + "apply", json=save).json()
    assert "inference_steps" not in meta and "input_types" not in meta
    assert ws.read_dataset(source["id"])["标记"].eq(2).all()
    restored = client.post(f"/api/datasets/{source['id']}/processing/restore", json={"expected_revision": 3, "revision": 2}).json()
    assert restored["inference_steps"] == fx["inference_steps"]
    assert restored["row_origin"] == fx["row_origin"]


def test_preview_expiration_and_stale_save_do_not_publish(local, monkeypatch):
    from hscredit.web import python_processing

    client, ws, source = local
    url = endpoint(source)
    assert client.get("/api/catalog").json()["processing"]["python"] is True
    assert client.post(url + "preview", json=script("def clean(df): return df", "clean(df)")).status_code == 400
    preview = client.post(url + "preview", json=script("def clean(df): return df")).json()
    save = {"preview_id": preview["preview_id"], "expected_revision": 1, "name": "新数据"}
    with monkeypatch.context() as patch:
        patch.setattr(python_processing, "PREVIEW_TTL", 0)
        assert client.post(url + "apply", json=save).status_code == 409
    save["preview_id"] = client.post(url + "preview", json=script("def clean(df): return df")).json()["preview_id"]
    ws.replace_dataset(source["id"], ws.read_dataset(source["id"]), expected_revision=1, processing={"description": "变更版本"})
    assert client.post(url + "apply", json=save).status_code == 409
    assert len(ws.list("datasets")) == 1


def test_shared_listener_rejects_even_loopback_python(tmp_path):
    token = "this-is-a-test-token"
    with TestClient(create_app(tmp_path, token=token, local_only=False), client=("127.0.0.1", 12345), headers={"Authorization": "Bearer " + token}) as client:
        assert not client.get("/api/catalog").json()["processing"]["python"]
        url = endpoint({"id": "1" * 32})
        assert client.post(url + "preview", json=script("def clean(df): return df")).status_code == 403
        assert client.post(url + "apply", json={"expected_revision": 1, "preview_id": "2" * 32}).status_code == 403
