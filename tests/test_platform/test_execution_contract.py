"""跨业务入口验证标签绑定、样本隔离、按列读取及制品往返。"""

import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hscredit.web import create_app
from tests.test_platform.service_client import service_token


@pytest.fixture
def env(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        ws = client.app.state.workspace
        frame = pd.DataFrame({"金额": np.arange(40), "逾期": [0, 10] * 20, "备注": ["测试"] * 40})
        a, b = [ws.add_dataset(rows, name)["id"] for rows, name in [(frame[:20], "开发"), (frame[20:], "评估")]]
        yield client, ws, dict(kind="model", workflow=True, models=["logistic"], dataset_id=a, features=["金额"], tag="逾期", dpd=7, operator=">", test_dataset={"id": b})


def test_external_vectors_do_not_rebind(env):
    client, _, cfg = env
    for key in ("tag", "dpd", "operator"):
        del cfg[key]
    r = client.post("/api/jobs", json=dict(cfg, target={"坏": [0, 1] * 10}))
    assert r.status_code == 400 and "向量" in r.text
    assert not client.get("/api/jobs").json()


def test_overlap_and_projection(env, monkeypatch):
    client, ws, cfg = env
    a = cfg["dataset_id"]
    copied = ws.copy_dataset(a, 1)
    for duplicate in [copied, ws.add_dataset(ws.read_dataset(a), "再次导入")]:
        response = client.post("/api/jobs", json=dict(cfg, test_dataset={"id": duplicate["id"]}))
        assert response.status_code == 400 and "重叠" in response.text
    reads = []
    read = ws.read_dataset

    def observed(*args, **kwargs):
        reads.append(kwargs.get("columns"))
        return read(*args, **kwargs)

    monkeypatch.setattr(ws, "read_dataset", observed)
    monkeypatch.setattr(client.app.state.jobs, "enqueue", lambda _: None)
    response = client.post("/api/jobs", json=dict(cfg, features=[]))
    assert response.status_code == 202, response.text
    assert response.json()["config"]["features"] == ["金额", "备注"]
    assert all(cols is not None and "备注" not in cols for cols in reads)
    response = client.post("/api/jobs", json=dict(cfg, features=["金额", "逾期"], include_target_features=True))
    assert response.status_code == 202, response.text
    reads.clear()
    assert client.post(f"/api/datasets/{a}/preview?page_size=2", json={}).json()["total"] == 20
    assert not reads


def test_rules_document_and_upload(env):
    from hscredit.web.deployment import export_model, rules_document
    from sklearn.linear_model import LogisticRegression

    client, ws, cfg = env
    doc = rules_document([{"name": "甲", "expression": "金额 > 5"}, {"name": "乙", "expression": "金额 < 10"}], "and", "与")
    sv = client.post("/api/services", json=doc).json()

    def predict(s, rows):
        return client.post(s["endpoint"], headers={"Authorization": "Bearer " + service_token(client, s)}, json={"records": rows}).json()["data"]["predictions"]

    assert [row["prediction"] for row in predict(sv, [{"金额": 7}, {"金额": 11}])] == [1, 0]
    data = ws.read_dataset(cfg["dataset_id"])
    uri = "/api/datasets/" + cfg["dataset_id"] + "/processing/"
    parsed = client.post(uri + "parse", json={"text": "金额 / 10", "expected_revision": 1}).json()
    assert client.post(uri + "apply", json={"expected_revision": 1, "rules": [{"mode": "replace", "target": "金额", "expression": parsed["expression"]}]}).status_code == 200
    transformed = ws.read_dataset(cfg["dataset_id"])[["金额"]]
    model = LogisticRegression().fit(transformed, data["逾期"].gt(7).astype(int))
    out = io.BytesIO()
    export_model(model, out, transformed, threshold=0.1)
    uploaded = client.post("/api/services/upload", data={"trusted": "true", "name": "测试"}, files={"file": ("a.joblib", out.getvalue())})
    assert uploaded.status_code == 201, uploaded.text
    service = uploaded.json()
    assert service["threshold"] == 0.1 and service["features"] == ["金额"]
    preds = predict(service, data[["金额"]].to_dict("records"))
    np.testing.assert_allclose([r["probabilities"] for r in preds], model.predict_proba(transformed))
    assert all(row["prediction"] == 1 for row in preds)


def test_submission_checks_keys_and_nested_row_positions(env, monkeypatch):
    client, ws, cfg = env
    parent = cfg["dataset_id"]
    key = dict(cfg, sample_key="备注")
    response = client.post("/api/jobs", json=key)
    assert response.status_code == 400 and "重叠" in response.text
    split = {"expected_revision": 1, "method": "random", "stratify": "逾期", "parts": [{"name": "甲", "ratio": 0.5}, {"name": "乙", "ratio": 0.5}]}
    children = client.post(f"/api/datasets/{parent}/split/apply", json=split).json()["datasets"]
    first, second = [c["id"] for c in children]
    monkeypatch.setattr(client.app.state.jobs, "enqueue", lambda _: None)
    for source, test, status in [(parent, first, 400), (first, parent, 400), (first, second, 202)]:
        res = client.post("/api/jobs", json=dict(cfg, dataset_id=source, test_dataset={"id": test}))
        assert res.status_code == status, res.text


def test_model_and_flow_use_shared_contracts(env):
    from hscredit.web.flow import FlowGraph, plan_graph
    from hscredit.web import flow_operators as ops
    from hscredit.web.flow_fields import candidate_fields
    from hscredit.web.server import JobRequest

    client, ws, cfg = env
    fields = client.get("/api/catalog").json()["parameters"]["fields"]
    request = JobRequest(**cfg)
    assert fields["threshold"]["default"] == request.threshold
    assert fields["features"]["limit"] == 200
    a = cfg["dataset_id"]
    frame = ws.read_flow_frame(a, 1)
    labeled = ops.label_definition(frame, overdue=["逾期"], dpds=[7])
    assert "逾期" not in candidate_fields(labeled)
    selected = ops.field_set(labeled, mode="keep", fields=["逾期", "金额"])
    assert "逾期" in candidate_fields(selected)
    assert client.post("/api/strategy-preview", json=dict(cfg, kind="strategy", features=["逾期"], include_target_features=True)).status_code == 200
    with pytest.raises(ValueError, match="重叠"):
        ops.train_model(selected, selected.copy())
    graph = FlowGraph(version=2, nodes=[dict(id="s", op="pandas_frame", params={"dataset_id": a}, x=0, y=0), dict(id="f", op="field_set", params={"mode": "keep", "fields": ["金额"]}, x=0, y=0)], edges=[dict(source="s", target="f")])
    assert plan_graph(graph, set(frame), workspace=ws)[0][1]["projection"] == ["金额"]


def test_chained_processing_survives_copy_and_restore(env):
    from hscredit.web.deployment import input_recipe, prepare_inputs

    client, ws, cfg = env
    a = cfg["dataset_id"]
    url = "/api/datasets/" + a + "/processing/"
    for rev, (mode, name, text) in enumerate([("add", "千元", "金额 / 1000"), ("replace", "千元", "千元 + 3"), ("add", "其他", "逾期 + 2")], 1):
        parse = client.post(url + "parse", json={"expected_revision": rev, "text": text}).json()
        res = client.post(url + "apply", json={"expected_revision": rev, "rules": [dict(mode=mode, target=name, expression=parse["expression"])]})
        assert res.status_code == 200, res.text
    copied = ws.copy_dataset(a, 4)
    recipe = input_recipe(ws.read_dataset(copied["id"]), ["千元"])
    assert recipe["fields"] == ["金额"]
    assert prepare_inputs(recipe, [{"金额": 5000}]).iloc[0, 0] == 8
    assert client.post(url + "restore", json={"expected_revision": 4, "revision": 2}).status_code == 200
    recipe = input_recipe(ws.read_dataset(a), ["千元"])
    assert prepare_inputs(recipe, [{"金额": 5000}]).iloc[0, 0] == 5


def test_portable_rules_keep_processing_and_logic(env):
    from hscredit.web.deployment import rules_document
    from hscredit.web.flow_operators import derive_feature

    client, ws, cfg = env
    frame = derive_feature(ws.read_dataset(cfg["dataset_id"]), field_name="千元", expression="金额 / 1000")
    doc = rules_document([dict(name="下限", expression="千元 > 1"), dict(name="上限", expression="千元 < 5")], "and", "双边", frame=frame)
    sv = client.post("/api/services", json=doc).json()
    assert sv["features"] == ["金额"]
    resp = client.post(sv["endpoint"], headers={"Authorization": "Bearer " + service_token(client, sv)}, json={"records": [{"金额": 500}, {"金额": 2500}, {"金额": 5500}]})
    assert [r["prediction"] for r in resp.json()["data"]["predictions"]] == [0, 1, 0]


def test_snapshot_aggregate_is_independent_of_request_size(env):
    from hscredit.web.deployment import input_recipe, prepare_inputs
    from hscredit.web.flow_operators import derive_feature

    _, ws, cfg = env
    frame = derive_feature(ws.read_dataset(cfg["dataset_id"]), field_name="偏差", expression="金额 - mean(金额)")
    recipe = input_recipe(frame, ["偏差"])
    for records in [[{"金额": 10}], [{"金额": 10}, {"金额": 1000}]]:
        assert prepare_inputs(recipe, records).iloc[0, 0] == pytest.approx(0.5)


def test_grouped_holdout_and_threshold_reupload(env):
    from hscredit.web.server import JobRequest
    from hscredit.web.experiments import experiment
    from hscredit.web.storage import now, write_json

    client, ws, _ = env
    rng = np.random.default_rng(41)
    df = pd.DataFrame({"客户": np.repeat(np.arange(100), 4), "评分": rng.standard_normal(400), "标签": np.tile([0, 1], 200)})
    source = ws.add_dataset(df, "分组训练")
    cfg = JobRequest(kind="model", workflow=True, models=["logistic"], cv=2, dataset_id=source["id"], dataset_revision=1, features=["评分"], sample_key="客户", target="标签", threshold=0.2).dict()
    job_id = "b" * 32
    folder = ws.path("jobs", job_id)
    folder.mkdir()
    result = experiment(ws, cfg, folder, lambda *_: None)
    preds = pd.read_csv(folder / "predictions_logistic.csv")
    held = df.loc[preds["原始行号"]]
    assert not set(held["客户"]) & set(df.drop(held.index)["客户"])
    write_json(folder / "metadata.json", dict(id=job_id, kind="model", config=cfg, status="成功", dataset_id=source["id"], dataset_revision=1, created_at=now(), artifacts=result["artifacts"]))
    direct = client.post("/api/services", json=dict(source_job=job_id, name="任务模型")).json()
    uploaded = client.post("/api/services/upload", data={"name": "重传", "trusted": "true"}, files={"file": ("model.joblib", (folder / "model.joblib").read_bytes())}).json()
    for s in [direct, uploaded]:
        assert s["threshold"] == 0.2
        r = client.post(s["endpoint"], headers={"Authorization": "Bearer " + service_token(client, s)}, json={"records": held[["评分"]].to_dict("records")})
        rows = r.json()["data"]["predictions"]
        np.testing.assert_array_equal([v["prediction"] for v in rows], preds["预测标签"])
        np.testing.assert_allclose([v["probabilities"][1] for v in rows], preds["坏样本概率"])


def test_workbench_wide_training_keeps_all_candidates_and_isolates_holdout(env, monkeypatch, tmp_path):
    from hscredit.web.experiments import experiment
    from hscredit.web.analysis import training_partition
    from hscredit.core.selectors import IVSelector
    from hscredit.web.parameters import binning_params

    client, ws, _ = env
    rng = np.random.default_rng(13)
    names = ["target", *[f"信用{i}" for i in range(201)]]
    data = pd.DataFrame(rng.normal(size=(200, len(names))), columns=names)
    data["标签"] = np.arange(len(data)) % 2
    data["客户"] = np.arange(len(data)) // 2
    data["target"] = data["标签"] + rng.normal(size=len(data)) * 0.4
    source = ws.add_dataset(data, "宽表", defaults={"default_features": names})
    params = dict(kind="model", workflow=True, models=["logistic"], dataset_id=source["id"], target="标签", sample_key="客户", selector="iv_batch", selector_threshold=0.8)
    monkeypatch.setattr(client.app.state.jobs, "enqueue", lambda _: None)
    assert client.post("/api/jobs", json=dict(params, cv=3)).status_code == 400
    submitted = client.post("/api/jobs", json=params)
    assert submitted.status_code == 202, submitted.text
    config = submitted.json()["config"]
    assert config["features"] == names
    train, test = training_partition(data, "标签", config)
    assert not set(data.loc[train, "客户"]) & set(data.loc[test, "客户"])
    expected = IVSelector(threshold=0.8, target=None, bin_params={**binning_params(config), "target": None}, n_jobs=1).fit(data.loc[train, names], data.loc[train, "标签"])
    seen = []

    def check_train(frame, effective, *args, **kwargs):
        seen.extend(effective["features"])
        assert set(frame) == set(seen) | {"标签", "客户"}
        return {"tables": {}, "artifacts": [], "note": ""}

    monkeypatch.setattr("hscredit.web.experiments.train", check_train)
    result = experiment(ws, config, tmp_path, lambda *_: None)
    assert "target" in seen and seen == expected.selected_features_
    detail = pd.DataFrame(result["tables"]["训练集分批 IV 预筛"])
    assert detail["特征名"].tolist() == names
    np.testing.assert_allclose(detail["IV"], expected.scores_.reindex(names), atol=1e-9)
    assert (detail["训练样本数"] == len(train)).all()
    assert (tmp_path / "selection.xlsx").exists()
