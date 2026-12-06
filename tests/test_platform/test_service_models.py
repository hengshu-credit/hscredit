"""验证同一任务的多个部署单独绑定制品、输入、方法及调用记录。"""

import hashlib
import json

import cloudpickle
import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.base import BaseEstimator
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tests.test_platform.service_client import service_token

from hscredit.web import create_app
from hscredit.web.serving import predict_records
from hscredit.web.storage import now, write_json


def _upload(client, content, **options):
    return client.post("/api/services/upload", data={"name": "预测验收", "trusted": "true", **options}, files={"file": ("model.pkl", content)})


def test_python_artifact_digest_and_online_predictions_match(tmp_path, monkeypatch):
    from hscredit import LogisticRegression as CreditLR
    from hscredit.web import serving

    X = pd.DataFrame({"特征": [-3, -2, -1, 1, 2, 3]})
    model = CreditLR(calculate_stats=False).fit(X, [0, 1, 0, 1, 0, 1])
    path = tmp_path / "已验证的制品.pkl"
    model.save_artifact(path)
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    with TestClient(create_app(tmp_path)) as client:
        with monkeypatch.context() as patch:
            patch.setattr(serving.joblib, "load", lambda *_: pytest.fail("摘要不匹配时不能加载模型"))
            rejected = _upload(client, content, expected_sha256="0" * 64)
            assert rejected.status_code == 400 and "SHA-256" in rejected.json()["detail"]
        assert client.get("/api/services").json() == []
        response = _upload(client, content, expected_sha256=digest.upper())
        assert response.status_code == 201, response.text
        service = response.json()
        assert service["artifact_sha256"] == client.get(f"/api/services/{service['id']}/schema").json()["x-artifact-sha256"] == digest
        assert (client.app.state.workspace.path("services", service["id"]) / "model.joblib").read_bytes() == content
        auth = {"Authorization": "Bearer " + service_token(client, service)}
        actual = client.post(service["endpoint"], headers=auth, params={"method": "predict_proba"}, json={"records": X.to_dict("records")})
        np.testing.assert_allclose([row["probabilities"] for row in actual.json()["data"]["predictions"]], model.predict_proba(X))


class _ProbabilityFixture:
    classes_ = np.array([0, 1])

    def __init__(self, row):
        self.row = row

    def predict_proba(self, X):
        return np.tile(self.row, (len(X), 1))


@pytest.mark.parametrize("bad_row", [[-0.2, 1.2], [0.4, 0.4], [0.1, np.nan]])
def test_invalid_probabilities_have_the_same_contract_in_http_and_python(tmp_path, bad_row):
    from hscredit.core.models._contracts import positive_probability

    with pytest.raises(ValueError):
        positive_probability([bad_row], [0, 1])
    with TestClient(create_app(tmp_path)) as client:
        response = _upload(client, cloudpickle.dumps(_ProbabilityFixture(bad_row)))
        assert response.status_code == 201, response.text
        service = response.json()
        auth = {"Authorization": "Bearer " + service_token(client, service)}
        response = client.post(service["endpoint"], headers=auth, json={"records": [{"x": 1}]})
        assert response.status_code == 422
        assert response.json()["code"] == "202001" and not response.json()["success"]


def test_categorical_lightgbm_upload_replays_python_predictions_after_restart(tmp_path):
    pytest.importorskip("lightgbm")
    from hscredit import LightGBM

    dtype = pd.CategoricalDtype(["丙", "乙", "甲"], ordered=False)
    frame = pd.DataFrame({"渠道": pd.Categorical(["甲", "丙", "乙"] * 30, dtype=dtype), "数值": np.tile(np.arange(5), 18)})
    model = LightGBM(n_estimators=3, n_jobs=1, validation_fraction=0, early_stopping_rounds=None).fit(frame, np.tile([0, 1, 0], 30))
    sample = frame.iloc[[1, 2, 0]].copy()
    sample.iloc[-1, 0] = None
    expected = model.predict_proba(sample)
    path = tmp_path / "模型.pkl"
    model.save_inference(path)
    with TestClient(create_app(tmp_path)) as client:
        response = _upload(client, path.read_bytes())
        assert response.status_code == 201, response.text
        service = response.json()
    with TestClient(create_app(tmp_path)) as client:
        auth = {"Authorization": "Bearer " + service_token(client, service)}
        records = json.loads(sample.iloc[:, ::-1].to_json(orient="records"))
        response = client.post(service["endpoint"], params={"method": "predict_proba"}, headers=auth, json={"records": records})
        assert response.status_code == 200, response.text
        np.testing.assert_allclose([row["probabilities"] for row in response.json()["data"]["predictions"]], expected)
        invalid = client.post(service["endpoint"], headers=auth, json={"records": [{"渠道": "未知渠道", "数值": 1}]})
        assert invalid.status_code == 400 and "渠道" in invalid.json()["detail"]


def test_graph_artifact_rejected_before_table_service_publication(tmp_path):
    pytest.importorskip("torch_geometric")
    from hscredit import GraphData, GraphSAGE

    graph = GraphData(np.eye(4, dtype=np.float32), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
    model = GraphSAGE(max_epochs=1, hidden_dim=4, device="cpu", validation_fraction=0).fit(graph)
    path = tmp_path / "graph.pkl"
    model.save(path)
    with TestClient(create_app(tmp_path), raise_server_exceptions=False) as client:
        response = _upload(client, path.read_bytes())
        assert response.status_code == 400 and "图模型" in response.json()["detail"]
        assert client.get("/api/services").json() == []


def test_table_pipeline_restores_wire_types_at_its_input_only(tmp_path):
    from hscredit.core.models._contracts import FeatureSchema

    dtype = pd.CategoricalDtype(["乙", "甲"], ordered=True)
    train = pd.DataFrame({"机构": pd.Categorical(["甲", "乙"], dtype=dtype), "编号": pd.array([2**53 + 1, None], dtype="Int64"), "时间": pd.date_range("2026-12-01", periods=2, tz="Asia/Shanghai")})

    class TypedPredictor(BaseEstimator):
        def fit(self, X, y=None):
            self.feature_schema_ = FeatureSchema.from_data(X)
            return self

        def predict(self, frame):
            return frame["机构"].cat.codes + frame["编号"].fillna(0).mod(2) + frame["时间"].dt.hour

    predictor = Pipeline([("predictor", TypedPredictor())]).fit(train)
    records = [{"时间": "2026-11-30T16:00:00Z", "机构": "甲", "编号": 2**53 + 1}, {"时间": "2026-12-02T00:00:00+08:00", "机构": "乙", "编号": None}]
    with TestClient(create_app(tmp_path)) as client:
        uploaded = _upload(client, cloudpickle.dumps(predictor))
        assert uploaded.status_code == 201, uploaded.text
        service = uploaded.json()
        auth = {"Authorization": "Bearer " + service_token(client, service)}
        response = client.post(service["endpoint"], headers=auth, json={"records": records})
        assert response.status_code == 200, response.text
        assert [row["prediction"] for row in response.json()["data"]["predictions"]] == predictor.predict(train).tolist() == [2, 0]
        invalid = client.post(service["endpoint"], headers=auth, json={"records": [{**records[0], "编号": 1.5}]})
        assert invalid.status_code == 400 and "编号" in invalid.json()["detail"]


def test_multi_artifact_deployments_and_method_specific_outputs(tmp_path):
    data = pd.DataFrame({"甲": [-2.0, -1.0, 1.0, 2.0], "乙": [10.0, 20.0, 30.0, 40.0]})
    classifier = LogisticRegression().fit(data[["甲"]], [0, 0, 1, 1])
    regressor = LinearRegression().fit(data[["乙"]], [2.0, 4.0, 6.0, 8.0])
    with TestClient(create_app(tmp_path)) as client:
        workspace = client.app.state.workspace
        asset = workspace.add_dataset(data, "模型样本")
        job_id = "a" * 32
        directory = workspace.path("jobs", job_id)
        directory.mkdir()
        files = ["model_logistic.joblib", "model_linear.joblib"]
        for file, model in zip(files, (classifier, regressor)):
            joblib.dump(model, directory / file)
        write_json(directory / "metadata.json", {"id": job_id, "kind": "model", "status": "成功", "artifacts": files, "created_at": now(), "dataset_id": asset["id"], "dataset_revision": 1, "config": {"features": list(data), "threshold": 0.8}})
        services = []
        for filename in files:
            response = client.post("/api/services", json={"name": filename, "source_job": job_id, "model_file": filename})
            assert response.status_code == 201
            services.append(response.json())
        a, b = services
        assert a["features"] == ["甲"] and b["features"] == ["乙"]
        assert [a["model_file"], b["model_file"]] == files
        assert a["model_key"] == "logistic"

        def auth(item):
            return {"Authorization": "Bearer " + service_token(client, item)}

        payload = {"records": data.to_dict("records")}

        def call(item, method):
            return client.post(item["endpoint"], params={"method": method}, headers=auth(item), json=payload)

        scores = classifier.predict_proba(data[["甲"]])
        combined = call(a, "all").json()["data"]
        assert combined["classes"] == [0, 1]
        np.testing.assert_allclose([r["probabilities"] for r in combined["predictions"]], scores)
        assert call(a, "predict").json()["data"]["predictions"] == [{"prediction": int(p >= 0.8)} for p in scores[:, 1]]
        probs = call(a, "predict_proba").json()["data"]["predictions"]
        assert all(set(r) == {"probabilities"} for r in probs)
        np.testing.assert_allclose([r["probabilities"] for r in probs], scores)
        np.testing.assert_allclose([r["prediction"] for r in call(b, "predict").json()["data"]["predictions"]], regressor.predict(data[["乙"]]))
        unsupported = call(b, "predict_proba")
        assert unsupported.status_code == 400 and unsupported.json()["code"] == "100001"
        invalid = client.post(b["endpoint"], headers=auth(b), json={"records": [{"乙": "无效输入"}]})
        assert invalid.status_code == 422 and invalid.json()["code"] == "202001"
        assert client.post(b["endpoint"], json=payload, headers=auth(a)).status_code == 401
        for item, methods in [(a, ["predict", "predict_proba"]), (b, ["predict"])]:
            doc = client.get("/api/services/" + item["id"] + "/schema").json()
            op = doc["paths"][item["endpoint"]]["post"]
            assert op["parameters"][0]["schema"]["enum"] == ["all", *methods]
            assert doc["x-required-features"] == item["features"]
            assert doc["servers"] == [{"url": "http://testserver"}]
            public_doc = client.get(item["endpoint"].replace("/predict", "/openapi.json"), headers=auth(item))
            assert public_doc.json() == doc
            request_media = op["requestBody"]["content"]["application/json"]
            assert request_media["schema"]["properties"]["records"]["items"]["required"] == item["features"]
            for method, example in op["responses"]["200"]["content"]["application/json"]["examples"].items():
                actual = client.post(item["endpoint"], params={"method": method}, headers=auth(item), json=request_media["example"]).json()
                assert actual.keys() == example["value"].keys()
                assert actual["data"]["classes"] == example["value"]["data"]["classes"]
                assert actual["data"]["service_id"] == example["value"]["data"]["service_id"]
                assert actual["data"]["predictions"][0].keys() == example["value"]["data"]["predictions"][0].keys()
            fields = op["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["data"]["properties"]["predictions"]["items"]["properties"]
            assert ("probabilities" in fields) == (item is a)
            assert "score" not in fields
        # 旧记录只保存服务快照，仍从自己的制品还原方法，不依赖原任务文件。
        legacy = workspace.get("services", a["id"])
        for key in ("methods", "classes", "model_type", "model_file", "field_types", "model_key"):
            legacy.pop(key)
        write_json(workspace.path("services", a["id"]) / "metadata.json", legacy)
        assert client.get("/api/services/" + a["id"] + "/schema").json()["x-model-type"] == "LogisticRegression"
        assert call(a, "predict_proba").json()["data"]["predictions"] == probs


def test_score_method_uses_preprocessed_features_only():
    class Scorer:
        def predict(self, frame):
            raise AssertionError("只请求评分时不应执行 predict")

        def predict_score(self, frame):
            return np.asarray(frame)[:, 0] * 10 + 600

    frame = pd.DataFrame({"金额": [50.0, 100.0, 150.0]})
    scaler = StandardScaler().fit(frame)
    model = Pipeline([("scale", scaler), ("score", Scorer())])
    result = predict_records(model, frame, "predict_score", None)["predictions"]
    assert all(set(row) == {"score"} for row in result)
    np.testing.assert_allclose([row["score"] for row in result], Scorer().predict_score(scaler.transform(frame)))
