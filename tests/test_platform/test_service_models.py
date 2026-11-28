"""验证同一任务的多个部署单独绑定制品、输入、方法及调用记录。"""

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tests.test_platform.service_client import service_token

from hscredit.web import create_app
from hscredit.web.serving import predict_records
from hscredit.web.storage import now, write_json


def test_multi_artifact_deployments_and_method_specific_outputs(tmp_path):
    data = pd.DataFrame({"甲": [-2., -1., 1., 2.], "乙": [10., 20., 30., 40.]})
    classifier = LogisticRegression().fit(data[["甲"]], [0, 0, 1, 1])
    regressor = LinearRegression().fit(data[["乙"]], [2., 4., 6., 8.])
    with TestClient(create_app(tmp_path)) as client:
        workspace = client.app.state.workspace
        asset = workspace.add_dataset(data, "模型样本")
        job_id = "a" * 32
        directory = workspace.path("jobs", job_id)
        directory.mkdir()
        files = ["model_logistic.joblib", "model_linear.joblib"]
        for file, model in zip(files, (classifier, regressor)):
            joblib.dump(model, directory / file)
        write_json(directory / "metadata.json", {"id": job_id, "kind": "model", "status": "成功", "artifacts": files, "created_at": now(),
                                                "dataset_id": asset["id"], "dataset_revision": 1, "config": {"features": list(data), "threshold": .8}})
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
        assert call(a, "predict").json()["data"]["predictions"] == [{"prediction": int(p >= .8)} for p in scores[:, 1]]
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
            doc = client.get("/api/services/"+item["id"]+"/schema").json()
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
        assert client.get("/api/services/"+a["id"]+"/schema").json()["x-model-type"] == "LogisticRegression"
        assert call(a, "predict_proba").json()["data"]["predictions"] == probs


def test_score_method_uses_preprocessed_features_only():
    class Scorer:
        def predict(self, frame):
            raise AssertionError("只请求评分时不应执行 predict")

        def predict_score(self, frame):
            return np.asarray(frame)[:, 0] * 10 + 600

    frame = pd.DataFrame({"金额": [50., 100., 150.]})
    scaler = StandardScaler().fit(frame)
    model = Pipeline([("scale", scaler), ("score", Scorer())])
    result = predict_records(model, frame, "predict_score", None)["predictions"]
    assert all(set(row) == {"score"} for row in result)
    np.testing.assert_allclose([row["score"] for row in result], Scorer().predict_score(scaler.transform(frame)))
