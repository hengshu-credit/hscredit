"""应用参数前使用同一套参数校验，不读取样本、不入队。"""

from fastapi.testclient import TestClient

from hscredit.web import create_app


def test_validate_parameter_draft_has_no_side_effects(tmp_path):
    with TestClient(create_app(tmp_path)) as client:

        def check(**body):
            return client.post("/api/parameters/validate", json=body)

        assert check(kind="third_party", library_params={"feature_report": {"sheet": "验收"}}).status_code == 200
        for params in ({"feature_report": {"save": "out.xlsx"}}, {"binning": {"wrong_keyword": 2}}, {"roc": {"figsize": [10, 8]}}):
            response = check(kind="third_party", library_params=params)
            assert response.status_code == 400 and response.json()["detail"]
        assert check(kind="model", model_params={"logistic": {"C": 0.25}}).status_code == 200
        for params in ({"model_params": {"logistic": {"C": -1}}}, {"model_fit_params": {"logistic": {"missing_option": True}}}, {"model_params": {"invalid_model": {"C": 1}}}):
            assert check(kind="model", **params).status_code == 400
        assert client.get("/api/jobs").json() == []
        assert client.get("/api/datasets").json() == []
