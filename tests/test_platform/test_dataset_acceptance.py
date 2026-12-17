"""以统一现金贷数据验收平台的探索、挖掘、评估与发布链路。"""

import io
import os
import runpy
import time

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.metrics import roc_auc_score

from tests.test_platform.service_client import service_token

from hscredit.web import create_app
from hscredit.web.demo import DEMO_TARGET
from hscredit.utils.datasets import hscredit_dataset

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.environ.get("HSCREDIT_RUN_DATASET_TESTS") != "1", reason="显式启用统一现金贷数据验收，避免常规测试自动下载数据"),
]

FEATURES = ["BASE_X187", "age_year"]
SECOND_TARGET = "MOB1大于7天"


def test_flow_regression_and_calibration_replay(tmp_path, monkeypatch):
    from hscredit.web.flow import FlowGraph, plan_graph, run_flow
    from hscredit.web.storage import Workspace
    from hscredit.web.serving import model_methods

    pytest.importorskip("rtdl_revisiting_models")
    data = hscredit_dataset(columns=["age_year", "loan_amt", "MOB6"]).dropna()
    data = data.loc[data.MOB6.ge(0)].sample(600, random_state=42).reset_index(drop=True)
    data["逾期"] = data.MOB6.gt(30).astype(int)
    ws = Workspace(tmp_path / "workspace")
    dataset = ws.add_dataset(data, "画布回归与校准验收")
    features = ["年龄平方"]

    def node(key, op, **params):
        return {"id": key, "op": op, "params": params, "x": 0, "y": 0}

    def wire(source, target, port="out", slot="in"):
        return {"source": source, "target": target, "source_port": port, "target_port": slot}

    parts = [{"id": key, "name": name, "ratio": ratio} for key, name, ratio in [("train", "训练", 0.6), ("test", "评估", 0.2), ("cal", "校准", 0.2)]]
    nodes = [node("s", "pandas_frame", dataset_id=dataset["id"]), node("f", "derive_feature", field_name=features[0], expression="age_year * age_year"), node("p", "split_dataset", parts=parts, stratify="逾期"), node("b", "pair_samples", features=features, target="逾期"), node("m", "train_model"), node("c", "calibrate_model"), node("cr", "evaluate_report"), node("r", "train_regression", features=features, target="loan_amt", params={"max_epochs": 1, "device": "cpu"}), node("rr", "regression_report")]
    edges = [wire("s", "f"), wire("f", "p"), wire("b", "m"), wire("m", "c", slot="artifact"), wire("p", "c", "cal", "calibration"), wire("c", "cr"), wire("r", "rr"), *[wire("p", target, slot, slot) for target in ["b", "r"] for slot in ["train", "test"]]]
    config = {"dataset_id": dataset["id"], "dataset_revision": 1, "flow_graph": {"nodes": nodes, "edges": edges}}
    reused = FlowGraph(**config["flow_graph"])
    next(e for e in reused.edges if e.target_port == "calibration").source_port = "test"
    with pytest.raises(ValueError, match="独立"):
        plan_graph(reused, set(data))
    output = tmp_path / "run"
    output.mkdir()
    result = run_flow(ws, config, output, lambda *_: None)
    assert all((output / name).is_file() for name in result["artifacts"])
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    replay = runpy.run_path(str(output / "flow.py"))["output"]
    models = [joblib.load(output / file) for file in result["model_features"]]
    regression = next(m for m in models if getattr(m, "objective_", None) == "regression")
    assert model_methods(regression) == ["predict"]
    calibrated = next(m for m in models if type(m).__name__ == "CalibratedModel")
    for filename in output.glob("predictions_*.csv"):
        predictions = pd.read_csv(filename)
        original = data.loc[predictions["原始行号"]]
        X = original.age_year.pow(2).to_frame(features[0])
        if "预测值" in predictions:
            np.testing.assert_allclose(predictions["真实值"], original.loan_amt)
            np.testing.assert_allclose(predictions["预测值"], regression.predict(X))
        else:
            np.testing.assert_allclose(predictions["正类概率"], calibrated.predict_proba(X)[:, 1])
        pd.testing.assert_frame_equal(predictions, pd.read_csv(replay / filename.name), check_exact=False, rtol=1e-5)


def test_flow_pretraining_and_classical_regression_replay(tmp_path, monkeypatch):
    from hscredit.web.flow import FlowGraph, plan_graph, run_flow
    from hscredit.web.storage import Workspace

    pytest.importorskip("rtdl_revisiting_models")
    data = hscredit_dataset(columns=["age_year", "BASE_X187", "loan_amt", "MOB6"]).dropna().sample(600, random_state=42)
    data = data.reset_index(drop=True)
    data["逾期"] = data.MOB6.gt(30).astype(int)
    features = ["age_year", "BASE_X187"]
    ws = Workspace(tmp_path / "workspace")
    labeled = ws.add_dataset(data.iloc[:450], "已标注")
    unlabeled = ws.add_dataset(data.iloc[450:][features], "无标签")

    def node(id, op, **params):
        return dict(id=id, op=op, x=0, y=0, params=params)

    def wire(source, target, slot="in", port="out"):
        return dict(source=source, target=target, target_port=slot, source_port=port)

    net = {"pretrain_epochs": 1, "params": {"max_epochs": 1, "device": "cpu", "d_block": 16, "n_blocks": 1}}
    nodes = [
        node("s", "pandas_frame", dataset_id=labeled["id"]),
        node("u", "pandas_frame", dataset_id=unlabeled["id"]),
        node("p", "split_dataset", stratify="逾期"),
        node("b", "pair_samples", target="逾期", features=features),
        node("c", "ResNetSemiClassifier", **net),
        node("r", "ResNetSemiRegressor", target="loan_amt", features=features, **net),
        node("l", "LinearRegression", target="loan_amt", features=features),
        node("cr", "evaluate_report"),
        node("rr", "regression_report"),
        node("lr", "regression_report"),
    ]
    edges = [wire("s", "p"), wire("u", "c", "unlabeled"), wire("b", "c", "samples"), wire("u", "r", "unlabeled"), wire("c", "cr"), wire("r", "rr"), wire("l", "lr"), *[wire("p", dest, slot, slot) for dest in ["b", "r", "l"] for slot in ["train", "test"]]]
    graph = FlowGraph(nodes=nodes, edges=edges)
    config = dict(dataset_id=labeled["id"], dataset_revision=1, flow_graph=graph.dict())
    leak = graph.copy(deep=True)
    bad = next(e for e in leak.edges if e.target == "c" and e.target_port == "unlabeled")
    bad.source, bad.source_port = "p", "test"
    with pytest.raises(ValueError, match="独立"):
        plan_graph(leak, set(data), workspace=ws)
    out = tmp_path / "run"
    out.mkdir()
    result = run_flow(ws, config, out, lambda *_: None)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    replay = runpy.run_path(str(out / "flow.py"))["output"]
    models = [joblib.load(out / name) for name in result["model_features"]]
    networks = [m.steps[-1][1] if hasattr(m, "steps") else m for m in models]
    assert sum(hasattr(m, "_pretrained_state_") for m in networks) == 2
    predictions = list(out.glob("predictions_*.csv"))
    assert len(predictions) == 3
    for path in predictions:
        frame = pd.read_csv(path)
        assert set(frame["原始行号"]) <= set(data.iloc[:450].index)
        assert np.isfinite(frame["正类概率"] if "正类概率" in frame else frame["预测值"]).all()
        pd.testing.assert_frame_equal(frame, pd.read_csv(replay / path.name), check_exact=False, rtol=1e-5)


@pytest.fixture(scope="module")
def assets(tmp_path_factory):
    with TestClient(create_app(tmp_path_factory.mktemp("hscredit_dataset"))) as client:
        ws = client.app.state.workspace
        data = hscredit_dataset(columns=[*FEATURES, "授信时间", "流量渠道", "MOB1", "MOB6"])
        for name, source, threshold in [(DEMO_TARGET, "MOB6", 30), (SECOND_TARGET, "MOB1", 7)]:
            values = data[source]
            data[name] = values.gt(threshold).astype(float).where(values.ge(0) & np.isfinite(values))
        full = ws.add_dataset(data, "统一样例 · 全量探索")
        # 固定抽样后按授信时间切成不重叠的角色，保留原数据中的无效标签。
        sample = data.sample(6000, random_state=42).sort_values("授信时间")
        train, test, other = (part.reset_index(drop=True) for part in (sample.iloc[:4000], sample.iloc[4000:5000], sample.iloc[5000:]))
        ids = [ws.add_dataset(frame, name)["id"] for frame, name in [(train, "训练"), (test, "测试"), (other, "评估")]]
        yield client, full, ids, (train, test, other)


def run(client, kind, dataset_id, **config):
    submitted = client.post("/api/jobs", json={"kind": kind, "workflow": True, "dataset_id": dataset_id, **config})
    assert submitted.status_code == 202, submitted.text
    job_id = submitted.json()["id"]
    deadline = time.monotonic() + 360
    while time.monotonic() < deadline:
        job = client.get("/api/jobs/" + job_id).json()
        if job["status"] in {"成功", "失败", "已停止"}:
            assert job["status"] == "成功", job["message"]
            return job
        time.sleep(0.4)
    pytest.fail("统一数据验收任务超时")


def test_full_population_interactions(assets):
    client, full, *_ = assets
    job = run(client, "interaction", full["id"], features=[FEATURES[0], "授信时间", "流量渠道"], target=DEMO_TARGET, bins=8)
    result = job["result"]["interaction"]
    assert result["total"] == full["rows"]
    assert len(result["pairs"]) == len(result["distributions"]) == 3
    assert len(result["points"]) == min(3000, result["valid"])
    for pair in result["pairs"]:
        assert sum(row["样本数"] for row in pair["density"]) == pair["valid"]
        assert {r["x"] for r in pair["density"]} <= set(pair["order"][0])
        assert {r["y"] for r in pair["density"]} <= set(pair["order"][1])


def test_mine_evaluate_and_publish_selected_bins(assets):
    from hscredit.core.rules import Rule

    client, _, (train, _, other), (_, _, evaluation) = assets
    options = dict(target=DEMO_TARGET, evaluation_datasets=[{"id": other}], max_n_bins=3)
    single = run(client, "strategy", train, strategy_mode="single", features=FEATURES[:1], evaluation_targets=[SECOND_TARGET], date="授信时间", freq="Q", group="流量渠道", **options)
    titles = [image["title"] for image in single["result"]["images"]]
    for section in ["分箱图", "时间趋势分箱图", "多标签分箱图", "多标签时间趋势分箱图", "分组趋势分箱图", "分组多标签分箱图"]:
        assert any("评估集1" in t and section in t for t in titles), section

    pair = run(client, "strategy", train, strategy_mode="pair", features=FEATURES, **options)
    for row in pair["result"]["candidates"]:
        assert set(pair["result"]["rule_fields"][row["id"]]) == set(Rule(row["expression"]).feature_names_in_)
    rules = [{k: row[k] for k in ["name", "expression"]} for row in pair["result"]["candidates"][:2]]
    leaf_masks = [Rule(row["expression"]).predict(evaluation).to_numpy() for row in pair["result"]["candidates"]]
    np.testing.assert_array_equal(np.sum(leaf_masks, axis=0), np.ones(len(evaluation)))
    selected = run(client, "ruleset", train, selected_rules=rules[::-1], **options)
    assert any(key.startswith("报告预览 / swap_out_report_2.xlsx") for key in selected["result"]["tables"])

    service = client.post("/api/services", json={"name": "选中二维分箱", "source_job": selected["id"]})
    assert service.status_code == 201, service.text
    service = service.json()
    response = client.post(service["endpoint"], headers={"Authorization": "Bearer " + service_token(client, service), "Origin": "https://risk.example"}, json={"records": evaluation[FEATURES].to_dict("records")})
    assert response.status_code == 200, response.text
    assert response.headers["access-control-allow-origin"] == "*"
    np.testing.assert_array_equal([r["prediction"] for r in response.json()["data"]["predictions"]], leaf_masks[0] | leaf_masks[1])


@pytest.mark.parametrize("mode,edits", [("binary", [{"node": 0, "feature": "age_year", "threshold": 35}]), ("multiway", [{"node": 0, "feature": "age_year", "thresholds": [28, 36]}])])
def test_manual_tree_report(assets, mode, edits):
    from hscredit.core.rules import Rule

    client, _, (train, _, other), (_, _, evaluation) = assets
    tree = run(client, "strategy", train, strategy_mode=mode, target=DEMO_TARGET, features=FEATURES, tree_edits=edits, tree_depth=2, evaluation_datasets=[{"id": other}])
    assert "tree_report.xlsx" in tree["artifacts"]
    assert any("age_year" in fields for fields in tree["result"]["rule_fields"].values())
    assert any(k.startswith("报告预览 / tree_report.xlsx") for k in tree["result"]["tables"])
    masks = [Rule(r["expression"]).predict(evaluation).to_numpy() for r in tree["result"]["candidates"]]
    np.testing.assert_array_equal(np.sum(masks, axis=0), np.ones(len(evaluation)))


def test_model_comparison_report_inference_and_shap(assets):
    client, _, (train, test, other), (_, test_data, evaluation) = assets
    common = dict(target=DEMO_TARGET, features=FEATURES, test_dataset={"id": test}, evaluation_datasets=[{"id": other}], cv=2)
    experiment = run(client, "model", train, models=["logistic"], scorecard=True, explain=True, evaluation_targets=[SECOND_TARGET], **common)
    assert any("SHAP" in img["title"] for img in experiment["result"]["visuals"]["logistic"]["images"])
    assert "report_logistic_label_1.xlsx" in experiment["artifacts"]
    assert "comparison.xlsx" not in experiment["artifacts"]
    explanation = run(client, "explain", other, source_job=experiment["id"], sample_rows=[2])
    assert explanation["result"]["images"]
    model = joblib.load(io.BytesIO(client.get("/api/jobs/" + experiment["id"] + "/files/model.joblib").content))
    service = client.post("/api/services", json={"name": "模型验收", "source_job": experiment["id"]}).json()
    pred = client.post(service["endpoint"], headers={"Authorization": "Bearer " + service_token(client, service)}, json={"records": evaluation[FEATURES].to_dict("records")}).json()["data"]["predictions"]
    np.testing.assert_allclose([r["probabilities"] for r in pred], model.predict_proba(evaluation[FEATURES]))
    np.testing.assert_allclose([r["score"] for r in pred], model.predict_score(evaluation[FEATURES]))
    valid = test_data.dropna(subset=[SECOND_TARGET])
    expected = roc_auc_score(valid[SECOND_TARGET], model.predict_proba(valid[FEATURES])[:, 1])
    table = next(v for k, v in experiment["result"]["tables"].items() if "测试集 · 测试 / " + SECOND_TARGET + " / 评估指标" in k)
    assert next(row["测试集 · 测试"] for row in table if row["统计项"] == "AUC") == pytest.approx(expected)

    comparison = run(client, "model", train, model_mode="compare", models=["logistic", "random_forest"], selector="iv", selector_threshold=0, search=True, n_iter=1, model_params={"random_forest": {"n_estimators": 10}}, **common)
    assert len(comparison["result"]["tables"]["模型对比"]) == 2
    assert "comparison.xlsx" in comparison["artifacts"]


def test_ngboost_comparison_artifact_replays_test_predictions(assets):
    pytest.importorskip("ngboost")
    client, _, (train, test, _), (_, test_data, _) = assets
    job = run(client, "model", train, model_mode="compare", models=["logistic", "ngboost"], target=DEMO_TARGET, features=FEATURES, test_dataset={"id": test}, model_params={"ngboost": {"n_estimators": 5}}, cv=2)
    assert {"model_ngboost.joblib", "predictions_ngboost.csv", "comparison.xlsx"} <= set(job["artifacts"])

    files = f"/api/jobs/{job['id']}/files/"
    model = joblib.load(io.BytesIO(client.get(files + "model_ngboost.joblib").content))
    predictions = pd.read_csv(io.BytesIO(client.get(files + "predictions_ngboost.csv").content), float_precision="round_trip")
    features = test_data.loc[predictions["原始行号"], FEATURES]
    np.testing.assert_array_equal(model.predict_proba(features)[:, list(model.classes_).index(1)], predictions["坏样本概率"])
