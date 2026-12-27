"""验证画布拓扑、可复现代码、样本外预测与规则制品。"""

import json
import runpy

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hscredit.web import create_app
from hscredit.web.flow import FlowGraph, plan_graph, run_flow


def make_graph(ops):
    params = {"read_source": {"features": ["分数", "额度"], "target": "违约"}, "split_samples": {"method": "oot", "time_col": "日期", "cutoff": "2024-09-01"}, "mine_rules": {"min_lift": 0.5, "min_samples": 3, "top_n": 3}}
    nodes = [{"op": op, "id": str(i), "params": params.get(op, {}), "x": 100 * i, "y": 80} for i, op in enumerate(ops)]
    return {"nodes": nodes, "edges": [{"source": str(i), "target": str(i + 1)} for i in range(len(nodes) - 1)]}


def test_operator_categories_and_calibration_ports():
    from hscredit.web.flow import operator_catalog

    catalog = operator_catalog()
    groups = list(dict.fromkeys(op["group"] for op in catalog.values()))
    assert groups == ["数据获取", "样本划分", "数据合并", "特征工程", "数据挖掘", "特征筛选", "编码器", "分箱器", "模型调参", "分类模型", "回归模型", "概率校准", "评分转换", "规则", "分析报告"]
    assert {v["category"] for v in catalog.values() if v.get("custom")} == set(groups)
    assert catalog["calibrate_model"]["input_parameters"] == {"artifact": "artifact", "calibration": "calibration"}
    assert catalog["train_regression"]["output"] == "regression_artifact"
    assert catalog["regression_report"]["inputs"] == ("regression_artifact", "frame")
    assert [(p["id"], p.get("multiple", False), p["types"]) for p in catalog["regression_report"]["input_ports"]] == [("in", False, ["regression_artifact"]), ("sample", True, ["frame"])]
    assert catalog["ResNetRegressor"]["input_parameters"] == {"train": "train", "test": "test", "tuning": "tuning", "labels": "labels"}
    assert catalog["HistogramCalibrator"]["input_parameters"] == catalog["calibrate_model"]["input_parameters"]
    assert "method" not in catalog["TreeBinning"]["params"] and "max_depth" in catalog["TreeBinning"]["class_options"]

    def folders(group):
        return list(dict.fromkeys(v["subgroup"] for v in catalog.values() if v["group"] == group and v.get("subgroup") and not v.get("legacy")))

    assert folders("特征筛选") == ["过滤法", "包装法", "嵌入法", "组合筛选"]
    assert catalog["TypeSelector"]["subgroup"] == catalog["RegexSelector"]["subgroup"] == "过滤法"
    assert "subgroup" not in catalog["apply_selection"]
    assert all(catalog[op]["legacy"] for op in ("null_filter", "iv_filter", "split_dataset", "split_samples"))
    assert [v["label"] for v in catalog.values() if v["group"] == "样本划分" and not v.get("legacy")] == ["随机拆分", "分层抽样", "时间拆分", "分组拆分", "时间外拆分（OOT）", "条件拆分", "图目标划分", "自定义样本划分"]
    assert folders("分类模型") == ["经典模型", "提升模型", "神经网络", "规则模型", "评分卡", "半监督学习", "图分类模型"]
    assert folders("回归模型") == ["经典模型", "提升模型", "神经网络", "半监督学习"]
    for net in ("ResNet", "FTTransformer", "TabM", "TabNet", "TabPFN"):
        assert catalog[net + "SemiClassifier"]["input_parameters"] == {"samples": "samples", "test": "test", "unlabeled": "unlabeled", "tuning": "tuning", "labels": "labels"}
        assert catalog[net + "SemiRegressor"]["input_parameters"] == {"train": "train", "test": "test", "unlabeled": "unlabeled", "tuning": "tuning", "labels": "labels"}
    assert catalog["RandomForestRegressor"]["model_info"]["class_name"] == "RandomForestRegressor"
    assert "model" not in catalog["RandomForest"]["params"] and catalog["RandomForest"]["fixed"] == {"model": "random_forest"}
    assert "pdo" in catalog["StandardScoreTransformer"]["class_options"] and "pdo" not in catalog["LinearScoreTransformer"]["class_options"]


@pytest.mark.parametrize(
    "op,params",
    [
        ("LogisticRegression", {"model": "random_forest"}),
        ("WOEEncoder", {"options": {"model_type": "lightgbm"}}),
        ("QuantileBinning", {"options": {"max_depth": 2}}),
    ],
)
def test_concrete_operator_rejects_foreign_configuration(op, params):
    graph = make_graph(["read_source", "split_samples", op, "LogisticRegression", "evaluate_report"])
    graph["nodes"][2]["params"] = params
    with pytest.raises(ValueError, match="参数"):
        plan_graph(FlowGraph(**graph), {"分数", "额度", "日期", "违约"})


def test_calibration_uses_independent_frame_and_keeps_base_model():
    from hscredit.web import flow_operators as ops

    data = pd.DataFrame({"分数": np.arange(80), "标签": np.tile([0, 1, 0, 1, 1], 16)})
    samples = ops.pair_samples(data.iloc[:40], data.iloc[60:], target="标签", features=["分数"])
    base = ops.train_model(samples)
    calibration = data.iloc[40:60].copy()
    calibration["标签"] = calibration["标签"].map({0: "好", 1: "坏"})
    calibrated = ops.calibrate_model(base, calibration, positive_label="坏")
    assert calibrated.samples is samples
    assert calibrated.model.base_model is base.model
    assert calibrated.model.calibrator.model_ is base.model
    X = samples.test[samples.features]
    np.testing.assert_allclose(calibrated.model.predict_proba(X)[:, 1], calibrated.model.calibrator.calibrate_proba(base.model.predict_proba(X)[:, 1]))


def test_canvas_rejects_invalid_links_and_cycles():
    graph = make_graph(["read_source", "split_samples", "mine_rules", "train_model", "evaluate_report"])
    with pytest.raises(ValueError, match="类型"):
        plan_graph(FlowGraph(**graph), {"分数", "额度", "日期", "违约"})
    graph["edges"].append({"source": "4", "target": "1"})
    with pytest.raises(ValueError, match="循环"):
        plan_graph(FlowGraph(**graph), set())


def test_numbered_rule_ports_bind_by_slot_and_accept_legacy_graphs(tmp_path):
    graph = make_graph(["read_source", "split_samples", "define_rule", "combine_rules", "evaluate_report"])
    graph["direction"] = "TB"
    graph["nodes"][2]["params"] = {"expression": "分数 > 0", "name": "正分"}
    graph["nodes"][3].update(rule_inputs=2, title="合并策略", width=280, height=148)
    restored = FlowGraph(**FlowGraph(**graph).dict())
    assert (restored.nodes[3].width, restored.nodes[3].height) == (280, 148)
    assert (restored.nodes[0].width, restored.nodes[0].height) == (200, 96)
    graph["nodes"].append({"id": "extra", "op": "define_rule", "x": 10, "y": 10, "params": {"expression": "额度 > 60", "name": "高额度"}})
    graph["edges"] += [{"source": "1", "target": "extra"}, {"source": "extra", "target": "3", "target_port": "group_1"}]
    graph["edges"][2]["target_port"] = "group_2"
    rng = np.random.RandomState(42)
    data = pd.DataFrame({"日期": pd.date_range("2024-01-01", periods=400), "分数": rng.normal(size=400), "额度": rng.randint(30, 100, 400), "违约": rng.randint(0, 2, 400)})
    with TestClient(create_app(tmp_path / "ws")) as client:
        ws = client.app.state.workspace
        ds = ws.add_dataset(data, "规则样本")
        output = tmp_path / "run"
        output.mkdir()
        run_flow(ws, {"flow_graph": graph, "dataset_revision": 1, "dataset_id": ds["id"]}, output, lambda *_: None)
    rules = json.loads(next(output.glob("rules_*.json")).read_text(encoding="utf-8"))
    assert rules["logic"] == "or"
    assert [r["expression"] for r in rules["rules"]] == ["额度 > 60", "分数 > 0"]
    graph["edges"][2]["target_port"] = "group_1"
    with pytest.raises(ValueError, match="依次连接"):
        plan_graph(FlowGraph(**graph), set(data))
    for edge in graph["edges"]:
        edge.pop("target_port", None)
    steps = plan_graph(FlowGraph(**graph), set(data))
    assert [e.source for n, _, incoming, _ in steps if n.op == "combine_rules" for e in incoming] == ["2", "extra"]


def test_incomplete_canvas_previews_but_cannot_enqueue(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        ds = client.app.state.workspace.add_dataset(pd.DataFrame({"分数": [1, 2], "额度": [4, 5], "违约": [0, 1]}), "测试")
        graph = make_graph(["read_source", "train_model"])
        group = {"id": "group", "x": 100, "y": 80, "width": 360, "height": 160, "children": ["0", "1"]}
        graph["groups"] = [group]
        assert FlowGraph(**graph).groups[0].title == "分组"
        group["title"] = "样本训练"
        assert FlowGraph(**FlowGraph(**graph).dict()).groups[0].title == "样本训练"
        payload = {"dataset_id": ds["id"], "dataset_revision": 1, "flow_graph": graph}
        preview = client.post("/api/flow/preview", json=payload).json()
        assert preview["error"] and "flow.train_model(" in preview["code"]
        assert client.post("/api/jobs", json={"kind": "flow", **payload}).status_code == 400
        assert client.get("/api/jobs").json() == []


def test_terminal_split_maps_each_file_to_its_named_port(tmp_path):
    from hscredit.web.storage import Workspace

    workspace = Workspace(tmp_path / "ws")
    source = workspace.add_dataset(pd.DataFrame({"行号": range(24)}), "拆分")
    parts = [{"id": "first", "name": "训练", "ratio": 0.75}, {"id": "second", "name": "评估", "ratio": 0.25}]
    graph = make_graph(["pandas_frame", "split_random"])
    graph["nodes"][0]["params"] = {"dataset_id": source["id"]}
    graph["nodes"][1]["params"] = {"parts": parts}
    result = run_flow(workspace, dict(dataset_id=source["id"], dataset_revision=1, flow_graph=graph), tmp_path, lambda *_: None)
    split = result["node_outputs"]["1"]
    assert split["ports"]["out"]["aggregate"] and split["ports"]["out"]["files"] == split["files"]
    for part, size in zip(parts, [18, 6]):
        port = split["ports"][part["id"]]
        assert port["label"] == part["name"]
        (name,) = port["files"]
        assert name in split["files"]
        assert port["summary"]["行数"] == len(pd.read_parquet(tmp_path / name)) == size


@pytest.mark.parametrize(
    "route",
    [
        ["null_filter", "bin_features", "woe_encode", "iv_filter", "train_model"],
        ["mine_rules", "combine_rules"],
        ["TreeBinning", "WOEEncoder", "RandomForest"],
    ],
)
def test_canvas_export_and_replay_on_holdout(tmp_path, route, monkeypatch):
    rng = np.random.RandomState(42)
    score = rng.normal(size=400)
    data = pd.DataFrame({"日期": pd.date_range("2024-01-01", periods=len(score)), "分数": score, "额度": rng.randint(30, 100, len(score)), "违约": (score + rng.normal(size=len(score)) > 0).astype(int)})
    with TestClient(create_app(tmp_path / "platform")) as client:
        workspace = client.app.state.workspace
        ds = workspace.add_dataset(data, "测试样本")
        graph = make_graph(["read_source", "split_samples", *route, "evaluate_report"])
        if "RandomForest" in route:
            graph["nodes"][2]["params"] = {"max_bins": 4, "options": {"max_depth": 2}}
            graph["nodes"][3]["params"] = {"features": ["分数"], "options": {"regularization": 2}}
            graph["nodes"][4]["params"] = {"params": {"n_estimators": 7}}
        config = {"dataset_id": ds["id"], "dataset_revision": 1, "flow_graph": graph}
        preview = client.post("/api/flow/preview", json=config)
        assert preview.status_code == 200, preview.text
        directory = tmp_path / "output"
        directory.mkdir()
        result = run_flow(workspace, config, directory, lambda *_: None)
        assert (directory / "flow.py").read_text(encoding="utf-8") == preview.json()["code"]
        test = data[data["日期"] >= "2024-09-01"]
        outputs = result["node_outputs"]
        assert set(outputs) == {node["id"] for node in graph["nodes"]}
        assert all(output["summary"] for output in outputs.values())
        assert outputs["0"]["summary"]["行数"] == len(data)
        assert outputs["1"]["summary"]["评估样本数"] == len(test)
        assert outputs["1"]["files"] == []
        assert outputs[graph["nodes"][-2]["id"]]["summary"]["训练样本数"] == len(data) - len(test)
        report = outputs[graph["nodes"][-1]["id"]]
        assert report["tables"] == list(result["tables"])
        assert set(report["files"]) == {file for file in result["artifacts"] if file.endswith((".xlsx", ".csv"))}
        model = joblib.load(next(directory.glob("model_*.joblib")))
        if "RandomForest" in route:
            script = preview.json()["code"]
            assert "from hscredit.core.binning import OptimalBinning" in script
            assert ".then(OptimalBinning(" in script and ".then(WOEEncoder(" in script
            assert "model=RandomForest" in script
            assert model.steps[0][1].method == "tree" and model.steps[0][1].get_params()["max_depth"] == 2
            assert model.steps[1][1].regularization == 2 and model.steps[1][1].features == ["分数"]
            assert model.steps[-1][1].get_params()["n_estimators"] == 7
        predictions = pd.read_csv(next(directory.glob("predictions_*.csv")))
        assert predictions["原始行号"].tolist() == test.index.tolist()
        np.testing.assert_allclose(predictions["正类概率"], model.predict_proba(test[["分数", "额度"]])[:, 1])
        assert any(name.endswith(".xlsx") for name in result["artifacts"])
        if "combine_rules" in route:
            assert list(directory.glob("rules_*.json"))
            assert "n5 / 评估集 / 组合命中" in result["tables"]
        else:
            assert "跨样本评估指标" in next(iter(result["tables"]))
        monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
        replay = runpy.run_path(str(directory / "flow.py"))["output"]
        pd.testing.assert_frame_equal(predictions, pd.read_csv(next(replay.glob("predictions_*.csv"))))


def test_preview_field_completions_follow_projected_frames(tmp_path):
    from fastapi.testclient import TestClient
    from hscredit.web import create_app

    with TestClient(create_app(tmp_path)) as client:
        ds = client.app.state.workspace.add_dataset(pd.DataFrame({"甲": [1, 2], "乙": [3, 4]}), "字段提示")
        nodes = [dict(id="s", op="pandas_frame", x=0, y=0, params={"dataset_id": ds["id"]}), dict(id="f", op="field_set", x=150, y=0, params={"mode": "keep", "fields": ["乙"]})]
        response = client.post("/api/flow/preview", json={"dataset_id": ds["id"], "dataset_revision": 1, "flow_graph": {"version": 2, "nodes": nodes, "edges": [dict(source="s", target="f")]}})
        response.raise_for_status()
        assert not response.json()["error"]
        assert response.json()["frame_fields"] == {"source_data": sorted(["甲", "乙"]), "model_data": ["乙"]}
        assert response.json()["frame_nodes"] == {"source_data": "s", "model_data": "f"}
