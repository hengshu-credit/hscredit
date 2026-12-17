"""验证图快照、固定留出、画布后台作业和导出脚本的指标一致性。"""

import json
import runpy

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hscredit.web import create_app
from hscredit.web.flow import FlowGraph, operator_catalog, plan_graph
from hscredit.web.flow_graph_learning import GRAPH_LEARNERS, graph_search, split_graph
from hscredit.web.graph_datasets import karate_dataset, parse_graph_dataset


def canvas(asset, learner="GraphSAGE", *, legacy=False):
    train = {"params": {"max_epochs": 2, "loss": "focal"}}
    if legacy:
        train["learner"] = learner
    steps = [
        ("source", "graph_dataset", {"dataset_id": asset["id"], "revision": asset["revision"]}),
        ("split", "split_graph", {"seed": 5}),
        ("search", "graph_search", {"candidates": {"learning_rate": [0.005, 0.02]}}),
        ("train", "train_graph" if legacy else learner, train),
        ("report", "graph_report", {}),
    ]
    return {"version": 2, "nodes": [dict(id=key, op=op, params=params, x=i * 220, y=50) for i, (key, op, params) in enumerate(steps)], "edges": [dict(source=a, target=b, target_port=p) for a, b, p in [("source", "split", "in"), ("split", "train", "in"), ("search", "train", "tuning"), ("train", "report", "in")]]}


def test_graph_classifiers_are_individual_operators():
    catalog = operator_catalog()
    legacy = catalog["train_graph"]
    assert legacy["legacy"]
    operators = {key: entry for key, entry in catalog.items() if entry["output"] == "graph_model" and not entry.get("legacy")}
    assert tuple(operators) == GRAPH_LEARNERS
    for learner, entry in operators.items():
        assert (entry["group"], entry["subgroup"]) == ("分类模型", "图分类模型")
        assert entry["label"] == entry["class_name"] == learner
        assert entry["family"] == "train_graph" and entry["fixed"] == {"learner": learner}
        assert set(entry["params"]) == {"params"}
        assert entry["defaults"] == {"params": legacy["defaults"]["params"]}
        assert entry["input_ports"] == legacy["input_ports"]
        assert entry["input_parameters"] == {"in": "samples", "tuning": "tuning"}
        assert f"learner={learner!r}" in entry["guide"]["example"]


def test_graph_classifier_cannot_override_learner():
    cfg = canvas({"id": "graph", "revision": 1}, "GCN")
    next(node for node in cfg["nodes"] if node["op"] == "GCN")["params"]["learner"] = "GAT"
    with pytest.raises(ValueError, match="参数 learner"):
        plan_graph(FlowGraph(**cfg), set())


@pytest.mark.parametrize("search_method,legacy", [("grid", False), ("optuna", False), ("grid", True)])
def test_graph_asset_preview_and_replay(tmp_path, monkeypatch, search_method, legacy):
    pytest.importorskip("torch_geometric")
    from hscredit.web.flow import run_flow
    from hscredit import GraphSAGE

    if search_method == "optuna":
        pytest.importorskip("optuna")
    with TestClient(create_app(tmp_path / "workspace")) as client:
        payload = karate_dataset()
        ids = np.arange(len(payload["graph"]["y"]))
        payload["target_frame"] = {"敞口": (ids + 10).tolist(), "月份": ["2025-03-01"] * len(ids), "片区": np.where(ids % 2, "甲", "乙").tolist()}
        response = client.post("/api/datasets/graph", files={"file": ("俱乐部.json", json.dumps(payload).encode())})
        assert response.status_code == 200, response.text
        asset = response.json()
        assert asset["kind"] == "graph" and asset["graph"]["nodes"] == asset["rows"] == 34
        assert set(asset["graph"]["target_fields"]) == {"敞口", "月份", "片区"}
        assert any(d["id"] == asset["id"] for d in client.get("/api/datasets").json())
        config = dict(dataset_id=asset["id"], dataset_revision=1, flow_graph=canvas(asset, legacy=legacy))
        if search_method == "optuna":
            search = next(node for node in config["flow_graph"]["nodes"] if node["op"] == "graph_search")
            search["params"] = {
                "search_method": "optuna",
                "n_trials": 2,
                "metric": "brier",
                "candidates": {"learning_rate": {"type": "float", "low": 0.005, "high": 0.02, "log": True}},
            }
        config["flow_graph"]["nodes"][-1]["params"] = {"amount": "敞口", "date": "月份", "group": "片区", "weight_col": "敞口", "bins": 5, "features": ["节点特征_0", "节点特征_1"]}
        preview = client.post("/api/flow/preview", json=config).json()
        assert preview["error"] is None
        if not legacy:
            assert "learner='GraphSAGE'" in preview["code"]
        ws = client.app.state.workspace
        result = run_flow(ws, config, tmp_path, lambda *_: None)
        partitions = split_graph(ws.read_graph_dataset(asset["id"], 1), seed=5)
        assert len(result["node_outputs"]["train"]["files"]) == 1
        fitted = GraphSAGE.load(tmp_path / result["node_outputs"]["train"]["files"][0])
        assert fitted.search_method_ == search_method
        trials = next(rows for key, rows in result["tables"].items() if key.endswith("验证搜索"))
        assert len(trials) == 2
        assert {row["指标"] for row in trials} == {"brier" if search_method == "optuna" else "log_loss"}
        p = fitted.predict_proba(partitions.data.graph)[partitions.masks["测试"]]
        labels = partitions.data.labels[partitions.positions["测试"]]
        summary = next(v for k, v in result["tables"].items() if k.endswith("模型性能"))
        standard = pd.DataFrame(summary).set_index("统计项")
        assert standard.loc["样本数", list(partitions.positions)].tolist() == [len(ids) for ids in partitions.positions.values()]
        assert standard.loc["Accuracy", "测试"] == pytest.approx(np.mean(p.argmax(1) == labels))
        assert standard.loc["Accuracy", "测试（加权）"] == pytest.approx(np.average(p.argmax(1) == labels, weights=partitions.positions["测试"] + 10))
        assert "KS" in standard.index and "PSI" in standard.index
        hard = next(rows for key, rows in result["tables"].items() if key.endswith("难样本"))
        test_rows = [row for row in hard if row["数据集"] == "测试"]
        source_ids = np.flatnonzero(partitions.masks["测试"])
        truth = partitions.data.labels[source_ids]
        chosen = p.argmax(axis=1)
        for kind, actual, predicted in (("漏判", 1, 0), ("误报", 0, 1)):
            candidates = np.flatnonzero((truth == actual) & (chosen == predicted))
            top = candidates[np.argsort(-p[candidates, predicted], kind="stable")[:5]]
            assert [int(row["源数据目标编号"]) for row in test_rows if row["判定结果"] == kind] == source_ids[top].tolist()
        assert len([f for f in result["artifacts"] if f.endswith(".html")]) == 6
        assert all((tmp_path / f).is_file() for f in result["artifacts"])
        workbook = next(f for f in result["artifacts"] if f.endswith(".xlsx"))
        monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
        replay = runpy.run_path(str(tmp_path / "flow.py"))["output"]
        replayed_model = GraphSAGE.load(replay / result["node_outputs"]["train"]["files"][0])
        pd.testing.assert_frame_equal(replayed_model.search_results_, fitted.search_results_)
        pd.testing.assert_frame_equal(pd.read_excel(replay / workbook, sheet_name="2-模型性能"), pd.read_excel(tmp_path / workbook, sheet_name="2-模型性能"))
        pd.testing.assert_frame_equal(pd.read_excel(replay / workbook, sheet_name="9-节点难样本", header=5), pd.read_excel(tmp_path / workbook, sheet_name="9-节点难样本", header=5))
        graph = canvas(asset)
        graph["nodes"][0]["op"] = "pandas_frame"
        with pytest.raises(ValueError, match="图数据集"):
            plan_graph(FlowGraph(**graph), set(), workspace=ws)


def test_graph_search_web_limits_and_legacy_defaults():
    candidates = {"hidden_dim": [4, 8]}
    assert graph_search()["candidates"] == {"learning_rate": [0.003, 0.01]}
    assert graph_search(search_method="optuna")["candidates"] == {"learning_rate": {"type": "float", "low": 0.001, "high": 0.01, "log": True}}
    assert graph_search(candidates=candidates)["search_method"] == "grid"
    assert graph_search(candidates=candidates, search_method="optuna")["n_trials"] == 20
    assert graph_search(candidates={"hidden_dim": list(range(100))}, search_method="optuna", n_trials=64)["n_trials"] == 64
    with pytest.raises(ValueError, match="64"):
        graph_search(candidates={"hidden_dim": list(range(9)), "heads": list(range(8))})
    with pytest.raises(ValueError, match="64"):
        graph_search(candidates=candidates, search_method="optuna", n_trials=65)
    with pytest.raises(ValueError):
        graph_search(candidates={"hidden_dim": {"type": "int", "low": 4, "high": 8}})


@pytest.mark.parametrize("task,group", [("graph", "batch"), ("subgraph", "subgraph_batch")])
def test_graph_partition_reindexes_features_edges_and_labels(task, group):
    ids = np.repeat(np.arange(20), 2)
    src = np.arange(0, 40, 2)
    payload = {"task": task, "graph": {"x": ids[:, None].tolist(), "edge_index": [src.tolist(), (src + 1).tolist()], "edge_attr": np.arange(20)[:, None].tolist(), group: ids.tolist(), "y": (np.arange(20) % 2).tolist()}}
    parts = split_graph(parse_graph_dataset(payload))
    assert sorted(np.concatenate(list(parts.positions.values()))) == list(range(20))
    for name, g in parts.graphs.items():
        np.testing.assert_array_equal(g.edge_attr[:, 0], parts.positions[name])
        np.testing.assert_array_equal(g.x[g.edge_index[0], 0], g.x[g.edge_index[1], 0])
        np.testing.assert_array_equal(g.y, parts.positions[name] % 2)


def test_inductive_subgraphs_keep_each_parent_in_one_partition():
    targets = np.repeat(np.arange(40), 2)
    parents = targets // 2
    x = np.column_stack((parents, targets))
    edges = np.arange(len(x)).reshape(-1, 2).T
    dataset = parse_graph_dataset({"task": "subgraph", "graph": {"x": x.tolist(), "edge_index": edges.tolist(), "y": (np.arange(40) % 2).tolist(), "subgraph_batch": targets.tolist(), "batch": parents.tolist()}})
    samples = split_graph(dataset, mode="inductive")
    seen = set()
    for name, graph in samples.graphs.items():
        parent_ids = set(graph.x[:, 0])
        assert parent_ids.isdisjoint(seen)
        seen.update(parent_ids)
        assert set(graph.x[:, 1]) == set(samples.positions[name])
        np.testing.assert_array_equal(graph.y, dataset.labels[samples.positions[name]])
        assert len(set(graph.batch)) == len(parent_ids)
    assert len(seen) == 20


@pytest.mark.parametrize("task", ["node", "edge"])
def test_inductive_target_tasks_keep_features_queries_and_labels_aligned(task):
    nodes = np.arange(80)
    edges = nodes.reshape(-1, 2).T
    graph = {"x": nodes[:, None].tolist(), "batch": (nodes // 4).tolist(), "edge_index": edges.tolist()}
    y = nodes % 2 if task == "node" else np.arange(40) % 2
    if task == "edge":
        graph.update(edge_label_index=edges[:, ::-1].tolist(), edge_y=y.tolist())
    else:
        graph.update(y=y.tolist())
    data = parse_graph_dataset({"task": task, "graph": graph})
    parts = split_graph(data, mode="inductive")
    seen = set()
    for name, part in parts.graphs.items():
        node_ids = part.x[:, 0].astype(int)
        assert seen.isdisjoint(node_ids)
        seen.update(node_ids)
        if task == "node":
            np.testing.assert_array_equal(part.y, node_ids % 2)
        else:
            np.testing.assert_array_equal(node_ids[part.target_index], edges[:, ::-1][:, parts.positions[name]])
            np.testing.assert_array_equal(part.edge_y, y[parts.positions[name]])
    assert len(seen) == 80


def test_overlapping_subgraphs_use_shared_topology_or_disjoint_parents():
    nodes = np.arange(60)
    pairs = [(3 * i + j, 2 * i + k) for i in range(20) for k in range(2) for j in (k, k + 1)]
    raw = dict(x=nodes[:, None].tolist(), edge_index=[nodes[:-1].tolist(), nodes[1:].tolist()], subgraph_index=np.asarray(pairs).T.tolist(), y=(np.arange(40) % 2).tolist())
    asset = parse_graph_dataset({"task": "subgraph", "graph": raw})
    assert split_graph(asset).mode == "transductive"
    with pytest.raises(ValueError, match="batch"):
        split_graph(asset, mode="inductive")
    raw["batch"] = (nodes // 3).tolist()
    src = nodes[nodes % 3 != 2]
    raw["edge_index"] = [src.tolist(), (src + 1).tolist()]
    asset = parse_graph_dataset({"task": "subgraph", "graph": raw})
    parts = split_graph(asset, mode="inductive")
    for name, graph in parts.graphs.items():
        local, targets = graph.subgraph_index
        original = set(zip(graph.x[local, 0].astype(int), parts.positions[name][targets]))
        assert original == {(u, v) for u, v in pairs if v in parts.positions[name]}


@pytest.mark.parametrize("task,learner,accepted", [("node", "RelGNN", True), ("node", "KAAGAT", False), ("subgraph", "WLKS", True), ("node", "WLKS", False)])
def test_canvas_plan_and_runtime_share_graph_learner_compatibility(tmp_path, task, learner, accepted):
    if learner == "WLKS":
        payload = karate_dataset()
        payload["task"] = task
        if task == "subgraph":
            payload["graph"]["subgraph_batch"] = list(range(len(payload["graph"]["x"])))
    else:
        payload = {"task": "node", "target_type": "实体", "graph": {"x_dict": {"实体": np.eye(10).tolist()}, "edge_index_dict": {"实体__连接__实体": [[0, 1], [1, 2]]}, "y_dict": {"实体": [0, 1] * 5}}}
    with TestClient(create_app(tmp_path)) as client:
        asset = client.post("/api/datasets/graph", files={"file": ("关系.json", json.dumps(payload).encode())}).json()
        for legacy in (False, True):
            cfg = canvas(asset, learner, legacy=legacy)
            cfg["edges"].reverse()
            result = client.post("/api/flow/preview", json={"dataset_id": asset["id"], "dataset_revision": 1, "flow_graph": cfg}).json()
            assert (result["error"] is None) == accepted, result.get("error")
            assert f"learner={learner!r}" in result["code"]


def test_uploaded_official_masks_are_preserved():
    raw = karate_dataset()
    count = len(raw["graph"]["x"])
    test = np.arange(count) % 5 == 1
    raw["graph"]["test_mask"] = test.tolist()
    parts = split_graph(parse_graph_dataset(raw))
    np.testing.assert_array_equal(parts.positions["测试"], np.flatnonzero(test))
    assert set(parts.positions["训练"]).isdisjoint(parts.positions["测试"])


def test_invalid_graph_json_and_type_bounds(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        invalid = {"task": "node", "graph": {"x": [[0], [1]], "y": [0, 1], "edge_index": [[0], [2]]}}
        result = client.post("/api/datasets/graph", files={"file": ("bad.json", json.dumps(invalid).encode())})
        assert result.status_code in (400, 422)
        assert client.get("/api/datasets").json() == []
