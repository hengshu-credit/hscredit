"""核对实时树图与拟合样本、手工调整及规则表的对应关系。"""

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hscredit.web import create_app
from hscredit.web.server import JobRequest
from hscredit.web.workflows import strategy_preview


def config(mode, **kwargs):
    return JobRequest(kind="strategy", workflow=True, strategy_mode=mode, dataset_id="sample", features=["分数"], target="标签", tree_depth=2, tree_min_samples=2, **kwargs).dict()


@pytest.mark.parametrize("mode", ["binary", "multiway"])
def test_tree_structure_survives_filter_and_pruning(mode):
    frame = pd.DataFrame({"分数": range(100), "标签": [0] * 45 + [1] * 55})
    options = config(mode)
    original = strategy_preview(frame, options)
    tree = original["tree"]
    json.dumps(tree, allow_nan=False)
    nodes = {node["node_id"]: node for node in tree["nodes"]}
    assert len(nodes) > 1
    assert nodes.keys() == {row["节点编号"] for row in original["nodes"]}
    assert nodes[0]["depth"] == nodes[0]["risk"] == 0
    assert nodes[0]["split_feature"] == "分数"
    assert {edge["target"] for edge in tree["edges"]} == nodes.keys() - {0}
    for edge in tree["edges"]:
        assert not edge["manual"]
        assert nodes[edge["target"]]["depth"] == nodes[edge["source"]]["depth"] + 1
    options["library_params"] = {"tree_report": {"leaf_only": True}}
    leaves = strategy_preview(frame, options)
    assert all(row["是否叶子"] == "是" for row in leaves["nodes"])
    assert leaves["tree"] == tree
    options["library_params"][mode + "_tree"] = {"rule_filter": {"metric": "lift", "threshold": 100}}
    filtered = strategy_preview(frame, options)
    assert filtered["nodes"] == []
    assert filtered["tree"] == tree
    options["tree_edits"] = [{"action": "prune", "node": 0}]
    pruned = strategy_preview(frame, options)["tree"]
    assert pruned["edges"] == []
    (root,) = pruned["nodes"]
    assert root["is_leaf"] and root["is_manual"] and root["column"] == 0
    assert root["n_samples"] == len(frame)


@pytest.mark.parametrize("missing,side", [(-1, 0), (99, 1)])
def test_binary_preview_uses_exact_threshold_and_missing_route(tmp_path, missing, side):
    threshold = 2.12345678
    frame = pd.DataFrame({"分数": [1, 2, threshold, 2.12345679, 3, None, 4] * 10, "标签": [0, 1, 1, 0, 0, 1, None] * 10})
    options = config("binary", tree_edits=[{"node": 0, "feature": "分数", "threshold": threshold}], library_params={"binary_tree": {"missing": missing}})
    with TestClient(create_app(tmp_path)) as client:
        dataset = client.app.state.workspace.add_dataset(frame, "训练")
        options["dataset_id"] = dataset["id"]
        response = client.post("/api/strategy-preview", json=options)
        assert response.status_code == 200, response.text
        tree = response.json()["tree"]
        assert client.get("/api/jobs").json() == []
    nodes = {node["node_id"]: node for node in tree["nodes"]}
    assert nodes[0]["threshold_text"] == str(threshold)
    assert nodes[0]["column"] == pytest.approx(0.5)
    assert nodes[0]["n_samples"] == 60
    assert nodes[0]["gini"] == pytest.approx(0.5)
    assert nodes[0]["is_manual"]
    sample = frame.dropna(subset=["标签"])
    left = sample["分数"].fillna(missing) <= threshold
    for i, edge in enumerate(tree["edges"]):
        assert edge["manual"]
        assert edge["label"] == ("≤ " if i == 0 else "> ") + str(threshold) + ("（含缺失）" if side == i else "")
        child = nodes[edge["target"]]
        values = sample.loc[left if i == 0 else ~left, "标签"]
        assert child["column"] == pytest.approx(i)
        assert child["n_samples"] == len(values)
        assert child["bad_count"] == values.sum()
        assert child["good_count"] == len(values) - values.sum()
        assert child["bad_rate"] == pytest.approx(values.mean())
        assert child["sample_pct"] == pytest.approx(len(values) / len(sample))
        assert child["lift"] == pytest.approx(values.mean() / sample["标签"].mean())
        assert child["gini"] == pytest.approx(1 - (values.value_counts(normalize=True) ** 2).sum())
        assert child["risk"] == pytest.approx(1 if i == 0 else -1)
        assert child["fill_color"] == ("#FCC8C7" if i == 0 else "#BEC4F8")


def test_multiway_preview_retains_category_and_missing_branches():
    frame = pd.DataFrame({"分数": ["甲", "乙", "丙", None] * 20, "标签": [0, 1, 1, 0] * 20})
    edit = {"node": 0, "feature": "分数", "category_groups": [["甲"], ["乙", "丙"]], "missing_separate": True}
    tree = strategy_preview(frame, config("multiway", tree_edits=[edit]))["tree"]
    nodes = {node["node_id"]: node for node in tree["nodes"]}
    edges = tree["edges"]
    assert len(edges) == 3
    assert "甲" in edges[0]["label"] and "乙" in edges[1]["label"] and "丙" in edges[1]["label"]
    assert "未知类别" in "".join(edge["label"] for edge in edges)
    assert edges[2]["label"] == "缺失"
    assert all(edge["manual"] and edge["source"] == 0 for edge in edges)
    assert [nodes[edge["target"]]["n_samples"] for edge in edges] == [20, 40, 20]
    assert [nodes[edge["target"]]["column"] for edge in edges] == pytest.approx([0, 1, 2])


def test_multiway_auto_growth_inherits_manual_branch_and_keeps_sparse_ids():
    frame = pd.DataFrame({"分数": range(120), "标签": [0] * 30 + [1] * 30 + [0] * 60})
    edit = {"node": 0, "feature": "分数", "thresholds": [59], "grow": True}
    preview = strategy_preview(frame, config("multiway", tree_edits=[edit], max_n_bins=3))
    tree = preview["tree"]
    nodes = {node["node_id"]: node for node in tree["nodes"]}
    assert nodes.keys() == {row["节点编号"] for row in preview["nodes"]}
    assert 1 not in nodes  # 重建的多叉子树不会重用被移除的编号。
    assert {edge["target"] for edge in tree["edges"]} == nodes.keys() - {0}
    assert all(edge["manual"] for edge in tree["edges"])
    assert any(not nodes[edge["source"]]["is_manual"] for edge in tree["edges"])
    assert sorted(n["column"] for n in nodes.values() if n["is_leaf"]) == pytest.approx([0, 1, 2])
