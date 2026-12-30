"""缺失提示只反映到达当前分裂节点的拟合样本。"""

import pandas as pd
import pytest

from hscredit.web.tree_preview import tree_preview
from hscredit.web.workflows import fit_tree


def preview(frame, mode, edits, **options):
    fields = [field for field in frame if field != "标签"]
    tree = fit_tree(frame, fields, "标签", mode=mode, depth=3, minimum=len(frame), seed=42, edits=edits, options=options)
    graph = tree_preview(tree, mode)
    nodes = {node["node_id"]: node for node in graph["nodes"]}
    # 按实际规则逐行核对分支命中。预览不能修改树的预测语义。
    for rule in tree.get_rules(leaf_only=False):
        key = int(rule.name.rsplit("_", 1)[1].lstrip("N"))
        reached = frame if key == 0 else frame.loc[rule.predict(frame)]
        node = nodes[key]
        assert len(reached) == node["n_samples"]
        assert reached["标签"].sum() == node["bad_count"]
        if not node["is_leaf"]:
            assert node["missing_count"] == reached[node["split"]["feature"]].isna().sum()
    labels = {}
    for edge in graph["edges"]:
        labels.setdefault(edge["source"], []).append(edge["label"])
    return nodes, labels


@pytest.mark.parametrize("mode", ["binary", "multiway"])
def test_missing_is_local_to_the_node_and_its_feature(mode):
    # 两个兄弟节点均按分数分裂。仅左侧有分数缺失，右侧另有额度缺失。
    frame = pd.DataFrame({"组别": [0] * 4 + [1] * 4, "分数": [None, 1, 3, 4, 1, 2, 3, 4], "额度": [1, 2, 3, 4, None, 6, 7, 8], "标签": [0, 0, 1, 0, 1, 0, 1, 1]})
    frame.index = range(10, 18)
    edits = []
    for key, field, cut in [(0, "组别", 0.5), (1, "分数", 2), (2, "分数", 2), (5, "额度", 5)]:
        params = {"threshold": cut} if mode == "binary" else {"thresholds": [cut], "missing_branch": 0}
        edits.append({"node": key, "feature": field, **params})
    options = {"missing": -1} if mode == "binary" else {}
    nodes, labels = preview(frame, mode, edits, feature_map={"分数": "业务名称"}, **options)
    assert {key: nodes[key]["missing_count"] for key in labels} == {0: 0, 1: 1, 2: 0, 5: 1}
    for key in (0, 2):
        assert all("缺失" not in label for label in labels[key])
    for key in (1, 5):
        assert ["缺失" in label for label in labels[key]] == [True, False]
    assert nodes[1]["split"] == nodes[2]["split"]


@pytest.mark.parametrize("mode", ["binary", "multiway"])
def test_repeated_feature_follows_only_the_reached_branch(mode):
    frame = pd.DataFrame({"分数": [1, 2, 3, 4, 5, 6, None] * 3, "标签": [0, 0, 1, 1, 0, 1, 0] * 3})
    edits = []
    for key, cut in enumerate([3, 1, 5]):
        params = {"threshold": cut} if mode == "binary" else {"thresholds": [cut], "missing_branch": int(4 > cut)}
        edits.append({"node": key, "feature": "分数", **params})
    options = {"missing": 4} if mode == "binary" else {}
    nodes, labels = preview(frame, mode, edits, **options)
    assert [nodes[key]["missing_count"] for key in range(3)] == [3, 0, 3]
    assert [[("缺失" in label) for label in labels[key]] for key in range(3)] == [[False, True], [False, False], [True, False]]


def test_multiway_label_retains_unknown_and_literal_category_without_missing():
    frame = pd.DataFrame({"渠道": ["甲 或缺失", "乙", "丙"] * 4, "标签": [0, 1, 1] * 4})
    edit = {"node": 0, "feature": "渠道", "category_groups": [["甲 或缺失"], ["乙", "丙"]], "missing_branch": 1}
    nodes, labels = preview(frame, "multiway", [edit])
    assert labels[0] == ["[甲 或缺失]", "[乙, 丙] 或未知类别"]
    assert nodes[0]["split"]["missing_branch"] == 1


@pytest.mark.parametrize("mode", ["binary", "multiway"])
def test_explicit_missing_branch_remains_visible_without_missing_rows(mode):
    frame = pd.DataFrame({"分数": [1, 2, 3, 4] * 4, "标签": [0, 1, 1, 0] * 4})
    params = {"split_mode": "missing"} if mode == "binary" else {"thresholds": [2], "missing_separate": True}
    nodes, labels = preview(frame, mode, [{"node": 0, "feature": "分数", **params}])
    assert nodes[0]["missing_count"] == 0
    assert labels[0][-1] == "缺失"
    assert nodes[len(labels[0])]["n_samples"] == 0


def test_same_field_can_send_missing_to_opposite_branches_at_siblings():
    # 两组都在 1.5 处分裂。第一组缺失样本全为好，第二组全为坏。
    frame = pd.DataFrame({"组别": [0] * 6 + [1] * 6, "评分": [1, 1, 2, 2, None, None] * 2, "标签": [0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1]})
    edits = [{"node": 0, "feature": "组别", "thresholds": [0.5]}, *[{"node": i, "feature": "评分", "thresholds": [1.5]} for i in (1, 2)]]
    nodes, labels = preview(frame, "multiway", edits, criterion="gini")
    assert [nodes[i]["split"]["missing_branch"] for i in (1, 2)] == [0, 1]
    assert [[("缺失" in label) for label in labels[i]] for i in (1, 2)] == [[True, False], [False, True]]
    assert [(nodes[i]["n_samples"], nodes[i]["bad_count"]) for i in (3, 4, 5, 6)] == [(4, 0), (2, 2), (2, 0), (4, 4)]


def test_feature_edit_searches_only_the_selected_field(monkeypatch):
    frame = pd.DataFrame({"评分": range(80), "无关字段": [None, 0] * 40, "标签": [0] * 40 + [1] * 40})
    tree = fit_tree(frame, ["评分", "无关字段"], "标签", mode="multiway", depth=2, minimum=2, seed=42, edits=[], options={"criterion": "gini"})
    visited = set()
    original = tree._candidate

    def record(values, labels, feature, *args, **kwargs):
        visited.add(feature)
        return original(values, labels, feature, *args, **kwargs)

    monkeypatch.setattr(tree, "_candidate", record)
    tree.manual_split(feature="评分", node=0)
    assert visited == {"评分"}
