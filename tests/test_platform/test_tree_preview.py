"""核对实时树图与拟合样本、手工调整及规则表的对应关系。"""

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hscredit.report.mining import manual_tree_extractor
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
    assert all(("split" in node) != node["is_leaf"] for node in nodes.values())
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
    assert "split" not in root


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
    assert nodes[0]["split"] == {"feature": "分数", "threshold": threshold}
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
    assert [node["split"]["thresholds"] for node in nodes.values() if not node["is_leaf"]] == [[59], [29.5]]


def test_level_numbering_keeps_empty_and_missing_branches_and_resolves_each_step():
    # 先分右支，再分左支。原来排第 3 的节点变成第 8，剪掉左支后回到第 3。
    frame = pd.DataFrame({"分数": list(range(60)) + [None] * 10, "标签": [0, 1] * 35})
    root = {"node": 0, "feature": "分数", "thresholds": [29], "missing_branch": 1}
    right = {"node": 2, "feature": "分数", "thresholds": [44]}
    left = {"node": 1, "feature": "分数", "thresholds": [-3, -2, -1, None]}
    sub = {"node": 3, "feature": "分数", "thresholds": [37]}
    options = config("multiway", tree_node_order="level", max_n_bins=5)
    options["tree_depth"] = 3
    edits = [root, right, sub, left]
    preview = strategy_preview(frame, {**options, "tree_edits": edits})
    graph = preview["tree"]
    assert [n["node_id"] for n in graph["nodes"]] == list(range(12))
    assert [e["target"] for e in graph["edges"] if e["source"] == 1] == [3, 4, 5, 6, 7]
    assert [n["n_samples"] for n in graph["nodes"][3:8]] == [0, 0, 0, 30, 0]
    assert next(e["label"] for e in graph["edges"] if e["target"] == 7) == "缺失"
    assert preview["edit_nodes"][2] == {"step": 3, "current": 8}
    assert graph["nodes"][8]["split"]["thresholds"] == [37]
    edits.extend([{"action": "prune", "node": 1}, {"action": "prune", "node": 3}])
    result = strategy_preview(frame, {**options, "tree_edits": edits})
    assert [n["node_id"] for n in result["tree"]["nodes"]] == list(range(5))
    assert result["edit_nodes"][2] == {"step": 3, "current": 3}
    assert result["tree"]["nodes"][3]["is_leaf"]
    with pytest.raises(ValueError, match="第 7 行手工调整失败：节点 8 不存在"):
        strategy_preview(frame, {**options, "tree_edits": [*edits, {"node": 8, "action": "prune"}]})


def test_level_numbering_legacy_ids_are_never_guessed_from_reused_numbers():
    frame = pd.DataFrame({"分数": range(120), "标签": [0] * 30 + [1] * 30 + [0] * 60})
    root = {"node": 0, "feature": "分数", "thresholds": [59], "grow": True}
    options = config("multiway", tree_node_order="level", max_n_bins=3)
    preview = strategy_preview(frame, {**options, "tree_edits": [root]})
    assert [n["node_id"] for n in preview["tree"]["nodes"]] == list(range(5))
    assert [row["节点编号"] for row in preview["nodes"]] == list(range(5))
    stale = {"action": "prune", "node": 1, "node_order": "native"}
    with pytest.raises(ValueError, match="第 2 行手工调整失败：原调整的节点 1 不存在"):
        strategy_preview(frame, {**options, "tree_edits": [root, stale]})
    result = strategy_preview(frame, {**options, "tree_edits": [root, {"action": "prune", "node": 1}]})
    assert [n["node_id"] for n in result["tree"]["nodes"]] == [0, 1, 2]


def replay_split(frame, options):
    """用浏览器可接收的 JSON 重新分裂，逐分支对比标签及实际样本。"""

    def preview(edits):
        tree = strategy_preview(frame, {**options, "tree_edits": edits})["tree"]
        return json.loads(json.dumps(tree, allow_nan=False))

    def counts(tree):
        nodes = {node["node_id"]: node for node in tree["nodes"]}
        return [(edge["label"], nodes[edge["target"]]["n_samples"], nodes[edge["target"]]["bad_count"]) for edge in tree["edges"] if edge["source"] == 0]

    original = preview(options["tree_edits"])
    split = original["nodes"][0]["split"]
    replayed = preview([*options["tree_edits"], {"node": 0, **split}])
    assert replayed["nodes"][0]["split"] == split
    assert counts(original) == counts(replayed)
    return original["nodes"][0]


@pytest.mark.parametrize("mode", ["binary", "multiway"])
def test_automatic_split_uses_raw_field_despite_display_alias(mode):
    frame = pd.DataFrame({"分数": range(100), "标签": [0] * 45 + [1] * 55})
    options = config(mode, library_params={mode + "_tree": {"feature_map": {"分数": "业务名称"}}})
    root = replay_split(frame, options)
    assert root["split_feature"] == "业务名称"
    assert root["split"]["feature"] == "分数"


@pytest.mark.skipif(not manual_tree_extractor._SKLEARN_NATIVE_MISSING, reason="需要 sklearn 原生缺失路由")
def test_missing_only_binary_split_has_no_unrepresentable_threshold():
    frame = pd.DataFrame({"分数": [1.0, 2.0, 3.0, None] * 20, "标签": [0, 0, 0, 1] * 20})
    root = replay_split(frame, config("binary"))
    assert root["threshold_text"] == ""
    assert root["split"] == {"feature": "分数", "split_mode": "missing"}


@pytest.mark.skipif(not manual_tree_extractor._SKLEARN_NATIVE_MISSING, reason="需要 sklearn 原生缺失路由")
def test_binary_missing_split_then_manual_threshold():
    frame = pd.DataFrame({"分数": [1, 2, 3, 4, None] * 10, "标签": [0, 1, 1, 0, 1] * 10})
    edit = {"node": 0, "feature": "分数", "split_mode": "missing"}
    root = replay_split(frame, config("binary", tree_edits=[edit]))
    assert root["condition"] == "分数 是否缺失"
    assert root["threshold_text"] == ""
    assert root["split"] == {"feature": "分数", "split_mode": "missing"}
    result = strategy_preview(frame, config("binary", tree_edits=[edit, {"node": 1, "feature": "分数", "threshold": 2}]))
    tree = result["tree"]
    assert [edge["label"] for edge in tree["edges"]] == ["非缺失", "缺失", "≤ 2", "> 2"]
    assert [n["n_samples"] for n in tree["nodes"]] == [50, 40, 10, 20, 20]
    assert sorted((row["样本总数"], row["坏样本数"]) for row in result["rows"]) == [(10, 10), (20, 10), (20, 10)]
    assert "inf" not in json.dumps(result, ensure_ascii=False, allow_nan=False)


@pytest.mark.parametrize("conflict", [{"feature": ""}, {"threshold": 0}, {"missing_left": True}, {"grow": True}])
def test_missing_split_requires_only_a_field(conflict):
    frame = pd.DataFrame({"分数": range(40), "标签": [0, 1] * 20})
    edit = {"node": 0, "feature": "分数", "split_mode": "missing", **conflict}
    with pytest.raises(ValueError, match="分裂字段|只需指定字段"):
        strategy_preview(frame, config("binary", tree_edits=[edit]))


def test_missing_split_mode_is_binary_only():
    frame = pd.DataFrame({"分数": range(40), "标签": [0, 1] * 20})
    edit = {"node": 0, "feature": "分数", "split_mode": "missing"}
    with pytest.raises(ValueError, match="分裂方式"):
        strategy_preview(frame, config("multiway", tree_edits=[edit]))


@pytest.mark.skipif(not manual_tree_extractor._SKLEARN_NATIVE_MISSING, reason="需要 sklearn 原生缺失路由")
def test_binary_threshold_change_keeps_learned_missing_side():
    frame = pd.DataFrame({"分数": [1.0, 2.0, 3.0, 4.0, None] * 20, "标签": [0, 0, 1, 1, 0] * 20})
    split = replay_split(frame, config("binary"))["split"]
    assert split == {"feature": "分数", "threshold": 2.5, "missing_left": True}
    # 只改阈值时，缺失值仍与 1.0 一起进入左侧；不指定方向的旧请求仍进入右侧。
    edit = {"node": 0, **split, "threshold": 1.5}
    result = strategy_preview(frame, config("binary", tree_edits=[edit]))
    assert [(row["样本总数"], row["坏样本数"]) for row in result["rows"]] == [(40, 0), (60, 40)]
    assert "含缺失" in result["tree"]["edges"][0]["label"]
    tree = manual_tree_extractor.ManualTreeExtractor(features=["分数"], target="标签", n_jobs=1).fit(frame)
    tree.manual_split(frame, **edit)
    left, right = tree.get_rules()
    expected = frame["分数"].le(1.5) | frame["分数"].isna()
    assert left.predict(frame).tolist() == expected.tolist()
    assert right.predict(frame).tolist() == (~expected).tolist()
    del edit["missing_left"]
    old = strategy_preview(frame, config("binary", tree_edits=[edit]))
    assert [(row["样本总数"], row["坏样本数"]) for row in old["rows"]] == [(20, 0), (80, 40)]
    assert "missing_left" not in old["tree"]["nodes"][0]["split"]


def test_invalid_binary_missing_direction_is_rejected():
    frame = pd.DataFrame({"分数": range(100), "标签": [0] * 45 + [1] * 55})
    edit = {"node": 0, "feature": "分数", "threshold": 20, "missing_left": True}
    for invalid in ({**edit, "missing_left": 1}, {"node": 0, "split_mode": "auto", "missing_left": True}, {"node": 0, "action": "prune", "missing_left": True}):
        with pytest.raises(ValueError, match="missing_left"):
            strategy_preview(frame, config("binary", tree_edits=[invalid]))
    with pytest.raises(ValueError, match="missing_left"):
        strategy_preview(frame, config("multiway", tree_edits=[{"node": 0, "feature": "分数", "thresholds": [20], "missing_left": True}]))
    with pytest.raises(ValueError, match="missing_left"):
        strategy_preview(frame, config("binary", tree_edits=[edit], library_params={"binary_tree": {"missing": -1}}))


@pytest.mark.parametrize(
    "settings",
    [
        {"thresholds": [1.12345678912345, 1.12345678912346], "missing_branch": 1},
        {"thresholds": [], "missing_separate": True},
        {"category_groups": [["甲"], ["乙", "丙"]], "missing_separate": True},
        {"category_groups": [["甲"], [None], ["乙", "丙"]], "missing_separate": True},
        {"category_groups": [["甲"], ["乙", "丙"]], "missing_branch": 0},
    ],
)
def test_manual_multiway_split_replays_exact_cuts_groups_and_missing_route(settings):
    values = [1, 1.123456789123455, 2, None] if "thresholds" in settings else ["甲", "乙", "丙", None]
    frame = pd.DataFrame({"分数": values * 20, "标签": [0, 1, 0, 1] * 20})
    edit = {"feature": "分数", **settings}
    root = replay_split(frame, config("multiway", tree_edits=[{"node": 0, **edit}]))
    assert root["split"] == edit


def test_automatic_multiway_split_round_trips_boolean_categories():
    frame = pd.DataFrame({"分数": pd.Series([True, False, None] * 20, dtype="boolean"), "标签": [0, 1, 1] * 20})
    split = replay_split(frame, config("multiway"))["split"]
    assert all(type(value) is bool for group in split["category_groups"] for value in group)
    assert split["category_groups"][split["missing_branch"]] == [False]


@pytest.mark.parametrize("value", [2**53 + 1, float("inf")])
def test_unsafe_browser_category_preserves_feature_without_rounding(value):
    frame = pd.DataFrame({"分数": pd.Categorical([value, 2] * 30), "标签": [0, 1] * 30})
    split = replay_split(frame, config("multiway"))["split"]
    assert split == {"feature": "分数", "split_mode": "feature", "missing_branch": 0}
