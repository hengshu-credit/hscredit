"""逐行核对 Web 多叉手工分裂的缺失路由与底层分箱器的边界约定。"""

import numpy as np
import pandas as pd
import pytest

from hscredit import MultiwayTreeExtractor, OptimalBinning
from hscredit.web.tree_preview import tree_preview
from hscredit.web.workflows import apply_tree_edits, fit_tree


@pytest.mark.parametrize("marker", [None, 0, 1, 2, 3])
def test_web_trailing_marker_is_dedicated_and_python_marker_remains_positional(marker):
    # 不在切点上的普通值可直接比较；等于切点时保留多叉树原有的右闭边界。
    frame = pd.DataFrame({"分数": [0, 1.5, 3, 13, np.nan] * 10, "标签": [0, 0, 1, 1, 1] * 10})
    cuts = [1, 2, 12]
    edit = {"node": 0, "feature": "分数", "thresholds": cuts}
    if marker is None:
        edit["missing_separate"] = True
    else:
        cuts.insert(marker, None)
    binner = OptimalBinning(method="quantile", user_splits={"分数": cuts}, user_splits_fixed=True, max_n_bins=4, min_n_bins=1, min_bin_size=None, n_jobs=1).fit(frame[["分数"]], frame["标签"])
    tree = fit_tree(frame, ["分数"], "标签", mode="multiway", depth=2, minimum=len(frame), seed=0, edits=[edit], options={"max_n_bins": 4})
    root = tree.nodes_[0]
    assert len(root.children) == (5 if marker in (None, 3) else 4)
    actual = [root.children.index(key) for key in tree.apply(frame)]
    expected = [0, 1, 2, 3, 4 if marker in (None, 3) else marker] * 10
    assert actual == expected
    # Python 原生 API 中末尾标记仍表示最后一个普通箱。
    original = [0, 1, 2, 3, 4 if marker is None else marker] * 10
    bins = binner.transform(frame, metric="indices")["分数"]
    assert bins.replace(-1, 4).tolist() == original
    direct = MultiwayTreeExtractor(target="标签", max_n_bins=4, min_samples_leaf=len(frame), missing_separate=True, n_jobs=1).fit(frame)
    direct.manual_split(feature="分数", thresholds=cuts)
    assert [direct.nodes_[0].children.index(key) for key in direct.apply(frame)] == original
    for i, rule in enumerate(tree.get_rules()):
        assert rule.predict(frame).tolist() == [j == i for j in expected]
    assert tree.apply(pd.DataFrame({"分数": [1, 2, 12]})).tolist() == list(root.children[:3])


@pytest.mark.parametrize("thresholds", [[None], [""], []])
@pytest.mark.parametrize("explicit", [True, False])
def test_missing_only_shorthand_keeps_both_branches(thresholds, explicit):
    frame = pd.DataFrame({"分数": [1, 2, None, None, 12] * 4, "标签": [0, 0, 1, 0, 1] * 4})
    edit = {"node": 0, "feature": "分数", "thresholds": thresholds}
    if explicit:
        edit["missing_separate"] = True
    tree = fit_tree(frame, ["分数"], "标签", mode="multiway", depth=2, minimum=len(frame), seed=0, edits=[edit])
    graph = tree_preview(tree, "multiway")
    assert [edge["label"] for edge in graph["edges"]] == ["非缺失", "缺失"]
    assert [(node["n_samples"], node["bad_count"]) for node in graph["nodes"]] == [(20, 8), (12, 4), (8, 4)]
    assert tree.get_rules()[1].predict(frame).tolist() == frame["分数"].isna().tolist()


def fit(frame, edits, **options):
    return fit_tree(frame, [name for name in frame if name != "标签"], "标签", mode="multiway", depth=2, minimum=len(frame), seed=0, edits=edits, options={"max_n_bins": 4, **options})


@pytest.mark.parametrize("choice", ["manual", "thresholds"])
@pytest.mark.parametrize("marker", [None, "", "  "])
def test_trailing_marker_and_explicit_separation_match_before_and_after_recuts(choice, marker):
    frame = pd.DataFrame({"分数": [0, 1.5, 3, 13, np.nan] * 10, "标签": [0, 0, 0, 1, 1] * 10})
    base = {"node": 0, "split_mode": choice}
    if choice == "manual":
        base["feature"] = "分数"
    first = {"node": 0, "feature": "分数", "thresholds": [1.5], "missing_branch": 0}
    cuts = [1, 2, 12]
    raw = {**base, "thresholds": [*cuts, marker]}
    tree = fit(frame, [first, raw])
    explicit = fit(frame, [first, {**base, "thresholds": cuts, "missing_separate": True}])
    assert tree_preview(tree, "multiway") == tree_preview(explicit, "multiway")
    root = tree.nodes_[0]
    assert root.missing_separate and root.missing_branch == 4
    assert [root.children.index(key) for key in tree.apply(frame)] == [0, 1, 2, 3, 4] * 10
    assert raw["thresholds"] == [1, 2, 12, marker]
    # 关闭独立缺失后，最优方向可以是最后一个普通分支。回填不能把它变成末尾标记。
    apply_tree_edits(tree, frame, "multiway", [{**base, "thresholds": cuts, "missing_separate": False}])
    root = tree.nodes_[0]
    assert not root.missing_separate and root.missing_branch == 3
    assert [root.children.index(key) for key in tree.apply(frame)] == [0, 1, 2, 3, 3] * 10
    split = tree_preview(tree, "multiway")["nodes"][0]["split"]
    assert split == {"feature": "分数", "thresholds": cuts, "missing_branch": 3}
    replayed = fit(frame, [{"node": 0, **split}])
    assert [replayed.nodes_[0].children.index(key) for key in replayed.apply(frame)] == [0, 1, 2, 3, 3] * 10
    # 旧请求显式指定分支时，保留原有优先级。
    historical = fit(frame, [first, {**raw, "missing_branch": 1}])
    assert historical.nodes_[0].missing_branch == 1 and not historical.nodes_[0].missing_separate


def test_automatic_missing_route_is_local_even_when_tree_default_is_separate():
    frame = pd.DataFrame({"组别": [0] * 6 + [1] * 6, "分数": [0, 1.5, 3, 13, None, None, 0, 1.5, 3, 13, 13, 13], "标签": [0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1]})
    edits = [{"node": 0, "feature": "组别", "thresholds": [0.5], "missing_separate": False}]
    edits.extend({"node": key, "feature": "分数", "thresholds": [1, 2, 12], "missing_separate": False} for key in (1, 2))
    tree = fit(frame, edits, missing_separate=True)
    assert [tree.nodes_[key].missing_branch for key in (1, 2)] == [3, 0]
    assert [len(tree.nodes_[key].children) for key in (1, 2)] == [4, 4]
    probe = pd.DataFrame({"组别": [0, 1], "分数": [np.nan, np.nan]})
    assert tree.apply(probe).tolist() == [tree.nodes_[1].children[3], tree.nodes_[2].children[0]]


def test_legacy_recuts_keep_previous_route_until_explicitly_changed():
    frame = pd.DataFrame({"分数": [0, 1.5, 3, 13, np.nan] * 10, "标签": [0, 0, 0, 1, 1] * 10})
    tree = fit(frame, [{"node": 0, "feature": "分数", "thresholds": [1, 2, 12]}])
    assert not tree.nodes_[0].missing_separate and tree.nodes_[0].missing_branch == 3
    edit = {"node": 0, "split_mode": "thresholds", "thresholds": [1, 2, 12]}
    apply_tree_edits(tree, frame, "multiway", [{**edit, "missing_branch": 1}, edit])
    assert tree.nodes_[0].missing_branch == 1
    apply_tree_edits(tree, frame, "multiway", [{**edit, "missing_separate": False}])
    assert tree.nodes_[0].missing_branch == 3
    for invalid in ({"thresholds": [None, 2, None]}, {"thresholds": [2, None], "missing_separate": "false"}, {"thresholds": [None], "missing_branch": 0}):
        with pytest.raises(ValueError, match="缺失标记|missing_separate|不能指定合并分支"):
            apply_tree_edits(tree, frame, "multiway", [{**edit, **invalid}])
        assert tree.nodes_[0].missing_branch == 3 and tree.nodes_[0].thresholds == (1, 2, 12)
