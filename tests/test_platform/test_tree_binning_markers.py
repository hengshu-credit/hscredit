"""逐行核对 Web 多叉手工分裂与分箱器的缺失路由。"""

import numpy as np
import pandas as pd
import pytest

from hscredit import OptimalBinning
from hscredit.web.tree_preview import tree_preview
from hscredit.web.workflows import fit_tree


@pytest.mark.parametrize("marker", [None, 0, 1, 2, 3])
def test_manual_numeric_missing_bucket_matches_binner(marker):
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
    assert len(root.children) == (5 if marker is None else 4)
    actual = [root.children.index(key) for key in tree.apply(frame)]
    expected = [0, 1, 2, 3, 4 if marker is None else marker] * 10
    assert actual == expected
    bins = binner.transform(frame, metric="indices")["分数"]
    assert bins.replace(-1, 4).tolist() == expected
    for i, rule in enumerate(tree.get_rules()):
        assert rule.predict(frame).tolist() == [j == i for j in expected]
    assert tree.apply(pd.DataFrame({"分数": [1, 2, 12]})).tolist() == list(root.children[:3])


@pytest.mark.parametrize("thresholds", [[None], [""], []])
def test_missing_only_shorthand_keeps_both_branches(thresholds):
    frame = pd.DataFrame({"分数": [1, 2, None, None, 12] * 4, "标签": [0, 0, 1, 0, 1] * 4})
    edit = {"node": 0, "feature": "分数", "thresholds": thresholds}
    if not thresholds:
        edit["missing_separate"] = True
    tree = fit_tree(frame, ["分数"], "标签", mode="multiway", depth=2, minimum=len(frame), seed=0, edits=[edit])
    graph = tree_preview(tree, "multiway")
    assert [edge["label"] for edge in graph["edges"]] == ["非缺失", "缺失"]
    assert [(node["n_samples"], node["bad_count"]) for node in graph["nodes"]] == [(20, 8), (12, 4), (8, 4)]
    assert tree.get_rules()[1].predict(frame).tolist() == frame["分数"].isna().tolist()
