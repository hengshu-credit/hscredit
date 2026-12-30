"""复用树图后端的多叉分支、布局与多分类分布验证。"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from hscredit import MultiwayTreeExtractor, plot_tree
from hscredit.core.viz.tree_plots import _extract_tree_data, _reingold_tilford_layout


@pytest.mark.parametrize("multiclass", [False, True])
def test_all_backends_keep_every_branch_and_class_label(multiclass):
    labels = ["正常", "逾期", "结清"] if multiclass else [0, 1, 0]
    data = pd.DataFrame({"类型": ['A"类别', "B", "C"] * 30, "target": labels * 30})
    tree = MultiwayTreeExtractor(max_depth=2).fit(data)
    tree.manual_split(feature="类型", category_groups=[['A"类别'], ["B"], ["C"]])
    adapted = _extract_tree_data(tree)
    assert len(adapted["nodes"]) == 4 and len(adapted["edges"]) == 3
    positions = _reingold_tilford_layout(adapted["nodes"], adapted["edges"])
    child_x = [positions[child][0] for child in tree.nodes_[0].children]
    assert child_x == sorted(child_x) and len(set(child_x)) == 3
    assert positions[0][0] == pytest.approx(np.mean([child_x[0], child_x[-1]]))
    figure = plot_tree(tree)
    texts = [text.get_text() for ax in figure.axes for text in ax.texts]
    assert any("或缺失" in text for text in texts)
    if multiclass:
        assert all(label in texts for label in labels)
    plt.close(figure)
    chart = plot_tree(tree, backend="pyecharts")
    options = json.loads(chart.dump_options())
    assert len(options["series"][0]["links"]) == 3
    source = plot_tree(tree, backend="graphviz").source
    assert source.count(" -> ") == 3
    assert '\\"' in source
    if multiclass:
        assert all(label in source for label in labels)


@pytest.mark.parametrize("categorical", [False, True])
def test_separate_missing_has_its_own_edge_in_every_backend(categorical):
    values = ["A", "B", None] if categorical else [0.5, 1.5, np.nan]
    data = pd.DataFrame({"特征": values * 10, "target": [0, 1, 1] * 10})
    tree = MultiwayTreeExtractor(max_depth=1).fit(data)
    kwargs = {"category_groups": [["A"], [np.nan], ["B"]]} if categorical else {"thresholds": [1.0]}
    tree.manual_split(feature="特征", missing_separate=True, **kwargs)
    adapted = _extract_tree_data(tree)
    assert len(adapted["edges"]) == 3
    assert sum(edge["label"] == "缺失" for edge in adapted["edges"]) == 1
    figure = plot_tree(tree)
    assert "缺失" in [text.get_text() for ax in figure.axes for text in ax.texts]
    plt.close(figure)
    options = json.loads(plot_tree(tree, backend="pyecharts").dump_options())
    assert len(options["series"][0]["links"]) == 3
    source = plot_tree(tree, backend="graphviz").source
    assert source.count(" -> ") == 3 and "缺失" in source


def test_future_missing_label_follows_leftmost_branch_without_training_missing():
    data = pd.DataFrame({"评分": [0.5] * 10 + [1.5] * 30, "target": [0] * 10 + [1] * 30})
    tree = MultiwayTreeExtractor(max_depth=1).fit(data)
    adapted = _extract_tree_data(tree)
    edges = adapted["edges"]
    positions = _reingold_tilford_layout(adapted["nodes"], edges)
    missing_edges = [edge for edge in edges if "或缺失" in edge["label"]]
    assert len(missing_edges) == 1
    missing_leaf = missing_edges[0]["target"]
    assert positions[missing_leaf][0] == min(positions[edge["target"]][0] for edge in edges)
    assert tree.apply(pd.DataFrame({"评分": [np.nan]})).tolist() == [missing_leaf]


@pytest.mark.parametrize("categorical", [False, True])
def test_two_populated_missing_branches_share_plot_preview_and_rule_labels(categorical):
    from hscredit.web.tree_preview import tree_preview

    values = ["甲", "乙", None] if categorical else [1.0, 2.0, np.nan]
    data = pd.DataFrame({"x": values * 10, "target": [0, 1, 1] * 10})
    tree = MultiwayTreeExtractor(feature_map={"x": "字段"}, n_jobs=1).fit(data)
    options = {"category_groups": [["甲", "乙"]]} if categorical else {"thresholds": []}
    tree.manual_split(feature="x", missing_separate=True, **options)
    for view in (_extract_tree_data(tree), tree_preview(tree, "multiway")):
        assert view["nodes"][0]["condition"] == "字段 是否缺失"
        assert view["nodes"][0]["missing_only"] is True
        assert [edge["label"] for edge in view["edges"]] == ["非缺失", "缺失"]
    figure = plot_tree(tree)
    try:
        assert {"字段 是否缺失", "非缺失", "缺失"} <= {text.get_text() for ax in figure.axes for text in ax.texts}
    finally:
        plt.close(figure)
    assert tree.get_rule_table()["指标含义"].tolist() == ["全部样本", "x: 非缺失", "x: 缺失"]
    assert tree.get_node_table()["分支条件"].tolist() == ["全部样本", "非缺失", "缺失"]
    if categorical:
        probe = pd.DataFrame({"x": ["甲", "新类别", None]})
        assert tree.get_rules()[0].predict(probe).tolist() == [True, True, False]


@pytest.mark.parametrize("reversed_order", [False, True])
def test_empty_or_reversed_missing_group_keeps_category_details(reversed_order):
    values = ["甲", "乙", None] if reversed_order else ["甲", "乙", "乙"]
    data = pd.DataFrame({"x": values * 10, "target": [0, 1, 1] * 10})
    tree = MultiwayTreeExtractor(n_jobs=1).fit(data)
    groups = [[None], ["甲", "乙"]] if reversed_order else [["甲", "乙"]]
    tree.manual_split(feature="x", category_groups=groups, missing_separate=True)
    view = _extract_tree_data(tree)
    assert not view["nodes"][0].get("missing_only")
    route = int(reversed_order)
    assert view["edges"][route]["label"] == "[甲, 乙] 或未知类别"
    assert tree.get_rules()[route].description == "x: [甲, 乙] 或未知类别"
