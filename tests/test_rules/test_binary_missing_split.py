"""手工二叉树按缺失与非缺失分裂，两个子节点均可继续编辑。"""

import numpy as np
import pandas as pd
import pytest

from hscredit.report.mining import DecisionTreeAnalyzer, ManualTreeExtractor, manual_tree_extractor


@pytest.mark.skipif(not manual_tree_extractor._SKLEARN_NATIVE_MISSING, reason="含缺失值的训练集需要 sklearn 原生支持")
@pytest.mark.parametrize("dtype", ["float64", "Int64", "Float64"])
def test_split_missing_then_edit_both_children(dtype):
    data = pd.DataFrame(
        {
            "评分": pd.Series([1, 2, 3, 4, None, None, None, None], dtype=dtype),
            "次数": [0, 1, 0, 1, 0, 1, 0, 1],
            "target": [0, 0, 1, 0, 1, 0, 1, 1],
        }
    )
    tree = ManualTreeExtractor(min_samples_split=2, min_samples_leaf=1, n_jobs=1).fit(data)
    tree.manual_split(data, feature="评分", missing_separate=True)
    observed, missing = tree.get_rules()
    assert observed.expr == "评分.notna()" and missing.expr == "评分.isna()"
    assert (observed.description, missing.description) == ("评分 非缺失", "评分 缺失")
    assert tree.edit_history_[-1]["切分点"] == []
    assert tree.edit_history_[-1]["操作"] == "仅按缺失与非缺失分裂"
    np.testing.assert_array_equal(observed.predict(data), data["评分"].notna())
    np.testing.assert_array_equal(missing.predict(data), data["评分"].isna())

    tree.manual_split(data, node=1, feature="评分", threshold=2)
    tree.manual_split(data, node=2, feature="次数", threshold=0)
    # 原始行号独立核对，覆盖等于阈值、缺失样本不回流及两侧继续分裂。
    groups = sorted(tuple(data.index[rule.predict(data)]) for rule in tree.get_rules())
    assert groups == [(0, 1), (2, 3), (4, 6), (5, 7)]
    table = tree.get_rule_table(leaf_only=True)
    assert table["样本总数"].tolist() == [2] * 4
    assert sorted(table["坏样本数"]) == [0, 1, 1, 2]


@pytest.mark.skipif(not manual_tree_extractor._SKLEARN_NATIVE_MISSING, reason="需要 sklearn 原生缺失路由")
def test_nullable_binary_fit_and_prediction_keep_missing_values():
    data = pd.DataFrame({"评分": pd.Series([1, 2, pd.NA] * 10, dtype="Int64"), "次数": [1, 2, 1] * 10, "target": [0, 0, 1] * 10})
    tree = DecisionTreeAnalyzer(max_depth=1, min_samples_leaf=1, min_samples_split=2, n_jobs=1).fit(data)
    np.testing.assert_array_equal(tree.predict(data), data["target"])
    np.testing.assert_array_equal(tree.predict_proba(data)[:, 1], data["target"])
    for node, rule in zip(tree.get_leaf_node_ids(), tree.get_rules()):
        np.testing.assert_array_equal(tree.apply(data) == node, rule.predict(data))
    assert data["评分"].isna().sum() == 10


def test_missing_split_after_ancestor_already_excluded_missing():
    data = pd.DataFrame({"评分": [1, 2, 3, 4], "target": [0, 0, 1, 1]})
    tree = ManualTreeExtractor(n_jobs=1).fit(data)
    tree.manual_split(data, feature="评分", threshold=2)
    tree.manual_split(data, node=1, feature="评分", missing_separate=True)
    future = pd.DataFrame({"评分": [1, 2, 3, 4, np.nan]})
    leaves = tree.get_rules()
    assert [tuple(future.index[r.predict(future)]) for r in leaves] == [(2, 3, 4), (0, 1), ()]
    assert all("inf" not in r.description and "1e309" not in r.expr for r in leaves)


def test_empty_missing_branch_accepts_future_nulls():
    data = pd.DataFrame({"评分": [1, 2, 3, 4], "target": [0, 0, 1, 1]})
    tree = ManualTreeExtractor(min_samples_split=2, min_samples_leaf=1, n_jobs=1).fit(data)
    tree.manual_split(data, feature="评分", missing_separate=True)
    assert tree.get_rule_table(leaf_only=True)["样本总数"].tolist() == [4, 0]
    future = pd.DataFrame({"评分": pd.Series([1, pd.NA, 3], dtype="Int64")})
    observed, missing = tree.get_rules()
    assert observed.predict(future).tolist() == [True, False, True]
    assert missing.predict(future).tolist() == [False, True, False]


@pytest.mark.parametrize(
    "fill, options, message",
    [
        (None, {"feature": "评分", "threshold": 0}, "阈值|threshold"),
        (None, {}, "特征|字段|feature"),
        (None, {"feature": "评分", "missing_left": False}, "missing_left|方向"),
        (-999, {"feature": "评分"}, "填充|missing"),
        (None, {"feature": "评分", "missing_separate": 1}, "布尔"),
    ],
)
def test_invalid_missing_split_preserves_tree(fill, options, message):
    data = pd.DataFrame({"评分": [1, 2, 3, 4], "target": [0, 0, 1, 1]})
    tree = ManualTreeExtractor(missing=fill, min_samples_split=2, min_samples_leaf=1, n_jobs=1).fit(data)
    tree.manual_split(data, feature="评分", threshold=2)
    before = tree.get_rule_table()
    history = tree.edit_history_.copy()
    with pytest.raises(ValueError, match=message):
        tree.manual_split(data, **{"missing_separate": True, **options})
    pd.testing.assert_frame_equal(tree.get_rule_table(), before)
    assert tree.edit_history_ == history
