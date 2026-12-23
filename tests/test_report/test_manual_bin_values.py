"""手工切点、类别字面量和缺失归属从原始行独立核对。"""

import numpy as np
import pandas as pd
import pytest

from hscredit.core.binning import OptimalBinning
from hscredit.core.binning.spec import BinSpec
from hscredit.core.rules.rule import Rule
from hscredit.report import feature_bin_stats


@pytest.mark.parametrize("marker", [np.nan, None, pd.NA, "", " "])
@pytest.mark.parametrize("position", [0, 1, 2])
def test_numeric_manual_missing_position_and_exact_boundaries(marker, position):
    frame = pd.DataFrame({"评分": [np.nan, 0, 10, 15, 20, 30], "标签": [1, 0, 0, 1, 1, 0], "余额": [5, 10, 20, 30, 40, 50]})
    splits = [10, 20]
    splits.insert(position, marker)
    expected = [position, 0, 1, 1, 2, 2]
    rules = {"评分": splits}
    separate = feature_bin_stats(frame, "评分", target="标签", rules=rules, return_binner=True, n_jobs=1)[0]
    assert separate.set_index("分箱")["样本总数"].to_dict() == {-1: 1, 0: 1, 1: 2, 2: 2}
    table, exported, fitted = feature_bin_stats(frame, "评分", target="标签", rules=rules, missing_separate=False, return_rules=True, return_binner=True, n_jobs=1)
    assert pd.isna(exported["评分"][position])
    assert fitted["评分"].transform(frame[["评分"]])["评分"].tolist() == expected
    fixed = OptimalBinning(user_splits=rules, user_splits_fixed={"评分": [True, True]}, min_bin_size=1, n_jobs=1)
    assert fixed.fit_transform(frame[["评分"]], frame["标签"])["评分"].tolist() == expected
    weighted = feature_bin_stats(frame, "评分", target="标签", rules=splits, missing_separate=False, amount="余额", return_binner=True, n_jobs=1)[0]
    for code, sample in frame.groupby(pd.Series(expected)):
        row = table.set_index("分箱").loc[code]
        assert row["样本总数"] == len(sample)
        assert row["坏样本数"] == sample["标签"].sum()
        assert weighted.set_index("分箱").loc[code, "样本总数"] == sample["余额"].sum()


def test_manual_categories_distinguish_missing_empty_whitespace_and_quotes():
    values = [None, "", " ", "'", '"', "O'Neil", 'a"b', "a'b\"c", "np.nan", "nan", "null", "A,B"]
    frame = pd.DataFrame({"渠道": values, "标签": [1, 0] * 6})
    groups = [[np.nan], [""], [" "], ["'", '"'], ["O'Neil", 'a"b', "a'b\"c"], ["np.nan"], ["nan"], ["null"], ["A,B"]]
    expected = np.array([0, 1, 2, 3, 3, 4, 4, 4, 5, 6, 7, 8])
    table, fitted = feature_bin_stats(frame, "渠道", target="标签", rules=groups, return_binner=True, n_jobs=1)
    labels = table.set_index("分箱")["分箱标签"]
    assert labels.is_unique and all(label.strip() for label in labels)
    assert labels[1] == "空字符串" and labels[2] == "1 个空格"
    assert labels[3] == "',\""
    assert labels[4] == """O'Neil,a"b,a'b"c"""
    assert labels[0] != labels[6]
    assert BinSpec.from_binner(fitted["渠道"], "渠道")[0].label() == "缺失"
    for code, spec in BinSpec.from_binner(fitted["渠道"], "渠道").items():
        np.testing.assert_array_equal(Rule(spec.to_expression()).predict(frame), expected == code)
    np.testing.assert_array_equal(fitted["渠道"].transform(frame[["渠道"]])["渠道"], expected)
    assert table.set_index("分箱")["样本总数"].to_dict() == {i: len(group) for i, group in enumerate(groups)}


def test_combined_missing_and_empty_category_has_one_rule_and_label():
    data = pd.DataFrame({"渠道": [None, "", " ", "A"], "标签": [0, 1, 1, 0]})
    table, binners = feature_bin_stats(data, "渠道", target="标签", rules=[[None, ""], [" ", "A"]], return_binner=True, n_jobs=1)
    spec = BinSpec.from_binner(binners["渠道"], "渠道")[0]
    assert "缺失" in spec.label()
    assert table["样本总数"].tolist() == [2, 2]
    np.testing.assert_array_equal(Rule(spec.to_expression()).predict(data), [True, True, False, False])


def test_manual_missing_label_matches_numeric_and_preserves_literal_missing():
    frame = pd.DataFrame(
        {
            "分数": [np.nan, 1, 2, 3, 4, 5, 6, 7],
            "渠道": [None, "", " ", "'", '"', "missing", "nan", "np.nan"],
            "标签": [1, 0, 1, 0, 1, 0, 1, 0],
        }
    )
    rules = {"分数": [3], "渠道": [[np.nan], [""], [" "], ["'"], ['"'], ["missing"], ["nan"], ["np.nan"]]}
    table, binners = feature_bin_stats(frame, ["分数", "渠道"], rules=rules, target="标签", margins=True, return_binner=True, n_jobs=1)
    for name in rules:
        part = table[table["指标名称"] == name].reset_index(drop=True)
        assert part["分箱标签"].iloc[-2:].tolist() == ["missing", "合计"]
        assert part["样本总数"].iloc[-2:].tolist() == [1, len(frame)]
        assert binners[name].transform(frame[[name]], metric="bins").iloc[0, 0] == "missing"
    labels = table.loc[table["指标名称"] == "渠道", "分箱标签"]
    assert labels.is_unique
    assert {"空字符串", "1 个空格", '"missing"', '"nan"', '"np.nan"'} <= set(labels)
    assert "nan" not in set(labels)


def test_quote_characters_and_backslashes_are_raw_and_distinct_from_empty_text():
    values = ["", '"', '""', "'", "''", '品牌"A"', "O'Neil", "a'b\"c", r"A\B", r"原文\"", " ", "  ", "空字符串", "1 个空格", "missing", '"missing"']
    expected = ["空字符串", *values[1:10], "1 个空格", "2 个空格", '"空字符串"', '"1 个空格"', '"missing"', '""missing""']
    frame = pd.DataFrame({"渠道": values, "标签": [0, 1] * 8})
    rules = {"渠道": [[v] for v in values]}
    table, fitted = feature_bin_stats(frame, "渠道", target="标签", rules=rules, return_binner=True, n_jobs=1)
    assert table["分箱标签"].tolist() == expected
    assert table["分箱标签"].is_unique
    assert fitted["渠道"].export_rules() == rules
    assert fitted["渠道"].transform(frame[["渠道"]], metric="bins")["渠道"].tolist() == expected
    for code, spec in BinSpec.from_binner(fitted["渠道"], "渠道").items():
        if code >= 0:
            assert spec.label() == f"[{expected[code]}]"
            np.testing.assert_array_equal(Rule(spec.to_expression()).predict(frame), np.arange(len(values)) == code)


def test_manual_marker_must_be_unique_and_single_class_can_be_summarized():
    frame = pd.DataFrame({"评分": [np.nan, 1, 2], "标签": [0, 0, 0]})
    for invalid in ([None, 1, ""], [np.nan, 1, np.nan], [[None], [None, "A"]]):
        with pytest.raises(ValueError, match="缺失"):
            feature_bin_stats(frame, "评分", target="标签", rules=invalid, n_jobs=1)
    table = feature_bin_stats(frame, "评分", target="标签", rules=[None, 2], missing_separate=False, n_jobs=1)
    assert table["样本总数"].tolist() == [2, 1]


@pytest.mark.parametrize("splits,expected", [([0, None, 500], 0), ([0, 500, np.nan], 1), ([500, 501, ""], 1), ([0, None], 0)])
def test_missing_assignment_survives_removing_empty_bins(splits, expected):
    frame = pd.DataFrame({"评分": [np.nan, 300, 400, 600, 700, 800]})
    binner = OptimalBinning(method="quantile", user_splits={"评分": splits}, min_n_bins=1, min_bin_size=1, n_jobs=1)
    binner.fit(frame, pd.Series([0, 1] * 3))
    assert binner.transform(frame).iloc[0, 0] == expected
    restored = OptimalBinning().import_rules(binner.export_rules())
    pd.testing.assert_frame_equal(restored.transform(frame), binner.transform(frame))
