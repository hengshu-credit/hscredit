"""验证不同版本的特征字典批量展开及行列对齐。"""

import warnings

import numpy as np
import pandas as pd
import pytest

import hscredit  # noqa: F401


def test_expand_features_combines_versions_without_fragmentation():
    old = {f"v{i}": str(i) for i in range(120)}
    new = {f"v{i}": i + 0.5 for i in range(100, 180)}
    records = [None, old, new, {}, {"v100": pd.NA, "later": None}]
    index = pd.Index([5, 2, 5, 9, 1], name="申请")
    source = pd.DataFrame({"v100": -1, "features": records, "申请人": list("abcde")}, index=index)
    keys = list(dict.fromkeys([*old, *new, "later"]))
    expected_values = {k: [np.nan, float(old.get(k, np.nan)), float(new.get(k, np.nan)), np.nan, np.nan] for k in keys}
    expected = pd.DataFrame({**source.to_dict("series"), **expected_values}, index=index)

    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.PerformanceWarning)
        result = source.expand_features()
        pd.testing.assert_frame_equal(result, expected)
        pd.testing.assert_frame_equal(result.expand_features(), expected)
    assert source.columns.tolist() == ["v100", "features", "申请人"]
    assert source["v100"].eq(-1).all()


@pytest.mark.parametrize("records", [[], [None, np.nan, pd.NA, {}]])
def test_expand_empty_feature_column(records):
    frame = pd.DataFrame({"特征": records})
    pd.testing.assert_frame_equal(frame.expand_features(column="特征"), frame)


@pytest.mark.parametrize(
    ("record", "error", "message"),
    [({"值": "无效"}, ValueError, "第 2 行的特征 '值'"), ([], TypeError, "必须是字典"), ({"features": 3}, ValueError, "与原字典列同名")],
)
def test_expand_invalid_record(record, error, message):
    frame = pd.DataFrame({"features": [{"有效": 2}, record]})
    with pytest.raises(error, match=message):
        frame.expand_features()
    assert frame.columns.tolist() == ["features"]
