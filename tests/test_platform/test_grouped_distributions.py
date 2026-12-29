"""从原始行核对数据探索的单字段分组分布、公共坐标与合计。"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from hscredit.web import create_app
from hscredit.web.interactions import interactions


def _groups(dist):
    rows = dist["group_distributions"]
    assert [row["name"] for row in rows] == [row["分组标签"] for row in dist["by_group"]]
    # 所有组逐桶相加必须复现相应的总体分布，包括过滤后目标样本的坏样本数。
    for index, total in enumerate(dist["distribution"]):
        cells = [cell for row in rows for cell in row["counts"] if cell[0] == index]
        assert sum(cell[1] for cell in cells) == total["样本数"]
        if "坏样本" in total:
            assert sum(cell[2] for cell in cells) == total["坏样本"]
    for row, summary in zip(rows, dist["by_group"]):
        assert row["valid"] == summary["有效数"]
        assert row["missing"] == summary["缺失数"]
        assert row["invalid"] == summary["无效数"]
        assert row["valid"] + row["missing"] + row["invalid"] == summary["样本数"]
    for key in ("样本数", "有效数", "缺失数", "无效数"):
        assert sum(row[key] for row in dist["by_group"]) == dist["group_total"][key]
    json.dumps(dist, allow_nan=False)
    return {row["name"]: row for row in rows}


def test_shared_numeric_edges_keep_maximum_missing_groups_and_bad_counts():
    frame = pd.DataFrame({"评分": [0.0, 4.0, 2.0, np.inf, 1.0, np.nan, 2.0, np.nan], "渠道": list("甲甲乙乙甲丙甲丙"), "标签": [0, 1, 1, 0, 0, 1, 0, 0]}, index=[50, 20, 31, 27, 49, 4, 8, 65])
    view = interactions(frame, ["评分"], "渠道", axis_options={"评分": {"bins": 4}}, outcomes=frame["标签"])
    rows = _groups(view["distributions"][0])
    # 总体区间是 [0,1)、[1,2)、[2,3)、[3,4]，最大值应计入末桶。
    assert rows["甲"]["counts"] == [[0, 1, 0], [1, 1, 0], [2, 1, 0], [3, 1, 1]]
    assert rows["甲"]["five_number"] == [0, 0.75, 1.5, 2.5, 4]
    assert rows["乙"]["counts"] == [[2, 1, 1]]
    assert rows["乙"]["invalid"] == 1
    assert rows["乙"]["five_number"] == [2] * 5
    assert rows["丙"] == {"name": "丙", "valid": 0, "missing": 2, "invalid": 0, "unique": 0, "five_number": [], "counts": []}
    assert view["distributions"][0]["group_total"] == {"样本数": 8, "有效数": 5, "缺失数": 2, "无效数": 1, "均值": 1.8}
    json.dumps(view, allow_nan=False)
    for outcome in (None, frame["标签"]):
        plain = interactions(frame, ["评分"], outcomes=outcome)["distributions"][0]
        assert "group_distributions" not in plain and "by_group" not in plain


def test_common_categories_boolean_and_text_bins():
    frame = pd.DataFrame({"渠道": ["A", "B", "A", "C", "A", None], "启用": pd.array([True, False, None, True, False, None], dtype="boolean"), "备注": ["a", "字", "123", None, "12345", "xxx"], "组": ["甲", "乙", "甲", "乙", "甲", None], "标签": [0, 0, 1, 1, 0, 1]})
    result = interactions(frame, ["渠道", "启用", "备注"], "组", bins=2, kinds={"备注": "text"}, axis_options={"渠道": {"top_n": 1}}, outcomes=frame["标签"])
    category, boolean, text = map(_groups, result["distributions"])
    assert category["甲"]["counts"] == [[0, 3, 1]]
    assert category["乙"]["counts"] == [[1, 2, 1]]
    assert category["（标签缺失）"]["counts"] == [[1, 1, 1]]
    assert boolean["甲"]["counts"] == [[0, 1, 0], [1, 1, 0], [2, 1, 1]]
    assert boolean["（标签缺失）"]["counts"] == [[2, 1, 1]]
    assert text["甲"]["counts"] == [[0, 1, 0], [1, 2, 1]]
    assert text["乙"]["five_number"] == [1] * 5
    assert text["（标签缺失）"]["counts"] == [[1, 1, 1]]
    assert result["distributions"][2]["group_total"]["平均字符数"] == 2.6


def test_nullable_inputs_are_json_safe_with_empty_groups():
    frame = pd.DataFrame({"金额": pd.array([1, 1, None], dtype="Int64"), "评分": pd.array([None] * 3, dtype="Float64"), "组": ["线上", "线下", "线下"]})
    dist, empty = interactions(frame, ["金额", "评分"], "组", bins=2)["distributions"]
    assert _groups(dist)["线上"]["counts"] == [[1, 1]]
    assert _groups(empty)["线下"]["counts"] == []
    assert empty["group_total"]["均值"] is None


def test_sparse_daily_distinct_groups_keep_gaps_without_allocating_empty_cells():
    dates = pd.date_range("2000-01-01", periods=512, freq="19D")
    frame = pd.DataFrame({"日期": dates, "编号": np.arange(len(dates))})
    dist = interactions(frame, ["日期"], "编号", freq="D")["distributions"][0]
    assert len(dist["distribution"]) == 9710
    assert len(dist["group_distributions"]) == len(dates)
    for row in dist["group_distributions"]:
        assert row["counts"] == [[int(row["name"]) * 19, 1]]


def test_time_buckets_preserve_utc_empty_periods_and_original_row_order():
    frame = pd.DataFrame({"日期": ["2025-03-01", "2025-02-01T01:00:00+08:00", None, "2025-01-20", "日期错误", "2025-03-01"], "组": list("甲甲乙乙丙乙"), "标签": [0, 1, 1, 0, 1, 1]}, index=[9, 1, 2, 6, 4, 8])
    result = interactions(frame, ["日期"], "组", kinds={"日期": "date"}, freq="D", axis_options={"日期": {"freq": "M"}}, outcomes=frame["标签"])
    dist = result["distributions"][0]
    assert [r["区间"] for r in dist["distribution"]] == ["2025-01", "2025-02", "2025-03"]
    rows = _groups(dist)
    assert rows["甲"]["counts"] == [[0, 1, 1], [2, 1, 0]]
    assert rows["乙"]["counts"] == [[0, 1, 0], [2, 1, 1]]
    assert rows["丙"]["invalid"] == 1 and not rows["丙"]["counts"]


def test_sparse_counts_use_all_rows_and_keep_target_filter_version(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        workspace = client.app.state.workspace
        day = pd.date_range("2025-01-01", periods=4100)
        data = pd.DataFrame({"评分": np.arange(len(day)), "月份": day, "标签": np.arange(len(day)) % 2})
        identifier = workspace.add_dataset(data, "分组分布")["id"]
        workspace.replace_dataset(identifier, data.head(1), expected_revision=1, processing={"description": "保留一行"})
        url = f"/api/datasets/{identifier}/explore-preview"
        request = {"revision": 1, "features": ["评分"], "group": "月份", "group_time": "%m月", "bins": 2}
        all_rows = client.post(url, json=request).json()
        assert all_rows["sampled"] == 3000
        rows = _groups(all_rows["distributions"][0])
        assert sum(cell[1] for row in rows.values() for cell in row["counts"]) == len(day)
        bad = client.post(url, params={"target": "标签", "population": "bad"}, json={**request, "labels": {"targets": ["标签"]}})
        assert bad.status_code == 200, bad.text
        filtered = _groups(bad.json()["distributions"][0])
        for month in range(1, 13):
            values = data.loc[(day.month == month) & (data["标签"] == 1), "评分"]
            counts = [sum(values < 2050), sum(values >= 2050)]
            assert filtered[f"{month:02d}月"]["counts"] == [[i, n, n] for i, n in enumerate(counts) if n]


def test_workbook_counts_match_independent_row_filters():
    workbook = Path(__file__).resolve().parents[2] / "examples" / "hscredit_yyp.xlsx"
    feature = "衡枢鉴真分老客版"
    if workbook.exists():
        frame = pd.read_excel(workbook, usecols=[feature, "商品类别", "FPD"])
    else:
        # CI 不分发本地工作簿，使用覆盖切点、负数及缺失标签组的确定性样本做同样的逐行核对。
        frame = pd.DataFrame({feature: [-4, -2, -1, 0, 1, 2, 4, np.nan], "商品类别": ["服装", "家电", "家电", None, "家电", None, "服装", "服装"], "FPD": [0, 1, 0, 0, 1, 1, 1, 0]})
    dist = interactions(frame, [feature], "商品类别", bins=4, outcomes=frame["FPD"])["distributions"][0]
    rows = _groups(dist)
    low, high = frame[feature].min(), frame[feature].max()
    labels = frame["商品类别"].astype("string").fillna("（标签缺失）")
    for name, row in rows.items():
        subset = frame[labels == name]
        expected = []
        for i in range(4):
            left = low + i * (high - low) / 4
            right = low + (i + 1) * (high - low) / 4
            values = subset[feature]
            members = subset[(values >= left) & ((values < right) if i < 3 else (values <= high))]
            if len(members):
                expected.append([i, len(members), int(members["FPD"].sum())])
        assert row["counts"] == expected
