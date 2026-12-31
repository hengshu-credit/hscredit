"""按原始行核对字段概况的共用分箱、标签口径和数据集版本。"""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hscredit.web import create_app
from tests.test_platform.test_dataset_targets import DICTIONARY, save, split


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path)) as api:
        yield api


def profile(client, identifier, column, revision=1):
    response = client.get(f"/api/datasets/{identifier}/column-profile", params={"column": column, "revision": revision})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["column"] == column and result["revision"] == revision
    return result


def check_table(table, groups, expected):
    """expected 按原始行写明 0/1/剔除；各箱按记录位置独立计数，不累加箱坏率。"""
    assert sorted(i for indices in groups.values() for i in indices) == list(range(len(expected)))
    rows = {row["分箱标签"]: row for row in table["rows"]}
    assert len(table["rows"]) == len(rows) == len(groups)
    assert rows.keys() == groups.keys()
    total = sum(value is not None for value in expected)
    for row, indices in [(rows[name], indices) for name, indices in groups.items()] + [(table["total"], range(len(expected)))]:
        values = [expected[i] for i in indices if expected[i] is not None]
        good, bad = values.count(0), values.count(1)
        assert (row["样本总数"], row["好样本数"], row["坏样本数"]) == (good + bad, good, bad)
        assert row["样本占比"] == pytest.approx(len(values) / total)
        if values:
            assert row["坏样本率"] == pytest.approx(bad / len(values))
        else:
            assert row["坏样本率"] is None


def test_positive_values_and_second_primary_share_numeric_boundaries(client):
    frame = pd.DataFrame(
        {
            "评分": [0, 0, 2, 2, 4, 4, None, np.inf, -np.inf],
            "状态": ["通过", "拒绝", None, None, "拒绝", "通过", "拒绝", "通过", "拒绝"],
            "复贷": [0, 1, 1, 1, None, None, 0, 0, 1],
        }
    )
    identifier = client.app.state.workspace.add_dataset(frame, "共享切点")["id"]
    raw = profile(client, identifier, "评分")
    assert "target_index" not in raw and "binning" not in raw
    save(client, identifier, {"targets": ["状态", "复贷"], "positive_labels": {"状态": "拒绝", "复贷": 0}, "primary_index": 1})
    result = profile(client, identifier, "评分")
    assert result["target_index"] == 1
    assert [table["name"] for table in result["binning"]] == ["状态", "复贷"]
    assert {key: result[key] for key in raw} == raw
    assert result["invalid"] == 2 and result["missing"] == 1
    # 两个标签分别剔除了整箱 2 和整箱 4，仍须保留同一组切点和零样本箱。
    groups = {"[-inf, 1)": [0, 1], "[1, 3)": [2, 3], "[3, +inf)": [4, 5], "缺失值": [6], "无效值": [7, 8]}
    first, second = result["binning"]
    assert [r["分箱标签"] for r in first["rows"]] == [r["分箱标签"] for r in second["rows"]] == list(groups)
    check_table(first, groups, [0, 1, None, None, 1, 0, 1, 0, 1])
    check_table(second, groups, [1, 0, 0, 0, None, None, 1, 1, 0])


def test_numeric_deciles_come_from_the_whole_column(client):
    frame = pd.DataFrame({"评分": range(20), "FPD": [0, 1] * 10, "附加": [0, 1, None, None] * 5})
    identifier = client.app.state.workspace.add_dataset(frame, "十分位")["id"]
    save(client, identifier, {"targets": ["FPD", "附加"], "primary_index": 1})
    first, second = profile(client, identifier, "评分")["binning"]
    labels = [r["分箱标签"] for r in first["rows"]]
    assert [r["分箱标签"] for r in second["rows"]] == labels
    assert len(labels) == 10
    # 完整的 0..19 在十分位处依次取 1.9、3.8、…、17.1，每个区间包含两个整数。
    bounds = [-np.inf, *(1.9 * i for i in range(1, 10)), np.inf]
    for i, label in enumerate(labels):
        assert [float(edge) for edge in label[1:-1].split(",")] == pytest.approx(bounds[i : i + 2])
    groups = {label: [i * 2, i * 2 + 1] for i, label in enumerate(labels)}
    check_table(first, groups, [0, 1] * 10)
    check_table(second, groups, [0, 1, None, None] * 5)


@pytest.mark.parametrize(
    "op,names,seven,three",
    [
        (">", ["MOB1_7+", "MOB1_3+"], [0, 0, None, None, None, None, 1, None], [0, 0, None, None, 1, 1, 1, None]),
        (">=", ["MOB1>=7", "MOB1>=3"], [0, 0, None, None, None, 1, 1, None], [0, 0, None, 1, 1, 1, 1, None]),
    ],
)
def test_overdue_thresholds_drop_grey_rows_independently(client, op, names, seven, three):
    frame = pd.DataFrame({"渠道": ["甲", "乙"] * 4, "MOB1": [-1, 0, 1, 3, 4, 7, 8, None]})
    identifier = client.app.state.workspace.add_dataset(frame, "逾期阈值")["id"]
    save(client, identifier, {"tag": "MOB1", "operator": op, "dpd": [7, 3], "del_grey": True, "primary_index": 1})
    result = profile(client, identifier, "渠道")
    assert result["target_index"] == 1 and result["rows"] == len(frame)
    assert [item["name"] for item in result["binning"]] == names
    groups = {"甲": [0, 2, 4, 6], "乙": [1, 3, 5, 7]}
    for table, expected in zip(result["binning"], [seven, three]):
        check_table(table, groups, expected)


@pytest.mark.parametrize(
    "column,values,kind,labels",
    [
        ("渠道", ["合计", "合计", "缺失值", "缺失值", None, None], "category", ["「合计」", "「缺失值」"]),
        ("是否复贷", pd.Series([True, True, False, False, None, None], dtype="boolean"), "boolean", ["真", "假"]),
        ("放款时间", pd.to_datetime(["2025-01-01", "2025-01-01", "2025-01-05", "2025-01-05", None, None]), "date", ["2025-01-01", "2025-01-05"]),
    ],
)
def test_typed_bins_keep_feature_missing_and_dictionary_order(client, column, values, kind, labels):
    frame = pd.DataFrame({column: values, "FPD": [0, 1, 0, None, 1, 1], "MOB1": [8, 7, 9, 0, None, 0]})
    identifier = client.app.state.workspace.add_dataset(frame, "字典标签")["id"]
    save(client, identifier, DICTIONARY)
    result = profile(client, identifier, column)
    assert result["kind"] == kind and result["missing"] == 2
    assert result["target_index"] == 1
    assert [entry["name"] for entry in result["binning"]] == ["首期", "长逾期"]
    groups = {labels[0]: [0, 1], labels[1]: [2, 3], "缺失值": [4, 5]}
    # 字典定义中缺失的目标按负类处理，字段自身的缺失则留在缺失箱。
    check_table(result["binning"][0], groups, [0, 1, 0, 0, 1, 1])
    check_table(result["binning"][1], groups, [1, 0, 1, 0, 0, 0])


def test_category_tail_is_shared_even_if_the_primary_excludes_it(client):
    frequent = [f"类别{i}" for i in range(12)]
    frame = pd.DataFrame({"渠道": frequent * 2 + ["尾一", "尾二", None], "FPD": [0, 1] * 12 + [None, None, 0], "复贷": [0] * 12 + [1] * 12 + [1, 0, 1]})
    identifier = client.app.state.workspace.add_dataset(frame, "长尾")["id"]
    save(client, identifier, {"targets": ["FPD", "复贷"]})
    groups = {name: [i, i + 12] for i, name in enumerate(frequent)}
    groups.update({"其余类别（合计）": [24, 25], "缺失值": [26]})
    first, second = profile(client, identifier, "渠道")["binning"]
    check_table(first, groups, [0, 1] * 12 + [None, None, 0])
    check_table(second, groups, frame["复贷"].tolist())


def test_child_inherits_can_override_and_returns_to_parent_on_clear(client):
    frame = pd.DataFrame({"序号": range(40), "渠道": ["甲", "乙"] * 20, "FPD": [0, 0, 0, 1] * 10})
    workspace = client.app.state.workspace
    parent = workspace.add_dataset(frame, "父样本")["id"]
    save(client, parent, {"targets": ["FPD"]})
    tree = split({"type": "dataset", "name": "训练"}, {"type": "dataset", "name": "测试"})
    response = client.post(f"/api/datasets/{parent}/split-tree/apply", json={"expected_revision": 1, "tree": tree})
    assert response.status_code == 200, response.text
    child, sibling = [item["id"] for item in response.json()["datasets"]]
    selected = workspace.read_dataset(child, columns=["序号"])["序号"].tolist()
    assert len(selected) == 20
    groups = {name: [i for i, pos in enumerate(selected) if frame.loc[pos, "渠道"] == name] for name in ("甲", "乙")}
    expected = frame.loc[selected, "FPD"].tolist()
    original = profile(client, child, "渠道")
    other = profile(client, sibling, "渠道")
    check_table(original["binning"][0], groups, expected)
    save(client, child, {"targets": ["FPD"], "positive_labels": {"FPD": 0}})
    check_table(profile(client, child, "渠道")["binning"][0], groups, [1 - y for y in expected])
    assert profile(client, sibling, "渠道") == other
    save(client, child, None)
    assert profile(client, child, "渠道") == original
    save(client, parent, None)
    assert "binning" not in profile(client, child, "渠道")
    assert client.get("/api/jobs").json() == []


def test_historical_snapshot_stays_unbound_and_empty_target_has_no_rates(client):
    workspace = client.app.state.workspace
    frame = pd.DataFrame({"渠道": ["甲", "乙"] * 4, "FPD": [0, 1] * 4, "空标签": [np.nan] * 8})
    identifier = workspace.add_dataset(frame, "历史版本")["id"]
    old = profile(client, identifier, "渠道")
    workspace.replace_dataset(identifier, frame.assign(渠道="新"), expected_revision=1, processing={"description": "更新渠道"})
    save(client, identifier, {"targets": ["FPD", "空标签"], "primary_index": 1})
    assert profile(client, identifier, "渠道", revision=1) == old
    current = profile(client, identifier, "渠道", revision=2)
    assert current["target_index"] == 1
    first, empty = current["binning"]
    check_table(first, {"新": list(range(8))}, [0, 1] * 4)
    assert empty == {"name": "空标签", "rows": [], "total": {"样本总数": 0, "好样本数": 0, "坏样本数": 0, "坏样本率": None}}
    save(client, identifier, {"targets": ["空标签"]})
    assert profile(client, identifier, "渠道", revision=2)["binning"] == [empty]
