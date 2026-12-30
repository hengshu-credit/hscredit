"""核对订单和金额表的节点对应关系、统计分母与过滤口径。"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hscredit.web import create_app
from hscredit.web import workflows
from hscredit.web.server import JobRequest

METRICS = ["样本总数", "样本占比", "好样本数", "坏样本数", "坏样本率", "LIFT值", "坏账改善", "风险拒绝比"]


def config(mode, field="分数", cut=2):
    split = {"threshold": cut} if mode == "binary" else {"thresholds": [cut], "missing_branch": 1}
    options = {"binary_tree": {"missing": 99}} if mode == "binary" else {}
    return JobRequest(kind="strategy", workflow=True, strategy_mode=mode, dataset_id="sample", features=[field], target="FPD", amount="放款金额", tree_min_samples=1000, tree_edits=[{"node": 0, "feature": field, **split}], library_params=options).dict()


@pytest.mark.parametrize("mode", ["binary", "multiway"])
def test_statistics_use_the_same_primary_rows_and_order_filter(mode):
    # 左支按件数坏率高于总体，金额坏率却低于总体。筛选只能用订单口径选一次节点。
    frame = pd.DataFrame({"分数": [1, 2, 3, 4, 5, None, 2], "FPD": [1, 0, 1, 0, 0, 0, None], "放款金额": [1, 90, 40, 1, 1, 1, 500]})
    options = config(mode)
    if mode == "multiway":
        options["tree_edits"].insert(0, {"node": 0, "feature": "分数", "thresholds": [1]})
    left, right = (1, 2) if mode == "binary" else (3, 4)
    result = workflows.strategy_preview(frame, options)
    assert result["excluded"] == 1
    assert [row["节点编号"] for row in result["nodes"]] == [0, left, right]
    assert [(row["节点编号"], row["样本总数"], row["坏样本数"]) for row in result["amount_nodes"]] == [(0, 134, 41), (left, 91, 1), (right, 43, 40)]
    assert result["rows"] == result["nodes"][1:]
    assert result["nodes"][1]["风险拒绝比"] == pytest.approx(0.75)
    assert result["amount_nodes"][1]["坏账改善"] == pytest.approx(1 - (40 / 43) / (41 / 134))
    assert result["amount_nodes"][1]["风险拒绝比"] == pytest.approx((1 - (40 / 43) / (41 / 134)) / (91 / 134))
    assert result["nodes"][0]["风险拒绝比"] is result["amount_nodes"][0]["风险拒绝比"] is None
    assert list(result["amount_nodes"][0]) == ["节点编号", *METRICS]
    assert [key for key in result["nodes"][0] if key in METRICS] == METRICS
    orders = workflows.strategy_preview(frame, {**options, "amount": None})
    assert "amount_nodes" not in orders and orders["nodes"] == result["nodes"]

    params = options["library_params"]
    params["tree_report"] = {"leaf_only": True}
    leaves = workflows.strategy_preview(frame, options)
    assert leaves["nodes"] == result["rows"]
    assert leaves["amount_nodes"] == result["amount_nodes"][1:]
    params.setdefault(mode + "_tree", {})["rule_filter"] = {"metric": "lift", "threshold": 1}
    filtered = workflows.strategy_preview(frame, options)
    assert filtered["nodes"] == [result["nodes"][1]]
    assert filtered["amount_nodes"] == [result["amount_nodes"][1]]
    params[mode + "_tree"]["rule_filter"]["threshold"] = 100
    empty = workflows.strategy_preview(frame, options)
    assert empty["nodes"] == empty["amount_nodes"] == empty["rows"] == []


@pytest.mark.parametrize("mode", ["binary", "multiway"])
def test_statistics_preserve_empty_branches_and_full_rejection(mode):
    frame = pd.DataFrame({"分数": [1, 2, 3], "FPD": [1, 0, 0], "放款金额": [3, 1, 0]})
    result = workflows.strategy_preview(frame, config(mode))
    assert result["nodes"][1]["风险拒绝比"] == pytest.approx(1.5)
    assert result["amount_nodes"][1]["风险拒绝比"] is None
    assert result["amount_nodes"][1]["坏账改善"] == 1
    assert all(result["amount_nodes"][2][key] == 0 for key in METRICS)
    zero = workflows.strategy_preview(frame.assign(放款金额=0), config(mode, cut=100))
    assert zero["nodes"][1]["风险拒绝比"] is None
    assert zero["amount_nodes"][0]["风险拒绝比"] is None
    assert all(row[key] == 0 for row in zero["amount_nodes"][1:] for key in METRICS)
    assert zero["nodes"][2]["样本总数"] == 0


def test_evaluation_target_uses_own_rows_and_primary_rule_selection():
    frame = pd.DataFrame({"分数": [1, 2, 3, 4, 5, None, 2], "FPD": [1, 0, 1, 0, 0, 0, None], "复贷": ["正常", "正常", "逾期", "正常", "逾期", None, "逾期"], "放款金额": [1, 90, 40, 1, 1, 1, 500]})
    options = config("multiway")
    options.update(evaluation_targets=["复贷"], positive_labels={"复贷": "逾期"}, library_params={"multiway_tree": {"rule_filter": {"metric": "lift", "threshold": 1}}})
    result = workflows.strategy_preview(frame, options)
    assert result["node_primary_label"] == "FPD"
    assert [row["节点编号"] for row in result["nodes"]] == [1]
    (extra,) = result["node_labels"]
    assert extra["label"] == "复贷"
    (orders,), (amounts,) = extra["nodes"], extra["amount_nodes"]
    assert list(orders) == list(amounts) == ["节点编号", *METRICS]
    assert orders["节点编号"] == amounts["节点编号"] == 1
    assert orders["样本总数"] == 3 and orders["坏样本数"] == 1
    assert orders["LIFT值"] == pytest.approx((1 / 3) / (3 / 6))
    assert amounts["样本总数"] == 591 and amounts["坏样本数"] == 500
    assert amounts["坏样本率"] == pytest.approx(500 / 591)
    assert amounts["样本占比"] == pytest.approx(591 / 633)
    assert amounts["风险拒绝比"] == pytest.approx((1 - (41 / 42) / (541 / 633)) / (591 / 633))
    options["library_params"]["multiway_tree"]["rule_filter"]["threshold"] = 99
    assert workflows.strategy_preview(frame, options)["node_labels"] == [{"label": "复贷", "nodes": [], "amount_nodes": []}]


@pytest.mark.parametrize("overdue", [True, False])
def test_multiple_labels_follow_user_order_and_independent_valid_rows(tmp_path, overdue):
    frame = pd.DataFrame({"分数": [1, 2, 3, 4, 5, None, 2], "FPD": [1, 0, 1, 0, 0, 0, None], "逾期": [0, 1, 4, 8, None, 20, 2], "放款金额": [1, 90, 40, 1, 1, 1, 500], "未观察": [np.nan] * 7})
    request = config("binary")
    if overdue:
        request.update(target=None, label_mode="overdue", overdue=["逾期"], dpds=[7, 3, 0], primary_index=1, del_grey=True)
        labels = {f"逾期_{days}+": frame["逾期"].gt(days).where(frame["逾期"].eq(0) | frame["逾期"].gt(days)) for days in (3, 7, 0)}
    else:
        request.update(target={"主标签": {"field": "FPD"}, "空标签": {"field": "未观察"}, "副标签": {"field": "逾期", "operator": ">", "value": 7}}, target_order=["副标签", "主标签", "空标签"], primary_index=1)
        labels = {"主标签": frame["FPD"], "副标签": frame["逾期"].gt(7).where(frame["逾期"].notna()), "空标签": frame["未观察"]}
    with TestClient(create_app(tmp_path)) as client:
        request["dataset_id"] = client.app.state.workspace.add_dataset(frame, "多标签")["id"]
        response = client.post("/api/strategy-preview", json=request)
        assert response.status_code == 200, response.text
        result = response.json()
        assert client.get("/api/jobs").json() == []
    assert result["node_primary_label"] == next(iter(labels))
    assert [entry["label"] for entry in result["node_labels"]] == list(labels)[1:]
    left = frame["分数"].le(2)
    for entry, values in zip([result, *result["node_labels"]], labels.values()):
        valid, bad = values.notna(), values.eq(1)
        for key, weights in [("nodes", pd.Series(1, index=frame.index)), ("amount_nodes", frame["放款金额"])]:
            rows = entry[key]
            assert [row["节点编号"] for row in rows] == [0, 1, 2]
            assert rows[0]["风险拒绝比"] is None
            for row, hit in zip(rows, (valid, left & valid, ~left & valid)):
                total = weights[valid].sum()
                assert row["样本总数"] == weights[hit].sum()
                assert row["样本占比"] == pytest.approx(weights[hit].sum() / total if total else 0)
                assert row["坏样本数"] == weights[hit & bad].sum()
    orders = workflows.strategy_preview(frame, {**request, "amount": None})
    assert all("amount_nodes" not in entry for entry in orders["node_labels"])


@pytest.mark.parametrize("mode", ["binary", "multiway"])
def test_workbook_statistics_match_native_table_and_raw_rows(mode, monkeypatch):
    field = "衡枢鉴真分老客版"
    path = Path(__file__).resolve().parents[2] / "examples" / "hscredit_yyp.xlsx"
    if path.exists():
        frame = pd.read_excel(path, usecols=[field, "放款金额", "FPD"])
    else:
        values = np.arange(1, 201)
        frame = pd.DataFrame({field: values / 1000, "放款金额": values / 10, "FPD": (values % 7 == 0).astype(int)})
    fitted = []
    fit = workflows.fit_tree

    def capture(*args, **kwargs):
        fitted.append(fit(*args, **kwargs))
        return fitted[-1]

    monkeypatch.setattr(workflows, "fit_tree", capture)
    result = workflows.strategy_preview(frame, config(mode, field, 0.1))
    (tree,) = fitted
    amount = frame["放款金额"]
    bad = frame["FPD"].eq(1)
    native = tree.get_rule_table(frame, target="FPD", amount="放款金额", round_digits=False).set_index("节点编号")
    masks = [frame[field].notna(), frame[field] <= 0.1, frame[field] > 0.1]
    assert len(result["amount_nodes"]) == len(masks)
    for row, mask in zip(result["amount_nodes"], masks):
        total, hit = amount.sum(), amount[mask].sum()
        base = amount[bad].sum() / total
        assert row["样本总数"] == pytest.approx(hit)
        assert row["坏样本数"] == pytest.approx(amount[mask & bad].sum())
        assert row["坏样本率"] == pytest.approx(amount[mask & bad].sum() / hit)
        if hit < total:
            improvement = 1 - (amount[~mask & bad].sum() / (total - hit)) / base
            assert row["坏账改善"] == pytest.approx(improvement)
            assert row["风险拒绝比"] == pytest.approx(improvement / (hit / total))
        for key in METRICS:
            expected = native.loc[row["节点编号"], key]
            if pd.isna(expected):
                assert row[key] is None
            else:
                assert row[key] == pytest.approx(expected, abs=1e-8)
