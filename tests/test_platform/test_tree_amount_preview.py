"""独立按原始行核对树图的订单、金额和风险拒绝比。"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hscredit.web import create_app
from hscredit.web.server import JobRequest
from hscredit.web.workflows import strategy_preview


def config(mode, field="分数", *, amount="放款金额", edits=None):
    split = {"threshold": 2} if mode == "binary" else {"thresholds": [2], "missing_branch": 1}
    return JobRequest(
        kind="strategy",
        workflow=True,
        strategy_mode=mode,
        tree_node_order="level",
        dataset_id="sample",
        features=[field],
        target="FPD",
        amount=amount,
        tree_min_samples=1000,
        library_params={"binary_tree": {"missing": 99}} if mode == "binary" else {},
        tree_edits=[{"node": 0, "feature": field, **split}] if edits is None else edits,
    ).dict()


def sample():
    return pd.DataFrame({"分数": [1, 2, 3, 4, 5, None], "FPD": [1, 0, 1, 0, 0, 0], "放款金额": [60, 10, 5, 5, 10, 10]}, index=range(10, 16))


@pytest.mark.parametrize("mode", ["binary", "multiway"])
def test_amount_preview_same_tree_and_primary_label(mode):
    frame = sample()
    frame.loc[16] = [1, None, 500]  # 主标签无效，不进入任一分母。
    result = strategy_preview(frame, config(mode))
    assert result["excluded"] == 1
    graph = result["tree"]
    assert graph["edges"] == strategy_preview(frame, config(mode, amount=None))["tree"]["edges"]
    root, left, right = graph["nodes"]
    assert root["risk_reject_ratio"] is None and root["amount"]["risk_reject_ratio"] is None
    assert [n["risk_reject_ratio"] for n in (left, right)] == pytest.approx([0.75, -0.75])
    # 订单坏率 2/6，金额坏率 65/100。拒绝左支后剩余金额 30，其中坏金额 5。
    assert [n["amount"]["risk_reject_ratio"] for n in (left, right)] == pytest.approx([290 / 273, -290 / 273])
    assert [(n["amount"]["n_samples"], n["amount"]["good_count"], n["amount"]["bad_count"]) for n in (root, left, right)] == [(100, 35, 65), (70, 10, 60), (30, 25, 5)]
    assert left["amount"]["sample_pct"] == pytest.approx(0.7)
    assert left["amount"]["bad_rate"] == pytest.approx(6 / 7)
    assert left["amount"]["lift"] == pytest.approx((6 / 7) / 0.65)
    assert left["amount"]["gini"] == pytest.approx(12 / 49)
    assert [node["amount"]["risk"] for node in graph["nodes"]] == pytest.approx([0, 1, -1])
    assert [n["amount"]["fill_color"] for n in (left, right)] == ["#FCC8C7", "#BEC4F8"]
    assert result["tree"]["nodes"][0]["missing_count"] == 1


@pytest.mark.parametrize("mode", ["binary", "multiway"])
def test_amount_ones_zero_empty_and_full_rejection(mode):
    frame = sample()
    original = strategy_preview(frame, config(mode, amount=None))["tree"]
    unit = strategy_preview(frame.assign(放款金额=1), config(mode))["tree"]
    for card, plain in zip(unit["nodes"], original["nodes"]):
        assert "amount" not in plain
        assert {key: value for key, value in card.items() if key != "amount"} == plain
        assert card["amount"] == {key: plain[key] for key in card["amount"]}
    funded = frame.assign(放款金额=[30, 70, 0, 0, 0, 0])
    root, left, right = strategy_preview(funded, config(mode))["tree"]["nodes"]
    assert left["amount"]["risk_reject_ratio"] is None
    assert left["risk_reject_ratio"] == pytest.approx(0.75)
    assert right["n_samples"] == 4 and right["amount"]["n_samples"] == 0
    assert right["amount"]["risk_reject_ratio"] == 0
    empty = {"threshold": 100} if mode == "binary" else {"thresholds": [100], "missing_branch": 0}
    graph = strategy_preview(frame, config(mode, edits=[{"node": 0, "feature": "分数", **empty}]))["tree"]
    _, full, unused = graph["nodes"]
    assert full["risk_reject_ratio"] is None and full["amount"]["risk_reject_ratio"] is None
    assert unused["n_samples"] == unused["amount"]["n_samples"] == 0
    assert unused["risk_reject_ratio"] == unused["amount"]["risk_reject_ratio"] == 0
    zero = strategy_preview(frame.assign(放款金额=0), config(mode, edits=[]))["tree"]
    (only,) = zero["nodes"]
    assert only["amount"]["risk_reject_ratio"] is None
    assert all(only["amount"][key] == 0 for key in ("n_samples", "bad_count", "good_count", "bad_rate", "sample_pct", "lift", "gini"))
    json.dumps([zero, graph, unit], allow_nan=False)


@pytest.mark.parametrize("invalid", [-1.0, np.nan, np.inf, "无效金额", "100"])
def test_invalid_amounts_are_rejected(invalid):
    frame = sample().astype({"放款金额": "object"})
    frame.loc[10, "放款金额"] = invalid
    with pytest.raises(ValueError, match="金额"):
        strategy_preview(frame, config("multiway"))


def test_amounts_follow_category_group_then_explicit_missing_and_primary_selection(tmp_path):
    frame = pd.DataFrame({"渠道": ["甲", "乙", None, "乙", None, "甲"], "分数": [1, 3, 1, None, None, 4], "FPD": [0, 1, 0, 0, 1, 1], "放款金额": [1, 2, 4, 8, 16, 32]})
    edits = [{"node": 0, "feature": "渠道", "category_groups": [["甲"], ["乙"]], "missing_branch": 1}, {"node": 2, "feature": "分数", "split_mode": "missing"}]
    request = config("multiway", "渠道", edits=edits)
    request.update(features=["渠道", "分数"], target={"标签一": {"field": "FPD"}, "标签二": {"field": "FPD", "operator": "==", "value": 0}}, primary_index=1, library_params={"tree_report": {"leaf_only": True}})
    with TestClient(create_app(tmp_path)) as client:
        request["dataset_id"] = client.app.state.workspace.add_dataset(frame, "拟合")["id"]
        response = client.post("/api/strategy-preview", json=request)
        assert response.status_code == 200, response.text
        result = response.json()
        assert client.get("/api/jobs").json() == []
    assert len(result["nodes"]) == 3
    assert [(node["amount"]["n_samples"], node["amount"]["bad_count"]) for node in result["tree"]["nodes"]] == [(63, 13), (33, 1), (30, 12), (6, 4), (24, 8)]


@pytest.mark.parametrize("mode", ["binary", "multiway"])
def test_amount_tree_recomputed_from_workbook_rows(mode):
    field = "衡枢鉴真分老客版"
    path = Path(__file__).resolve().parents[2] / "examples" / "hscredit_yyp.xlsx"
    if path.exists():
        frame = pd.read_excel(path, usecols=[field, "放款金额", "FPD"])
    else:
        values = np.arange(1, 201)
        frame = pd.DataFrame({field: values / 1000, "放款金额": values / 10, "FPD": (values % 7 == 0).astype(int)})
    edits = []
    for node, cut in [(0, 0.1), (2, 0.15), (1, 0.05)]:
        edits.append({"node": node, "feature": field, **({"threshold": cut} if mode == "binary" else {"thresholds": [cut]})})
    graph = strategy_preview(frame, config(mode, field, edits=edits))["tree"]
    x, weights, bad = frame[field], frame["放款金额"], frame["FPD"].eq(1)
    left = [x <= 0.05, (x > 0.05) & (x <= 0.10)]
    right = [(x > 0.10) & (x <= 0.15), x > 0.15]
    masks = [x.notna(), x <= 0.1, x > 0.1, *(right + left if mode == "binary" else left + right)]
    assert len(graph["nodes"]) == len(masks)
    for node in graph["nodes"]:
        mask = masks[node["node_id"]]
        for measure, weight in ((node, pd.Series(1, index=frame.index)), (node["amount"], weights)):
            total, hit = weight.sum(), weight[mask].sum()
            base, rate = weight[bad].sum() / total, weight[mask & bad].sum() / hit
            assert measure["n_samples"] == pytest.approx(hit)
            assert measure["bad_count"] == pytest.approx(weight[mask & bad].sum())
            assert measure["sample_pct"] == pytest.approx(hit / total)
            assert measure["bad_rate"] == pytest.approx(rate)
            assert measure["lift"] == pytest.approx(rate / base)
            if node["node_id"] == 0:
                assert measure["risk_reject_ratio"] is None
            else:
                remaining = weight[~mask & bad].sum() / weight[~mask].sum()
                assert measure["risk_reject_ratio"] == pytest.approx((1 - remaining / base) / (hit / total))
