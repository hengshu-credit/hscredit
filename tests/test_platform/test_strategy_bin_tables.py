"""按原始订单核对策略分箱的完整指标、多标签有效样本和金额口径。"""

import json
from math import log

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hscredit.web import create_app
from hscredit.web.server import JobRequest
from hscredit.web.workflows import strategy_preview, strategy_workflow


def _sample():
    # 两个标签各有一行缺失，最后一笔 100 元只能计入复贷，首期的对应交叉格为空。
    return pd.DataFrame(
        [
            (1, 1, 1, 0, 1.25),
            (1, 1, 0, 1, 40.75),
            (1, 2, 1, None, 8),
            (2, 2, 0, 0, 25),
            (2, 2, 1, 1, 4),
            (1, None, 0, 1, 3),
            (2, None, 1, 1, 9),
            (None, None, 1, 0, 16),
            (-99, 1, 0, 0, 5),
            (2, -99, 1, 0, 7),
            (None, 2, None, 1, 100),
        ],
        columns=["评分", "机构数", "首期", "复贷", "放款金额"],
    )


def _config(**options):
    pair = {
        "user_splits_x": [2],
        "user_splits_y": [2],
        "user_splits_fixed_x": True,
        "user_splits_fixed_y": True,
        "special_codes_x": [-99],
        "special_codes_y": [-99],
    }
    request = JobRequest(
        kind="strategy",
        workflow=True,
        strategy_mode="pair",
        dataset_id="示例",
        features=["评分", "机构数"],
        target="首期",
        method="quantile",
        max_n_bins=4,
        min_bin_size=1,
        library_params={"pair_binning": pair},
    )
    values = request.model_dump() if hasattr(request, "model_dump") else request.dict()
    return {**values, **options}


def _check_rows(rows, ids, expected_ids, target, weights):
    """按手工标注的箱号汇总，金额坏率与订单坏率各用自己的有效分母。"""
    by_id = {row["分箱"]: row for row in rows}
    assert len(rows) == len(by_id) and set(by_id) == expected_ids
    valid, bad = target.notna(), target.eq(1)
    total, bad_total = weights[valid].sum(), weights[bad].sum()
    base = bad_total / total
    for key, row in by_id.items():
        assert {"指标名称", "指标含义", "分箱标签", "分档WOE值", "分档IV值", "指标IV值", "分档KS值"} <= row.keys()
        assert {"累积好样本数", "累积坏样本数", "累积LIFT值", "累积坏账改善", "累计风险拒绝比"} <= row.keys()
        mask = valid & (np.array(ids) == key)
        count, hits = weights[mask].sum(), weights[mask & bad].sum()
        assert row["样本总数"] == count
        assert row["坏样本数"] == hits
        assert row["好样本数"] == count - hits
        assert row["样本占比"] == pytest.approx(count / total)
        if not count:
            assert row["坏样本率"] is None
            continue
        good_share, bad_share = (count - hits) / (total - bad_total), hits / bad_total
        assert row["好样本占比"] == pytest.approx(good_share)
        assert row["坏样本占比"] == pytest.approx(bad_share)
        assert row["坏样本率"] == pytest.approx(hits / count)
        assert row["LIFT值"] == pytest.approx((hits / count) / base)
        improvement = 1 - ((bad_total - hits) / (total - count)) / base
        assert row["坏账改善"] == pytest.approx(improvement)
        assert row["风险拒绝比"] == pytest.approx(improvement / (count / total))
        if good_share and bad_share:
            woe = log(bad_share / good_share)
            assert row["分档WOE值"] == pytest.approx(woe, abs=1e-8)
            assert row["分档IV值"] == pytest.approx((bad_share - good_share) * woe, abs=1e-8)


def _check_pair(tables, target, weights):
    # 逐行手算轴箱和二维归属。任一轴为特殊值时只有二维统计统一进 -2。
    x, y = tables["marginals"]
    _check_rows(x, [0, 0, 0, 1, 1, 0, 1, -1, -2, 1, -1], {0, 1, -1, -2}, target, weights)
    _check_rows(y, [0, 0, 1, 1, 1, -1, -1, -1, 0, -2, 1], {0, 1, -1, -2}, target, weights)
    _check_rows(tables["rows"], [0, 0, 0, 0, 0, 1, 2, 3, -2, -2, 3], {0, 1, 2, 3, -2}, target, weights)
    _check_rows(tables["grid"], [0, 0, 1, 3, 3, 4, 5, 8, -2, -2, 7], {*range(9), -2}, target, weights)
    grid = {row["分箱"]: row for row in tables["grid"]}
    assert [grid[i]["二维分箱"] for i in range(9)] == [0, 0, 0, 0, 1, 2, 3, 3, 3]
    assert (grid[7]["特征1分箱"], grid[7]["特征2分箱"]) == (-1, 1)


@pytest.mark.parametrize("multiple,weighted", [(False, False), (False, True), (True, False), (True, True)])
def test_pair_preview_tables_use_independent_labels_and_weights(tmp_path, multiple, weighted):
    frame = _sample()
    labels = ["首期", "复贷"] if multiple else ["首期"]
    with TestClient(create_app(tmp_path)) as client:
        dataset = client.app.state.workspace.add_dataset(frame, "拟合")
        config = _config(dataset_id=dataset["id"], evaluation_targets=labels[1:], amount="放款金额" if weighted else None)
        response = client.post("/api/strategy-preview", json=config)
        assert response.status_code == 200, response.text
        result = response.json()
        assert client.get("/api/jobs").json() == []
    assert (result["total"], result["bad"], result["excluded"]) == (10, 6, 1)
    assert [entry["label"] for entry in result["bin_tables"]] == labels
    for entry in result["bin_tables"]:
        target = frame[entry["label"]]
        _check_pair(entry["order"], target, pd.Series(1, index=frame.index))
        assert ("amount" in entry) is weighted
        if weighted:
            _check_pair(entry["amount"], target, frame["放款金额"])


def test_primary_label_order_and_cumulative_statistics():
    frame = _sample()
    config = _config(
        target={"副标签": {"field": "复贷"}, "主标签": {"field": "首期"}},
        target_order=["副标签", "主标签"],
        primary_index=1,
        amount="放款金额",
    )
    primary, secondary = strategy_preview(frame, config)["bin_tables"]
    assert [primary["label"], secondary["label"]] == ["主标签", "副标签"]
    # 评分高档的坏率高于低档，两个口径的累计都先走高档，再纳入低档，最后才是缺失和特殊箱。
    for key, total_bad, total_good, bad, good in [("order", 6, 4, 3, 1), ("amount", 45.25, 73.75, 20, 25)]:
        rows = primary[key]["marginals"][0]
        high = next(row for row in rows if row["分箱"] == 1)
        assert (high["累积坏样本数"], high["累积好样本数"]) == (bad, good)
        assert high["分档KS值"] == pytest.approx(abs(bad / total_bad - good / total_good))
        assert high["累积LIFT值"] == pytest.approx((bad / (bad + good)) / (total_bad / (total_bad + total_good)))
        assert high["指标IV值"] == pytest.approx(sum(row["分档IV值"] for row in rows))
        final = next(row for row in rows if row["累积好样本数"] == total_good and row["累积坏样本数"] == total_bad)
        assert final["累积坏账改善"] == 1 and final["累计风险拒绝比"] is None


def test_empty_label_keeps_all_bins_and_margins_count_orders_once():
    config = _config(amount="放款金额", evaluation_targets=["未观测"])
    config["library_params"]["bin_table"] = {"margins": True}
    primary, empty = strategy_preview(_sample().assign(未观测=np.nan), config)["bin_tables"]
    assert empty["label"] == "未观测"
    for key, total, bad in [("order", 10, 6), ("amount", 119, 45.25)]:
        observed, missing = primary[key], empty[key]
        for rows, blank in zip(
            [observed["rows"], observed["grid"], *observed["marginals"]],
            [missing["rows"], missing["grid"], *missing["marginals"]],
        ):
            assert [row["分箱"] for row in blank] == [row["分箱"] for row in rows]
            assert all(row["样本总数"] == 0 and row["坏样本率"] is None for row in blank)
            summary = rows[-1]
            assert summary["分箱标签"] == "合计" and summary["分箱"] is None
            assert summary["样本总数"] == total and summary["坏样本率"] == pytest.approx(bad / total)
            assert summary["累积好样本数"] == total - bad and summary["累积坏样本数"] == bad
            assert summary["累计风险拒绝比"] is None


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -1])
def test_amount_validation_follows_each_effective_label(invalid):
    frame = _sample()
    frame.loc[10, "放款金额"] = invalid
    config = _config(amount="放款金额")
    assert strategy_preview(frame, config)["total"] == 10
    with pytest.raises(ValueError, match="金额"):
        strategy_preview(frame, {**config, "evaluation_targets": ["复贷"]})


def test_single_feature_unit_amount_and_evaluation_labels():
    frame = _sample().assign(放款金额=1)
    options = {"binning": {"user_splits": {"评分": [2]}, "user_splits_fixed": True}}
    config = _config(
        strategy_mode="single",
        features=["评分"],
        library_params=options,
        amount="放款金额",
        evaluation_targets=["复贷"],
    )
    result = strategy_preview(frame, config)
    json.dumps(result, allow_nan=False)
    assert [item["label"] for item in result["bin_tables"]] == ["首期", "复贷"]
    for item in result["bin_tables"]:
        assert item["order"] == item["amount"]
        ids = [0, 0, 0, 1, 1, 0, 1, -1, 0, 1, -1]
        _check_rows(item["order"]["rows"], ids, {0, 1, -1}, frame[item["label"]], frame["放款金额"])


def test_pair_report_reuses_grid_and_recomputes_each_dataset(tmp_path):
    frame = _sample()
    evaluation = frame.assign(放款金额=frame["放款金额"] * 2, 首期=1 - frame["首期"])
    with TestClient(create_app(tmp_path / "workspace")) as client:
        workspace = client.app.state.workspace
        train = workspace.add_dataset(frame, "拟合")
        test = workspace.add_dataset(evaluation, "验证")
        config = _config(
            dataset_id=train["id"],
            dataset_revision=1,
            evaluation_datasets=[{"id": test["id"], "revision": 1}],
            amount="放款金额",
            evaluation_targets=["复贷"],
        )
        result = strategy_workflow(workspace, config, tmp_path, lambda *args: None)
    assert len(result["datasets"]) == 2
    for name, data in zip(result["datasets"], (frame, evaluation)):
        entries = result["bin_tables"][name]
        assert [item["label"] for item in entries] == ["首期", "复贷"]
        for entry in entries:
            _check_pair(entry["order"], data[entry["label"]], pd.Series(1, index=data.index))
            _check_pair(entry["amount"], data[entry["label"]], data["放款金额"])
