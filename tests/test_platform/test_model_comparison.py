"""用原始行独立检查对比结果、缺失分母及详情页读取范围。"""

import json
from contextlib import closing
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from hscredit.web.model_comparison import append_performance, comparison_context
from hscredit.web.server import JobRequest, create_app
from hscredit.web.storage import write_json
from hscredit.web.targets import label_map


def _context(frames, **params):
    config = {"target": "首逾", "features": ["评分"], "threshold": 0.3, "dataset_revision": 4, **params}
    labels = {key: label_map(frame, config, evaluation=True) for key, frame in frames.items()}
    result = comparison_context(frames, labels, config, "建模样本", 3)
    return result, labels


def test_threshold_ties_and_independent_target_denominators():
    frame = pd.DataFrame(
        {
            "首逾": [0, 1, 0, 1],
            "次逾": [1, None, 0, 0],
            "渠道": ["甲", "乙", None, "甲"],
            "日期": ["2026-02-01", None, "2026-01-07", "2026-02-07"],
            "金额": [10, 20, 30, 40],
        },
        index=[19, 8, 2, 28],
    )
    frames = {"训练集": frame}
    result, labels = _context(frames, evaluation_targets=["次逾"], group="渠道", date="日期", amount="金额")
    scores = {"训练集": [0.1, 0.3, 0.9, 0.9]}
    append_performance(result, "逻辑回归", frames, labels, scores)
    assert result["preferred_dataset"] == "训练集"
    assert result["datasets"][0]["拆分前主标签排除数"] == 3
    assert result["datasets"][0]["日期起点"] == "2026-01-07"
    first, second = result["performance"]
    # 四对好坏样本，胜两对、同分一对。头部同分的两个样本等比例计入。
    assert first["AUC"] == 2.5 / 4
    assert first["Gini"] == 0.25
    assert first["KS"] == 0.5
    assert first["LIFT@10%"] == 1
    assert first["平均精确率"] == pytest.approx((0.5 + 2 / 3) / 2)
    assert first["准确率"] == 3 / 4 and first["精确率"] == 2 / 3 and first["召回率"] == 1
    assert first["F1"] == pytest.approx(0.8)
    assert first["Brier"] == pytest.approx((0.01 + 0.49 + 0.81 + 0.01) / 4)
    assert first["LogLoss"] == pytest.approx(-np.log([0.9, 0.3, 0.1, 0.9]).mean())
    assert first["PSI"] is None
    assert second["有效样本数"] == 3 and second["坏样本率"] == 1 / 3
    assert second["AUC"] == 0 and second["Gini"] == -1
    rows = [row for row in result["distribution"] if row["标签"] == "次逾"]
    for dim in ("总体", "月份", "渠道"):
        groups = [row for row in rows if row["维度"] == dim]
        assert sum(row["样本数"] for row in groups) == 4
        assert sum(row["有效样本数"] for row in groups) == 3
        assert sum(row["排除样本数"] for row in groups) == 1
        assert sum(row["有效金额"] for row in groups) == 80
    assert rows[0]["金额合计"] == 100 and rows[0]["金额坏率"] == 10 / 80
    february = next(row for row in rows if row["分组"] == "2026-02")
    assert february["样本占比"] == february["坏样本率"] == 0.5
    assert february["金额坏率"] == 0.2
    missing = next(row for row in rows if row["分组"] == "（缺失）" and row["维度"] == "月份")
    assert missing["坏样本率"] is None and missing["金额坏率"] is None


def test_empty_and_single_class_pairs_and_psi_reference():
    frames = {
        "训练集": pd.DataFrame({"首逾": [1, 0, 1, 0], "次逾": [1, None, 0, None]}),
        "测试集 · 一月": pd.DataFrame({"首逾": [0, 1, None, 0], "次逾": [0, None, 0, None]}),
        "评估集1 · 二月": pd.DataFrame({"首逾": [0, 1, 1, 0], "次逾": [None] * 4}),
    }
    result, labels = _context(frames, evaluation_targets=["次逾"], test_dataset={"revision": 2}, evaluation_datasets=[{"revision": 7}])
    assert [x["版本"] for x in result["datasets"]] == [4, 2, 7]
    assert result["preferred_dataset"] == "测试集 · 一月"
    for model in ("甲", "乙"):
        append_performance(result, model, frames, labels, {k: [0.1, 0.2, 0.3, 0.4] for k in frames})
    assert len(result["performance"]) == 12
    single = result["performance"][3]
    assert single["有效样本数"] == 2 and single["KS"] == single["Gini"] == single["PSI"] == 0
    assert single["AUC"] is single["平均精确率"] is single["LIFT@10%"] is None
    empty = result["performance"][5]
    assert empty["有效样本数"] == 0 and empty["坏样本率"] is None
    assert all(empty[metric["name"]] is None for metric in result["metrics"])
    json.dumps(result, allow_nan=False)


def test_primary_index_and_derived_target_definitions():
    frames = {"训练集": pd.DataFrame({"MOB1": [0, 3, 7, 8]})}
    result, _ = _context(frames, target=None, label_mode="overdue", overdue=["MOB1"], dpds=[7, 3, 0], primary_index=1)
    assert result["primary_label"] == "MOB1_3+"
    assert [item["坏样本定义"] for item in result["labels"]] == ["MOB1 > 3", "MOB1 > 7", "MOB1 > 0"]
    assert [row["坏样本数"] for row in result["distribution"]] == [2, 1, 3]
    result, _ = _context(frames, target={"三天以上": {"field": "MOB1", "operator": ">=", "value": 3}})
    assert result["labels"][0]["坏样本定义"] == "MOB1 >= 3"
    assert result["distribution"][0]["坏样本数"] == 3


def test_time_group_and_group_time_reuse_the_same_training_baseline():
    """按相同行位置手算两个模型、两个标签及独立快照的分组和月度指标。"""
    training = pd.DataFrame(
        {
            "月份": ["2026-01-02", "2026-01-18", "2026-02-02", "2026-02-07"],
            "渠道": ["甲", "乙", "甲", "乙"],
            "首逾": [0, 1, 0, 1],
            "次逾": [1, 0, 1, None],
        },
        index=[7, 4, 1, 9],
    )
    sample = pd.DataFrame(
        {
            "月份": ["2026-03-07", "2026-03-10", "2026-03-05", "2026-03-18", None],
            "渠道": ["甲", "甲", "甲", "乙", None],
            "首逾": [0, 1, 0, 1, 1],
            "次逾": [1, 0, 1, None, None],
        },
        index=[3, 5, 9, 7, 2],
    )
    frames = {"训练集": training, "跨期": sample}
    config = dict(features=["评分"], target="首逾", evaluation_targets=["次逾"], date="月份", group="渠道", threshold=0.4)
    mapped = {key: label_map(frame, config, evaluation=True) for key, frame in frames.items()}
    partitions = {}
    data = comparison_context(frames, mapped, config, "训练", 0, partitions=partitions)
    scores = {"训练集": np.array([0.1, 0.9, 0.1, 0.9]), "跨期": np.array([0.1, 0.9, 0.1, 0.1, 0.9])}
    append_performance(data, "甲模型", frames, mapped, scores, partitions=partitions)
    append_performance(data, "乙模型", frames, mapped, {k: 1 - v for k, v in scores.items()}, partitions=partitions)
    fields = ["模型", "数据集", "标签", "维度", "分组", "期间"]
    index = {tuple(row[k] for k in fields): row for row in data["trends"]}
    assert len(index) == len(data["trends"]) == 4 * (2 + 2 + 4 + 2 + 3 + 3)
    march = index["甲模型", "跨期", "首逾", "时间", None, "2026-03"]
    assert march["样本数"] == march["有效样本数"] == 4
    assert march["坏样本数"] == 2 and march["坏样本率"] == 0.5
    assert march["KS"] == 0.5 and march["AUC"] == 0.75
    # 训练两箱分别占 1/2，三月实际为 3/4 和 1/4。模型方向改变不应自动反转 AUC。
    assert march["PSI"] == pytest.approx(0.25 * np.log(3))
    assert index["乙模型", "跨期", "首逾", "时间", None, "2026-03"]["AUC"] == 0.25
    assert index["甲模型", "训练集", "首逾", "时间", None, "2026-01"]["PSI"] == 0
    second = index["甲模型", "跨期", "次逾", "时间", None, "2026-03"]
    assert second["有效样本数"] == 3 and second["AUC"] == 0 and second["PSI"] == 0
    group = index["甲模型", "跨期", "首逾", "分组", "甲", None]
    cell = index["甲模型", "跨期", "首逾", "分组时间", "甲", "2026-03"]
    assert group["AUC"] == cell["AUC"] == 1
    assert group["样本数"] == cell["样本数"] == 3
    single = index["甲模型", "跨期", "首逾", "分组", "乙", None]
    assert single["AUC"] is None and single["KS"] == 0 and single["PSI"] > 0
    empty = index["甲模型", "跨期", "次逾", "分组时间", "（缺失）", "（缺失）"]
    assert empty["有效样本数"] == 0 and empty["样本数"] == 1
    assert all(empty[metric["name"]] is None for metric in data["metrics"])
    json.dumps(data, allow_nan=False)


@pytest.mark.parametrize("options,expected", [({}, set()), ({"group": "渠道"}, {"分组"}), ({"date": "日期", "freq": "Q"}, {"时间"})])
def test_comparison_trend_modes_are_optional(options, expected):
    frame = pd.DataFrame({"首逾": [1, 0, 1], "渠道": ["（缺失）", None, "甲"], "日期": ["2026-01-01", "2026-03-31", "2026-04-01"]})
    frames = {"训练集": frame}
    result, labels = _context(frames, **options)
    append_performance(result, "模型", frames, labels, {"训练集": [0.4, 0.1, 0.7]})
    assert {r["维度"] for r in result["trends"]} == expected
    if options.get("group"):
        assert len({r["分组"] for r in result["trends"]}) == 3
    if options.get("date"):
        assert [r["期间"] for r in result["trends"]] == ["2026Q1", "2026Q2"]


def test_one_training_target_per_candidate_and_shared_evaluation_curves(tmp_path, monkeypatch):
    """一次候选训练产生一份模型报告，同一得分对相反标签应得到互补 AUC。"""
    from hscredit.web import analysis, flow_training

    rng = np.random.default_rng(42)
    x = rng.normal(size=180)
    target = (x + rng.normal(size=len(x)) > 0).astype(int)
    frame = pd.DataFrame({"评分": x, "首逾": target, "辅助": 1 - target})
    config = JobRequest(
        kind="model",
        dataset_id="测试",
        features=["评分"],
        workflow=True,
        model_mode="compare",
        models=["logistic", "random_forest"],
        model_params={"random_forest": {"n_estimators": 4}},
        target="首逾",
        evaluation_targets=["辅助"],
        threshold=0.35,
    ).dict()
    calls = []
    original = flow_training.train

    def observe(features, y, **kwargs):
        calls.append(kwargs["recipe"]["model"])
        np.testing.assert_array_equal(y, frame.loc[features.index, "首逾"])
        return original(features, y, **kwargs)

    monkeypatch.setattr(flow_training, "train", observe)
    result = analysis.train(frame, config, tmp_path, lambda *_: None)
    assert calls == config["models"]
    assert {path for path in result["artifacts"] if path.endswith(".xlsx")} == {"comparison.xlsx", "report_logistic.xlsx", "report_random_forest.xlsx"}
    data = result["model_comparison"]
    assert len(data["curves"]) == len(data["performance"]) == 8
    assert data == json.loads((tmp_path / "comparison.json").read_text(encoding="utf-8"))
    for model in data["models"]:
        assert model["训练标签"] == "首逾"
        rows = [row for row in data["performance"] if row["模型"] == model["模型"]]
        for dataset in ("训练集", "留出测试集"):
            same = [row for row in rows if row["数据集"] == dataset]
            assert {row["标签"] for row in same} == {"首逾", "辅助"}
            assert sum(row["AUC"] for row in same) == pytest.approx(1)
        with closing(load_workbook(tmp_path / f"report_{model['标识']}.xlsx")) as workbook:
            sheet = workbook["8-多标签评估"]
            assert workbook["2-模型性能"]["B3"].hyperlink.location == "#'8-多标签评估'!B2"
            assert sheet["B2"].hyperlink.location == "#'目录'!B2"
            assert len(sheet._images) == 4
            table = sheet[sheet.auto_filter.ref]
            assert len(table) == 5
            for line, expected in zip(table[1:], rows):
                assert line[2].value == expected["标签"]
                assert line[5].value == pytest.approx(expected["AUC"])


def test_report_view_returns_only_comparison_without_loading_large_tables(tmp_path):
    identifier = uuid4().hex
    directory = tmp_path / "jobs" / identifier
    directory.mkdir(parents=True)
    metadata = {"id": identifier, "kind": "model", "status": "成功", "artifacts": ["comparison.xlsx"], "created_at": "2026-12-31T00:00:00Z"}
    write_json(directory / "metadata.json", metadata)
    (directory / "result.json").write_text("大表无需解析", encoding="utf-8")
    with TestClient(create_app(tmp_path)) as client:
        path = f"/api/jobs/{identifier}?view=report"
        assert client.get(path).json() == metadata
        data = {"performance": [{"模型": "甲", "AUC": 0.75}]}
        write_json(directory / "comparison.json", data)
        assert client.get(path).json()["result"] == {"model_comparison": data}
        assert client.get(f"/api/jobs/{identifier}/files/comparison.json").status_code == 404
