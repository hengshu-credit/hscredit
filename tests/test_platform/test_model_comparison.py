"""用原始行独立检查对比结果、缺失分母及详情页读取范围。"""

import json
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hscredit.web.model_comparison import append_performance, comparison_context
from hscredit.web.server import create_app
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
