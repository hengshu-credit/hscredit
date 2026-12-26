"""通过平台已保存的字典核验分析、预览与报告，不改变任何计算字段。"""

import json
from contextlib import closing
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from hscredit.web._worker import run
from hscredit.web.dictionary_labels import feature_map, model_dictionary_options, rule_options
from hscredit.web.job_output import SUMMARY_FILE
from hscredit.web.server import JobRequest
from hscredit.web.storage import Workspace, write_json
from hscredit.web.workflows import strategy_preview


@pytest.fixture
def sample(tmp_path):
    workspace = Workspace(tmp_path / "data")
    rng = np.random.default_rng(2026)
    scores = rng.normal(size=160)
    data = pd.DataFrame({"x": scores, "a": rng.uniform(10, 100, size=160), "y": (scores + rng.normal(size=160) > 0).astype(int)})
    dataset = workspace.add_dataset(data, "示例")
    entries = [
        {"field": "x", "name": "申请分", "description": "申请时的原始评分", "unit": "分"},
        {"field": "a", "name": "授信金额", "unit": "元"},
        {"field": "y", "name": "首逾"},
    ]
    workspace.save_dictionary(dataset["id"], entries, expected_revision=1, expected_dictionary_revision=0)
    return workspace, dataset["id"], data


def execute(sample, kind, **options):
    workspace, identifier, _ = sample
    request = JobRequest(kind=kind, dataset_id=identifier, dataset_revision=1, target="y", max_n_bins=3, **options)
    directory = workspace.path("jobs", uuid4().hex)
    directory.mkdir()
    write_json(directory / "metadata.json", {"config": request.model_dump() if hasattr(request, "model_dump") else request.dict()})
    run(workspace.root, directory.name)
    output = json.loads((directory / "outcome.json").read_text(encoding="utf-8"))
    assert output["ok"], output.get("message")
    return directory, output["result"]


def workbook_values(path):
    with closing(load_workbook(path, read_only=True)) as book:
        return [cell.value for sheet in book for row in sheet for cell in row if cell.value is not None]


def test_third_party_summary_preview_and_excel_use_partial_overrides(sample):
    options = {"feature_report": {"feature_map": {"x": "手工评分"}}}
    directory, result = execute(sample, "third_party", features=["x", "a"], pictures=[], library_params=options)
    summary = result["tables"]["变量综合统计"]
    assert {row["特征名"]: row["中文名称"] for row in summary} == {"x": "手工评分", "a": "授信金额"}
    preview = json.loads((directory / SUMMARY_FILE).read_text(encoding="utf-8"))
    assert preview["rows"] == summary
    assert all(row["指标含义"] == "手工评分" for row in result["tables"]["特征分箱：x"])
    values = workbook_values(directory / "report.xlsx")
    assert {"中文名称", "手工评分", "授信金额", "x", "a"}.issubset(values)
    assert "申请分" not in values


def test_dictionary_literals_are_text_in_workbooks(sample):
    workspace, identifier, _ = sample
    entries = [{"field": "x", "name": "=1+2"}, {"field": "a", "name": "#N/A"}]
    workspace.save_dictionary(identifier, entries, expected_revision=1, expected_dictionary_revision=1)
    directory, _ = execute(sample, "third_party", features=["x", "a"], pictures=[])
    with closing(load_workbook(directory / "report.xlsx", read_only=True)) as book:
        found = {(cell.value, cell.data_type) for sheet in book for row in sheet for cell in row if cell.value in ("=1+2", "#N/A")}
        assert found == {("=1+2", "s"), ("#N/A", "s")}


def test_pair_and_single_descriptions_preserve_scores_and_expressions(sample):
    workspace, identifier, original = sample
    frame = workspace.read_dataset(identifier)
    config = JobRequest(kind="strategy", workflow=True, strategy_mode="pair", dataset_id=identifier, features=["x", "a"], target="y", max_n_bins=3).dict()
    preview = strategy_preview(frame, config)
    assert {r["指标含义"] for r in preview["rows"]} == {"申请分 × 授信金额"}
    assert sum(r["样本总数"] for r in preview["rows"]) == len(original)
    assert sum(r["坏样本数"] for r in preview["rows"]) == original.y.sum()
    directory, result = execute(sample, "strategy", workflow=True, strategy_mode="pair", features=["x", "a"])
    values = workbook_values(directory / "report.xlsx")
    assert {"申请分 × 授信金额", "申请分", "授信金额"}.issubset(values)
    assert all("申请分" not in row["expression"] and "授信金额" not in row["expression"] for row in result["candidates"])
    assert feature_map(workspace.read_dataset(identifier, columns=["x"])) == {"x": "申请分"}


def test_ruleset_uses_only_referenced_fields_and_preserves_predictions(sample):
    rules = [{"name": "高分", "expression": "x > 0"}, {"name": "高额", "expression": "a > 50"}]
    directory, result = execute(sample, "ruleset", workflow=True, selected_rules=rules, rule_logic="and")
    rows = next(rows for title, rows in result["tables"].items() if title.endswith("/ 单规则 / 高分"))
    assert any("申请分" in row.values() for row in rows)
    assert {"授信金额", "申请分", "y（首逾）"}.issubset(workbook_values(directory / "swap_out_report_1.xlsx"))
    frame = sample[2]
    np.testing.assert_array_equal(joblib.load(directory / "model.joblib").predict(frame), (frame.x > 0) & (frame.a > 50))


def test_model_workbook_includes_dictionary_and_keeps_feature_info(sample):
    workspace, identifier, original = sample
    directory, result = execute(sample, "model", workflow=True, models=["logistic"], features=["x", "a"], library_params={"model_excel": {"with_plots": False, "feature_map": {"x": "指定评分"}}})
    values = workbook_values(directory / "report_logistic.xlsx")
    assert {"中文名称", "指定评分", "授信金额", "申请时的原始评分", "分", "元"}.issubset(values)
    importance = next(rows for title, rows in result["tables"].items() if title.endswith("/ 特征重要性"))
    assert {row["中文名称"] for row in importance} == {"指定评分", "授信金额"}
    assert list(joblib.load(directory / "model_logistic.joblib").feature_names_in_) == ["x", "a"]
    frame = workspace.read_dataset(identifier)
    pd.testing.assert_frame_equal(frame, original)
    custom = pd.DataFrame([{"备注": "外部填写"}])
    options = model_dictionary_options({"feature_info": custom}, frame, ["x"])
    assert options["feature_info"] is custom and options["feature_map"] == {"x": "申请分"}
    assert rule_options({"desc": "人工说明"}, frame, None) == {"desc": "人工说明"}
