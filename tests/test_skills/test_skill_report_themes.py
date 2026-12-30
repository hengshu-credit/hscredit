"""从已交付工作簿的业务单元格回读技能主题色与报告专属版式。"""

import json
from contextlib import closing, contextmanager
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from openpyxl import load_workbook
from sklearn.linear_model import LogisticRegression

from hscredit.skills_runtime import execute_skill

THEME = "#D4145A"


@contextmanager
def _workbook(tmp_path, skill, operation, parameters, objects, theme=THEME):
    request = {
        "version": "1",
        "operation": operation,
        "inputs": {key: {"kind": "object_ref", "ref": key} for key in objects},
        "parameters": dict(parameters),
        "output": {"directory": str(tmp_path), "name": operation},
        "environment": {"mode": "current", "install_missing": False},
    }
    if theme is not None:
        request["parameters"]["theme_color"] = theme
    schema = Path(__file__).parents[2] / "skills" / skill / "schemas" / "request.schema.json"
    Draft202012Validator(json.loads(schema.read_text(encoding="utf-8"))).validate(request)
    result = execute_skill(skill, request, objects=objects)
    assert result["status"] == "success"
    assert result["summary"]["theme_color"] == (theme or "#2639E9")
    (path,) = [item["path"] for item in result["artifacts"] if item["type"] == "excel"]
    with closing(load_workbook(path)) as book:
        if skill == "hsreport":
            assert book.sheetnames == result["summary"]["sheets"]
        yield book


def _header(sheet, text, color=THEME):
    """核对实际表头，避免把未使用的命名样式或 LIFT 指标色阶当成主题色。"""
    cells = [cell for row in sheet for cell in row if cell.value == text]
    assert cells, (sheet.title, text)
    fill = cells[0].fill
    assert fill.patternType == "solid" and fill.fgColor.type == "rgb"
    assert fill.fgColor.rgb[-6:].upper() == color.lstrip("#"), (sheet.title, cells[0].coordinate, text)
    return cells[0]


@pytest.mark.parametrize(
    "skill,operation,parameters,headers",
    [
        (
            "hsbin",
            "feature_binning_summary",
            {"features": ["score", "age"], "methods": ["quantile"], "target": "target", "n_jobs": 1},
            {"分箱摘要": "分箱方法", "score-quantile": "分箱标签", "age-quantile": "分箱标签"},
        ),
        (
            "hsrule",
            "rule_report",
            {"rules": [{"name": "门槛", "expr": "score < 560"}, {"name": "门槛", "expr": "age < 25"}], "target": "target", "n_jobs": 1},
            {"门槛": "坏样本数", "门槛-2": "坏样本数"},
        ),
        (
            "hsselect",
            "selector_fit",
            {"selector": "NullSelector", "features": ["score", "age"], "selector_params": {"n_jobs": 1}},
            {"筛选结果": "score"},
        ),
        ("hsmodel", "model_predict", {"features": ["score", "age"]}, {"预测结果": "坏样本概率"}),
    ],
)
def test_domain_tables_use_requested_theme_on_every_sheet(tmp_path, credit_frame, skill, operation, parameters, headers):
    objects = {"data": credit_frame}
    if skill == "hsmodel":
        objects["model"] = LogisticRegression(max_iter=200).fit(credit_frame[parameters["features"]], credit_frame["target"])
    with _workbook(tmp_path, skill, operation, parameters, objects) as book:
        assert book.sheetnames == list(headers)
        for sheet, title in headers.items():
            _header(book[sheet], title)
    if skill == "hsmodel":
        # 同一进程下一次不指定主题时应恢复默认色。
        with _workbook(tmp_path / "默认", skill, operation, parameters, objects, theme=None) as book:
            _header(book["预测结果"], "坏样本概率", "#2639E9")


def test_feature_report_theme_and_metric_format(tmp_path, credit_frame):
    params = {"features": ["score", "age"], "target": "target", "pictures": [], "show_progress": False, "bin_params": {"method": "quantile"}, "n_jobs": 1}
    with _workbook(tmp_path, "hsreport", "auto_feature_analysis", params, {"data": credit_frame}) as book:
        sheet = book["分析报告"]
        _header(sheet, "特征名")
        ks = _header(sheet, "KS")
        assert "%" in sheet.cell(ks.row + 1, ks.column).number_format
        assert len(sheet.conditional_formatting) > 0


def test_model_report_theme_and_navigation_survive_transactional_export(tmp_path, credit_frame):
    features = ["score", "age"]
    model = LogisticRegression(max_iter=200).fit(credit_frame[features], credit_frame["target"])
    params = {
        "datasets": {"训练集": "train"},
        "features": features,
        "target": "target",
        "with_plots": False,
        "verbose": False,
        "transactional": True,
        "return_result": True,
        "include_sample_records": False,
        "explain_config": {"enabled": False},
        "n_jobs": 1,
    }
    with _workbook(tmp_path, "hsreport", "auto_model_report", params, {"train": credit_frame, "model": model}) as book:
        _header(book["目录"], "模型评估报告")
        _header(book["1-基本信息"], "一、基本信息")
        title = _header(book["2-模型性能"], "二、模型性能评估")
        assert title.hyperlink.location == "#'目录'!B2"


def test_strategy_report_theme_preserves_detail_filters(tmp_path, credit_frame):
    params = {"rules": ["score < 560"], "features": ["score"], "target": "target", "amount": "amount", "methods": "quantile", "n_jobs": 1}
    with _workbook(tmp_path, "hsreport", "swap_out_report", params, {"data": credit_frame}) as book:
        _header(book["策略迭代"], "业务影响情况：订单口径")
        _header(book["策略迭代"], "业务影响情况：金额口径")
        detail = book["变量分箱"]
        _header(detail, "分箱标签")
        assert detail.freeze_panes == "A5" and detail.auto_filter.ref.startswith("B4:")
