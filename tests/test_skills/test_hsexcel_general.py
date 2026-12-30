"""通用 Excel 技能的内联表、现有工作簿补写及文本安全。"""

from contextlib import closing
from pathlib import Path

import pandas as pd
import pytest
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font

from hscredit.excel import ExcelWriter
from hscredit.skills_runtime import SkillExecutionError, execute_skill


def _run(tmp_path, inputs, *, operation="workbook", **params):
    request = {
        "version": "1",
        "operation": operation,
        "inputs": inputs,
        "parameters": params,
        "output": {"directory": str(tmp_path / "结果"), "name": "工作簿"},
        "environment": {"mode": "current", "install_missing": False},
    }
    receipt = execute_skill("hsexcel", request)
    (item,) = receipt["artifacts"]
    assert Path(receipt["manifest"]).is_file() and item["type"] == "excel"
    return receipt["summary"], Path(item["path"])


def _inline():
    return {"kind": "table", "columns": ["=标题", "编号", "概率", "是否通过", "可空"], "rows": [["=2+2", "003", 1 / 3, True, None], ["#N/A", "004", 0, False, 1]]}


def _source(tmp_path):
    source = tmp_path / "原件.xlsx"
    with closing(Workbook()) as workbook:
        sheet = workbook.active
        sheet.title = "初始化"
        sheet.merge_cells("B1:C1")
        sheet["B1"] = "原始记录"
        sheet["B1"].font = Font(bold=True, color="FF001122")
        sheet["B3"] = 14
        sheet["C3"] = "=B3+1"
        sheet.freeze_panes = "B2"
        workbook.create_sheet("附录")["A2"] = "附录内容"
        workbook.save(source)
    return source


@pytest.mark.parametrize("operation", ["dataframe_to_excel", "workbook"])
@pytest.mark.parametrize("speed", ["normal", "fast"])
def test_inline_types_precision_and_literal_text(tmp_path, operation, speed):
    summary, path = _run(tmp_path, {"data": _inline()}, operation=operation, speed=speed, title="=标题文本", percent_cols=["概率"])
    with closing(load_workbook(path)) as book:
        assert book.sheetnames == summary["sheets"]
        sheet = book.active
        for addr, value in (("B2", "=标题文本"), ("B4", "=标题"), ("B5", "=2+2"), ("C5", "003"), ("B6", "#N/A")):
            assert sheet[addr].value == value
            assert sheet[addr].data_type == "s"
        assert sheet["D5"].value == pytest.approx(1 / 3, abs=1e-14)
        assert "%" in sheet["D5"].number_format and sheet["D6"].value == 0
        assert sheet["E5"].value is True and sheet["E6"].value is False and sheet["F5"].value is None


@pytest.mark.parametrize("operation", ["dataframe_to_excel", "workbook"])
def test_template_appends_without_overwriting_or_dropping_initial_sheet(tmp_path, operation):
    source = _source(tmp_path)
    before = source.read_bytes()
    inputs = {"base": {"kind": "file", "path": str(source)}, "data": _inline()}
    params = {"sheet_name": "初始化"}
    if operation == "workbook":
        params = {"blocks": [{"input": "data", "sheet_name": sheet} for sheet in ("初始化", "新表", "初始化")]}
    summary, path = _run(tmp_path, inputs, operation=operation, template="base", **params)
    assert source.read_bytes() == before and path != source
    with closing(load_workbook(path)) as book:
        assert book.sheetnames == summary["sheets"] == ["初始化", "附录"] + (["新表"] if operation == "workbook" else [])
        sheet = book["初始化"]
        assert sheet["B1"].font.bold and sheet["B1"].value == "原始记录"
        assert "B1:C1" in sheet.merged_cells and sheet.freeze_panes == "B2"
        assert sheet["B3"].value == 14 and sheet["C3"].data_type == "f" and sheet["C3"].value == "=B3+1"
        assert sheet["B4"].value is None and sheet["B5"].value == "=标题"
        assert sheet["B6"].data_type == "s" and book["附录"]["A2"].value == "附录内容"
        if operation == "workbook":
            assert sheet["B9"].value == "=标题" and book["新表"]["B2"].value == "=标题"


def test_template_cells_edit_keeps_style_and_requires_explicit_formulas(tmp_path):
    source = _source(tmp_path)
    before = source.read_bytes()
    cells = [
        {"sheet_name": "初始化", "cell": "b1", "value": "=标题"},
        {"sheet_name": "初始化", "cell": "C3", "formula": "=B3*2"},
        {"sheet_name": "附录", "cell": "A2", "value": None},
        {"sheet_name": "核对", "cell": "D5", "value": 0.987654321},
    ]
    _, path = _run(tmp_path, {"base": {"kind": "file", "path": str(source)}}, template="base", cells=cells)
    assert source.read_bytes() == before
    with closing(load_workbook(path)) as book:
        title = book["初始化"]["B1"]
        assert title.font.bold and title.value == "=标题" and title.data_type == "s"
        assert book["初始化"]["C3"].value == "=B3*2" and book["初始化"]["C3"].data_type == "f"
        assert book["附录"]["A2"].value is None and book["核对"]["D5"].value == pytest.approx(0.987654321, abs=1e-12)


def test_mixed_sources_keep_independent_defaults_and_cells_apply_last(tmp_path):
    csv = tmp_path / "明细.csv"
    pd.DataFrame({"项目": ["=文本"]}).to_csv(csv, index=False)
    inputs = {"目录": _inline(), "明细": {"kind": "file", "path": str(csv)}}
    blocks = [{"input": "目录", "sheet_name": "总览"}, {"input": "明细", "sheet_name": "总览"}]
    _, path = _run(tmp_path, inputs, blocks=blocks, cells=[{"sheet_name": "总览", "cell": "D3", "formula": "=1/2"}])
    with closing(load_workbook(path)) as book:
        assert book.active["D3"].data_type == "f" and book.active["D3"].value == "=1/2"
        assert book.active["C6"].value == "项目" and book.active["B7"].value == 0
        assert book.active["C7"].data_type == "s" and book.active["C7"].value == "=文本"


def test_domain_reports_do_not_round_metrics_or_merge_same_name_sheets(tmp_path):
    request = {
        "version": "1",
        "operation": "rule_report",
        "inputs": {"data": {"kind": "object_ref", "ref": "样本"}},
        "parameters": {
            "rules": [{"name": "同名", "expr": "x < 4"}, {"name": "同名", "expr": "x >= 4"}],
            "target": "标签",
            "round_digits": False,
        },
        "output": {"directory": str(tmp_path), "name": "规则报告"},
        "environment": {"mode": "current", "install_missing": False},
    }
    data = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6], "标签": [1, 0, 0, 0, 1, 1]})
    receipt = execute_skill("hsrule", request, objects={"样本": data})
    with closing(load_workbook(receipt["artifacts"][0]["path"], read_only=True)) as book:
        assert book.sheetnames == ["同名", "同名-2"]
        for sheet, fraction in zip(book, (1 / 3, 2 / 3)):
            rows = iter(sheet.values)
            header = next(row for row in rows if "坏样本率" in row)
            hit = next(row for row in rows if "命中" in row)
            assert hit[header.index("坏样本率")] == pytest.approx(fraction, abs=1e-14)


def test_publish_reopens_staged_workbook_before_exposing_it(tmp_path, monkeypatch):
    def corrupt_save(self, filename):
        self.workbook.close()
        Path(filename).write_bytes(b"broken")

    monkeypatch.setattr(ExcelWriter, "save", corrupt_save)
    with pytest.raises(SkillExecutionError, match="无法重新打开") as exc:
        _run(tmp_path, {"data": _inline()})
    assert exc.value.code == "ARTIFACT_WRITE_FAILED"
    assert not list((tmp_path / "结果").iterdir())


@pytest.mark.parametrize(
    "payload",
    [
        {"columns": ["a", "a"]},
        {"columns": [" "]},
        {"rows": [[0, 1]]},
        {"rows": [["x" * 32768]]},
        {"rows": [[float("nan")]]},
        {"rows": [[{"input": "未声明"}]]},
        {"rows": [[["嵌套"]]]},
        {"path": "旧路径"},
    ],
)
def test_bad_inline_tables_fail_atomically(tmp_path, payload):
    data = {"kind": "table", "columns": ["名称"], "rows": [["甲"]], **payload}
    with pytest.raises(SkillExecutionError) as exc:
        _run(tmp_path, {"data": data})
    assert exc.value.code == "SCHEMA_INVALID" and not list((tmp_path / "结果").iterdir())


@pytest.mark.parametrize(
    "cell",
    [
        {"cell": "XFE1", "value": 1},
        {"cell": "A0", "value": 1},
        {"cell": "C1", "value": "非合并起点"},
        {"cell": "C3", "formula": "A1+1"},
        {"cell": "C3", "value": 3, "formula": "=A1"},
        {"cell": "C3", "value": {"input": "伪引用"}},
    ],
)
def test_invalid_edits_leave_original_and_output_unchanged(tmp_path, cell):
    source = _source(tmp_path)
    before = source.read_bytes()
    with pytest.raises(SkillExecutionError):
        _run(tmp_path, {"base": {"kind": "file", "path": str(source)}, "新增": _inline()}, template="base", cells=[{"sheet_name": "初始化", **cell}])
    assert source.read_bytes() == before and not list((tmp_path / "结果").iterdir())


@pytest.mark.parametrize("kind", ["missing", "csv", "limit", "conflict", "reference"])
def test_only_declared_xlsx_templates_are_accepted(tmp_path, kind):
    source = _source(tmp_path)
    inputs = {"base": {"kind": "file", "path": str(source)}, "新增": _inline()}
    params = {"template": "base"}
    if kind == "missing":
        inputs["base"]["path"] = str(tmp_path / "不存在.xlsx")
    elif kind == "csv":
        csv = tmp_path / "模板.csv"
        csv.write_text("字段\n内容", encoding="utf-8")
        inputs["base"]["path"] = str(csv)
    elif kind == "limit":
        inputs["base"]["max_file_bytes"] = 1
    elif kind == "conflict":
        params["writer_params"] = {"style_excel": str(source)}
    else:
        params["template"] = "新增"
    with pytest.raises(SkillExecutionError):
        _run(tmp_path, inputs, **params)
    assert not list((tmp_path / "结果").iterdir())
