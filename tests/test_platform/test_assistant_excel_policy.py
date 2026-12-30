"""验证普通 Excel 请求的工作台路由、统一主题和写入边界。"""

from contextlib import closing
from functools import wraps
from unittest.mock import Mock

import pytest
import pandas as pd
from openpyxl import load_workbook

from hscredit.web import assistant
from hscredit.web.assistant_guide import guide_items
from hscredit.web.assistant_skills import AssistantSkills
from hscredit.web.assistant_workbook import export_workbook, workbook_definition
from hscredit.web.storage import Workspace

_TABLE = {"type": "table", "sheet_name": "日程", "title": "会议安排", "columns": ["时间", "议题", "完成率"], "rows": [["09:30", "产品回顾", 0.25]], "percent_cols": ["完成率"]}


def test_general_workbook_is_the_default_entry_for_creating_or_saving_excel():
    skill = next(item for item in AssistantSkills.catalog() if item["name"] == "hsexcel")
    assert skill["tool"] == "hscredit_export_workbook"
    for text in (assistant._instruction({}, workspace=True), skill["guide"]):
        assert all(term in text for term in ("默认", "hscredit_export_workbook", "ExcelWriter", "dataframe2excel", "table", "columns", "rows", "theme_color"))
        assert "不写文件" in text
    for query in ("创建 Excel", "保存 Excel", "保存为 Excel", "写入 Excel", "生成 XLSX"):
        assert guide_items(query)[0]["id"] == "workbook"
    tool = workbook_definition()
    assert "普通表格" in tool["description"]
    assert tool["inputSchema"]["required"] == ["blocks"]
    assert "theme_color" in tool["inputSchema"]["properties"]
    assert all(entry["name"] != tool["name"] for entry in assistant._definitions(bound=False))


@pytest.mark.parametrize("color", [None, "default", "#f76e6c", "F76E6C"])
def test_table_uses_hsexcel_writer_without_dataset_access(tmp_path, monkeypatch, color):
    from hscredit import skills_runtime
    from hscredit.excel import ExcelWriter

    workspace = Mock(spec=[])
    resolve = Mock(side_effect=AssertionError("普通表格不需要数据引用"))
    execute = Mock(wraps=skills_runtime.execute_skill)
    monkeypatch.setattr(skills_runtime, "execute_skill", execute)
    writers = []
    write = ExcelWriter.insert_df2sheet

    @wraps(write)
    def capture(writer, *args, **kwargs):
        writers.append(writer)
        return write(writer, *args, **kwargs)

    monkeypatch.setattr(ExcelWriter, "insert_df2sheet", capture)
    extra = {"type": "table", "sheet_name": "待办", "title": "跟进事项", "columns": ["编号", "内容", "完成"], "rows": [["001", "=原文", False]]}
    args = {"blocks": [_TABLE, extra]}
    if color is not None:
        args["theme_color"] = color
    path, receipt = export_workbook(workspace, args, tmp_path, resolve)
    resolve.assert_not_called()
    execute.assert_called_once()
    skill, request = execute.call_args.args
    assert skill == "hsexcel" and request["operation"] == "workbook"
    assert len(writers) == 2 and writers[0] is writers[1] and isinstance(writers[0], ExcelWriter)
    expected = "2639E9" if color in (None, "default") else "F76E6C"
    if color is None:
        assert "theme_color" not in request["parameters"] and "主题色" not in receipt
    elif color != "default":
        assert request["parameters"]["theme_color"].lstrip("#") == expected
        assert receipt["主题色"] == "#" + expected
    assert "产品回顾" not in str(receipt) and str(tmp_path) not in str(receipt)
    with closing(load_workbook(path)) as workbook:
        assert workbook.sheetnames == receipt["工作表"] == ["日程", "待办"]
        assert all(sheet["B4"].fill.fgColor.rgb[-6:] == expected for sheet in workbook)
        assert workbook["日程"]["D5"].value == 0.25 and "%" in workbook["日程"]["D5"].number_format
        assert workbook["待办"]["B5"].value == "001" and workbook["待办"]["D5"].value is False
        assert workbook["待办"]["C5"].value == "=原文" and workbook["待办"]["C5"].data_type == "s"


@pytest.mark.parametrize("options", [{"theme_color": "#123456"}, {"theme_color": "../"}, {"path": "非授权.xlsx"}, {"writer_params": {"template": "旧文件.xlsx"}}])
def test_workbook_rejects_unknown_theme_or_path_before_access(options):
    publish = Mock()
    resolve = Mock(side_effect=AssertionError("无效请求不可读取数据"))
    tools = AssistantSkills(Mock(spec=[]), None, None, publish=publish, resolve=resolve)
    with pytest.raises(ValueError):
        tools.call("hscredit_export_workbook", {"blocks": [{"type": "fields", "reference": "a" * 32}, _TABLE], **options})
    publish.assert_not_called()


def test_regular_table_still_requires_local_workspace_publish_permission():
    tools = AssistantSkills(Mock(spec=[]), None, None)
    with pytest.raises(ValueError, match="工作台"):
        tools.call("hscredit_export_workbook", {"blocks": [_TABLE]})


@pytest.mark.parametrize("features", [["评分"], ["评分", "金额"]])
def test_legacy_bins_use_same_themes_for_single_and_multiple_sheets(tmp_path, features):
    from hscredit.web.assistant_exports import export_skill

    ws = Workspace(tmp_path / "平台")
    meta = ws.add_dataset(pd.DataFrame({"评分": range(40), "金额": range(40), "FPD": [1, 0] * 20}), "样本")
    args = {"skill": "hsexcel", "features": features, "target": "FPD", "theme_color": "fe7715"}
    path, result = export_skill(ws, meta, args, tmp_path / "导出")
    assert result["主题色"] == "#FE7715"
    with closing(load_workbook(path)) as book:
        assert len(book.sheetnames) == len(features)
        for sheet in book:
            assert sheet["B4"].fill.fgColor.rgb[-6:] == "FE7715"
