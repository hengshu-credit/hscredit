"""Excel 技能和其他领域操作共用的表块排版、单元格写入和事务发布。"""

import math
import re
from collections.abc import Mapping
from contextlib import closing, nullcontext
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE, MergedCell
from openpyxl.utils.cell import coordinate_to_tuple

from ...excel import ExcelWriter, dataframe2excel
from ...excel.writer import literal_strings
from ..artifacts import summarize_dataframe
from ..errors import SkillExecutionError
from ..registry import OperationSpec
from .binning import _parameters, _safe_sheet_name
from .common import input_value, invalid, resolve


def _coordinate(cell, field):
    if isinstance(cell, str) and re.fullmatch(r"[a-zA-Z]{1,3}[1-9][0-9]{0,6}", cell):
        row, column = coordinate_to_tuple(cell.upper())
        if row <= 1048576 and column <= 16384:
            return cell.upper()
    raise invalid(f"{field} 须为有效的 Excel 单元格坐标，例如 B5", field)


def _freeze_panes(options):
    cell = options.pop("freeze_panes", None)
    return _coordinate(cell, "parameters.freeze_panes") if cell is not None else None


def _check_value(value, field):
    if isinstance(value, str):
        if len(value) > 32767 or ILLEGAL_CHARACTERS_RE.search(value):
            raise invalid("单元格文本超过 32767 字符或含有非法控制字符", field)
    elif value is not None and (not isinstance(value, (int, float)) or not math.isfinite(value)):
        raise invalid("单元格只接受文本、有限数字、布尔值或空值", field)


def _inline_table(spec, field):
    if set(spec) != {"kind", "columns", "rows"}:
        raise invalid("内联表需要且只接受 kind、columns 和 rows", field)
    columns, rows = spec["columns"], spec["rows"]
    if not isinstance(columns, list) or not columns or any(not isinstance(c, str) or not c.strip() for c in columns) or len(set(columns)) != len(columns):
        raise invalid("内联表列名必须为不重复的非空字符串", f"{field}.columns")
    for name in columns:
        _check_value(name, f"{field}.columns")
    if not isinstance(rows, list):
        raise invalid("内联表 rows 必须为二维数组", f"{field}.rows")
    for i, row in enumerate(rows):
        if not isinstance(row, list) or len(row) != len(columns):
            raise invalid("内联表每行的值数必须与列数一致", f"{field}.rows[{i}]")
        for j, value in enumerate(row):
            _check_value(value, f"{field}.rows[{i}][{j}]")
    # 混合类型保留原始布尔值、空值和前导零，不经 CSV 或数值类型推断。
    return pd.DataFrame(rows, columns=columns, dtype=object)


def _template_path(context, name):
    if not isinstance(name, str) or not name.strip():
        raise invalid("template 必须为输入工作簿的名称", "parameters.template")
    spec = context.request.inputs.get(name)
    field = f"inputs.{name}"
    if not isinstance(spec, Mapping) or spec.get("kind") != "file" or set(spec) - {"kind", "path", "max_file_bytes"}:
        raise invalid("模板须引用已声明的 .xlsx 文件，只接受 kind、path 和 max_file_bytes", field)
    raw = spec.get("path")
    if not isinstance(raw, str) or not raw.strip():
        raise invalid("模板需要文件路径", f"{field}.path")
    path = Path(raw).expanduser().resolve()
    if path.suffix.lower() != ".xlsx":
        raise invalid("模板仅支持 .xlsx 工作簿", f"{field}.path")
    if not path.is_file():
        raise SkillExecutionError(code="INPUT_NOT_FOUND", message="输入工作簿不存在", field=f"{field}.path")
    if "max_file_bytes" in spec:
        limit = spec["max_file_bytes"]
        if type(limit) is not int or limit <= 0:
            raise invalid("max_file_bytes 必须为正整数", f"{field}.max_file_bytes")
        if path.stat().st_size > limit:
            raise SkillExecutionError(code="INPUT_LIMIT_EXCEEDED", message="工作簿超过 max_file_bytes 限制", field=field)
    return str(path)


def _excel_blocks(context, blocks, defaults, template=None):
    """先解析布局，再解析样式中的输入引用，避免把仅含 input 的块替换成表。"""
    if not isinstance(blocks, list) or not blocks:
        raise invalid("请提供输入表或指定非空的 blocks 列表", "parameters.blocks")
    tables = {}
    for i, block in enumerate(blocks):
        field = f"parameters.blocks[{i}]"
        if not isinstance(block, Mapping) or set(block) - {"input", "sheet_name", "title", "options"}:
            raise invalid("表块只接受 input、sheet_name、title 和 options", field)
        name = block.get("input")
        if not isinstance(name, str) or not name.strip() or name not in context.request.inputs or name == template:
            raise invalid("表块的 input 必须引用已声明的输入表，不能使用模板", f"{field}.input")
        sheet = block.get("sheet_name", name)
        if not isinstance(sheet, str) or not sheet.strip():
            raise invalid("工作表名称必须为非空字符串", f"{field}.sheet_name")
        options = block.get("options", {})
        if not isinstance(options, Mapping) or {"writer_params", "title", "start_row"}.intersection(options):
            raise invalid("options 必须为对象，不能包含 writer_params、title 或 start_row", f"{field}.options")
        spec = context.request.inputs[name]
        inline = isinstance(spec, Mapping) and spec.get("kind") == "table"
        params = {**defaults, **options}
        params.setdefault("index", not inline)
        params.setdefault("decimal", None)
        if inline:
            params.setdefault("auto_width", True)
        if "title" in block:
            params["title"] = block["title"]
        if params.get("title") is not None and not isinstance(params["title"], str):
            raise invalid("表块标题必须是字符串或空值", f"{field}.title")
        if not isinstance(params["index"], bool):
            raise invalid("index 必须为布尔值", f"{field}.options.index")
        forwarded = {"merge_column", "index", "merge", "merge_index", "merge_header", "freeze_panes"}
        _parameters(
            dataframe2excel,
            {key: value for key, value in params.items() if key not in forwarded},
            reserved=("data", "excel_writer", "sheet_name", "writer_params"),
        )
        if name not in tables:
            table = _inline_table(spec, f"inputs.{name}") if inline else input_value(context, name)
            if not isinstance(table, pd.DataFrame) or not len(table.columns):
                raise invalid(f"inputs.{name} 必须是至少包含一列的表格", f"inputs.{name}")
            tables[name] = table
        yield sheet, tables[name], resolve(context, params)


def _cell_edits(cells):
    if not isinstance(cells, list) or not cells:
        raise invalid("cells 必须为非空的单元格列表", "parameters.cells")
    for i, item in enumerate(cells):
        field = f"parameters.cells[{i}]"
        if not isinstance(item, Mapping) or set(item) not in ({"sheet_name", "cell", "value"}, {"sheet_name", "cell", "formula"}):
            raise invalid("单元格需要 sheet_name、cell 和 value 或 formula 其中一项", field)
        sheet = item["sheet_name"]
        if not isinstance(sheet, str) or not sheet.strip():
            raise invalid("工作表名称必须为非空字符串", f"{field}.sheet_name")
        coordinate = _coordinate(item["cell"], f"{field}.cell")
        formula = "formula" in item
        value = item["formula"] if formula else item["value"]
        if formula and (not isinstance(value, str) or not value.startswith("=") or not value[1:].strip()):
            raise invalid("公式必须以等号开头，且包含表达式", f"{field}.formula")
        _check_value(value, field)
        yield sheet, coordinate, value, formula


def publish_workbook(context, staged: Path) -> list:
    """回读实际工作表清单后再登记制品，普通表格和完整报告共用同一发布边界。"""
    if not staged.is_file():
        raise SkillExecutionError(code="ARTIFACT_WRITE_FAILED", message=f"报告未生成 Excel 文件：{staged.name}")
    try:
        with closing(load_workbook(staged, read_only=True, data_only=False)) as workbook:
            sheets = workbook.sheetnames
            if not sheets:
                raise ValueError("工作簿没有工作表")
    except Exception as exc:
        raise SkillExecutionError(
            code="ARTIFACT_WRITE_FAILED",
            message=f"报告 Excel 无法重新打开：{exc}",
            cause=exc,
        ) from exc
    context.artifacts.publish(staged, f"{context.request.output.name}.xlsx", artifact_type="excel")
    return sheets


def _publish(context, layout, writer_params, *, append=False, cells=(), stack=True):
    """整份工作簿只保存一次。输入工作簿作为模板读取，绝不作为保存路径。"""
    staged = context.artifacts.stage_path(f"{context.request.output.name}.xlsx")
    with ExcelWriter(**writer_params).set_filename(str(staged)) as writer:
        existing = {ws.title for ws in writer.workbook if ws is not writer.style_sheet}
        used = {title.casefold() for title in writer.workbook.sheetnames}
        names, next_rows, frozen = {}, {}, {}

        def sheet_name(raw):
            if not stack or raw not in names:
                names[raw] = raw if raw in existing else _safe_sheet_name(raw, used)
            return names[raw]

        with literal_strings():
            for raw, table, options in layout:
                sheet = sheet_name(raw)
                if sheet in next_rows:
                    options["start_row"] = next_rows[sheet]
                elif append and sheet in existing:
                    ws = writer.workbook[sheet]
                    if ws.max_row > 1 or any(cell.value is not None for cell in ws[1]):
                        options["start_row"] = max(options.get("start_row", 2), ws.max_row + 2)
                freeze = _freeze_panes(options)
                if freeze and frozen.setdefault(sheet, freeze) != freeze:
                    raise invalid("同一工作表只能设置一个冻结位置", "parameters.blocks")
                # 写入器的返回坐标已计入标题、图片和多级表头，再留一行间隔。
                end_row, _ = dataframe2excel(table, writer, sheet_name=sheet, **options)
                next_rows[sheet] = end_row + 1
        for raw, coordinate, value, formula in cells:
            ws = writer.get_sheet_by_name(sheet_name(raw))
            if isinstance(ws[coordinate], MergedCell):
                raise invalid("请修改合并单元格左上角的起始单元格", "parameters.cells")
            # 用 style=None 保留已有格式。只有显式声明的公式才按公式写入。
            with nullcontext() if formula else literal_strings():
                writer.insert_value2sheet(ws, coordinate, value=value, style=None, decimal=None)
        for sheet, cell in frozen.items():
            writer.set_freeze_panes(sheet, cell)
    return publish_workbook(context, staged)


def write_tables(context, tables):
    """领域操作的每张结果表独占一页，同名表自动编号，保留计算精度和索引。"""
    layout = [(str(name), table, {"index": True, "auto_width": True, "decimal": None}) for name, table in tables if isinstance(table, pd.DataFrame)]
    return _publish(context, layout, {}, stack=False)


def _export(context, *, single):
    params = dict(context.request.parameters)
    writer_params = params.pop("writer_params", {})
    if not isinstance(writer_params, Mapping):
        raise invalid("writer_params 必须为对象", "parameters.writer_params")
    writer_params = resolve(context, writer_params)
    template = params.get("template")
    if "template" in params:
        if {"style_excel", "style_sheet_name"}.intersection(writer_params):
            raise invalid("template 与样式模板参数不能同时使用", "parameters.template")
        # 关闭样式页识别。已有工作簿中名为“初始化”的工作表也必须保留。
        writer_params.update(style_excel=_template_path(context, params.pop("template")), style_sheet_name=None)
    if single:
        if {"save", "excel_writer", "blocks", "cells"} & params.keys():
            raise invalid("单表导出只从 output 获取路径，多块内容或指定单元格请使用 workbook", "parameters")
        blocks = [{"input": "data", "sheet_name": params.pop("sheet_name", "数据")}]
        cells = []
    else:
        cells = list(_cell_edits(params.pop("cells"))) if "cells" in params else []
        blocks = params.pop("blocks", [{"input": name} for name in context.request.inputs if name != template])
    if blocks == [] and cells:
        if params:
            raise invalid("仅编辑单元格时不接受表格参数", "parameters")
        layout = []
    else:
        layout = list(_excel_blocks(context, blocks, params, template))
    sheets = _publish(context, layout, writer_params, append=template is not None, cells=cells)
    summary = summarize_dataframe(layout[0][1]) if single else {}
    return {"summary": {**summary, "sheets": sheets}}


def _excel_export(context):
    return _export(context, single=True)


def _excel_workbook(context):
    return _export(context, single=False)


def register_excel_operations(registry):
    registry.register(OperationSpec("hsexcel", "dataframe_to_excel", _excel_export))
    registry.register(OperationSpec("hsexcel", "workbook", _excel_workbook))
