"""数据字典的文件、只读查询和字面量预览，以及按数据版本保存的接口。"""

import ast
import csv
import io
import json
import math
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import List, Literal, Optional
from urllib.parse import quote
from zipfile import ZipFile

import pandas as pd
from fastapi import File, Form, HTTPException, Response, UploadFile
from openpyxl.styles import Alignment
from openpyxl.utils.exceptions import IllegalCharacterError
from pydantic import BaseModel, Field, StrictStr
from starlette.concurrency import run_in_threadpool

from hscredit.excel import ExcelWriter, dataframe2excel

from .database_import import DatabaseQueryRequest, query_dataframe
from .storage import MAX_DATASET_COLUMNS

MAX_BYTES = 5 * 1024 * 1024
MAX_ROWS = 10_000
MAX_COLUMNS = 80
HEADERS = ["字段名", "中文名称", "业务说明", "单位 / 取值"]


class DictionaryEntry(BaseModel):
    field: StrictStr
    name: StrictStr = Field(max_length=120)
    description: StrictStr = Field("", max_length=500)
    unit: StrictStr = Field("", max_length=500)

    class Config:
        extra = "forbid"


class DictionaryUpdate(BaseModel):
    expected_revision: int = Field(ge=1)
    expected_dictionary_revision: int = Field(ge=0)
    entries: List[DictionaryEntry] = Field(max_items=MAX_DATASET_COLUMNS)

    class Config:
        extra = "forbid"


class DictionaryExport(BaseModel):
    revision: Optional[int] = Field(None, ge=1)
    template: bool = False
    entries: Optional[List[DictionaryEntry]] = Field(None, max_items=MAX_DATASET_COLUMNS)

    class Config:
        extra = "forbid"


class DictionaryText(BaseModel):
    text: StrictStr = Field(max_length=MAX_BYTES)
    format: Literal["literal", "paste"] = "literal"


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        key = str(key)
        if key in result:
            raise ValueError(f"字典键「{key[:100]}」重复，请保留一项")
        result[key] = value
    return result


def _literal(node, depth=0):
    """只接收常量、列表、字典和 dict 的具名参数，绝不执行表达式。"""
    if depth > 24:
        raise ValueError("字典嵌套层数过多")
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, int, float, type(None))):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant) and type(node.operand.value) in (float, int):
        return -node.operand.value
    if isinstance(node, ast.List):
        return [_literal(item, depth + 1) for item in node.elts]
    if isinstance(node, ast.Dict) and all(isinstance(key, ast.Constant) and type(key.value) in (str, int) for key in node.keys):
        return _unique_pairs((key.value, _literal(value, depth + 1)) for key, value in zip(node.keys, node.values))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict" and not node.args and all(kw.arg for kw in node.keywords):
        return _unique_pairs((kw.arg, _literal(kw.value, depth + 1)) for kw in node.keywords)
    raise ValueError(f"第 {node.lineno} 行只允许填写字典或列表数据，不支持执行代码")


def _read_literal(text):
    try:
        return json.loads(text, object_pairs_hook=_unique_pairs)
    except json.JSONDecodeError:
        try:
            tree = ast.parse(text)
        except SyntaxError as exc:
            raise ValueError(f"第 {exc.lineno} 行，第 {exc.offset} 列附近格式有误，请检查引号、逗号和括号") from None
        if len(tree.body) == 1:
            statement = tree.body[0]
            if isinstance(statement, ast.Expr) or (isinstance(statement, ast.Assign) and len(statement.targets) == 1 and isinstance(statement.targets[0], ast.Name)):
                return _literal(statement.value)
        raise ValueError("请提供一个 JSON 对象、Python 字典或字段记录列表")


def _cell(value, depth=0):
    if depth > 24:
        raise ValueError("字典嵌套层数过多")
    if isinstance(value, dict):
        return "，".join(f"{key}={_cell(item, depth + 1)}" for key, item in value.items())
    if isinstance(value, list):
        return "、".join(_cell(item, depth + 1) for item in value)
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return ""
    return str(value).strip()


def _table(rows, **metadata):
    """原样保留列顺序，避免自动类型推断吞掉前导零或 NA 字段名。"""
    table = []
    size = 0
    for row in rows:
        if len(row) > MAX_COLUMNS or len(table) > MAX_ROWS:
            raise ValueError(f"字典最多支持 {MAX_ROWS} 行、{MAX_COLUMNS} 列")
        values = [_cell(value) for value in row]
        if not any(values):
            continue
        try:
            size += sum(len(value.encode("utf-8")) for value in values)
        except UnicodeError:
            raise ValueError("字典包含无效的 Unicode 字符，请检查文本编码") from None
        if size > MAX_BYTES:
            raise ValueError("字典内容过大，请缩小导入范围")
        if table and len(values) > len(table[0]):
            raise ValueError(f"第 {len(table) + 1} 行超出表头列数，请检查分隔符")
        table.append(values)
    if len(table) < 2 or len(table[0]) < 2:
        raise ValueError("请提供字段名、中文名称两列和至少一行字典数据")
    headers = [value or f"第 {i + 1} 列" for i, value in enumerate(table[0])]
    if len(set(headers)) != len(headers):
        raise ValueError("字典表头有重复列，请使用唯一的列名")
    return {"headers": headers, "rows": table[1:], **metadata}


def _mapping_rows(data):
    yield HEADERS
    for field, item in data.items():
        if not field.strip():
            raise ValueError("字段名不能为空")
        if isinstance(item, str):
            yield [field, item, "", ""]
            continue
        if not isinstance(item, dict):
            raise ValueError(f"字段「{field}」的值应为中文名称或包含名称的对象")
        values = {key.lower(): value for key, value in item.items()}
        name = next((values[k] for k in ("name", "label", "cn_name", "display_name", "alias", "中文名称", "中文名", "字段中文名", "字段名称", "别名") if k in values), None)
        if not isinstance(name, str):
            raise ValueError(f"请为字段「{field}」填写 name、label 或中文名称")
        description = next((values[k] for k in ("description", "desc", "comment", "业务说明", "字段说明", "字段描述", "说明", "描述", "备注") if k in values), "")
        units = [_cell(v) for k, v in values.items() if k in ("unit", "values", "enum", "value_map", "单位", "取值", "单位 / 取值", "取值说明", "枚举值")]
        yield [field, name, description, " · ".join(filter(None, units))]


def parse_dictionary(text):
    try:
        data = _read_literal(text.strip().lstrip("\ufeff"))
        if isinstance(data, dict) and data:
            return _table(_mapping_rows(data), fixedColumns=True)
        if isinstance(data, list) and data and all(isinstance(row, dict) for row in data):
            headers = list(dict.fromkeys(key for row in data for key in row))
            return _table(chain([headers], ([row.get(key) for key in headers] for row in data)))
    except RecursionError:
        raise ValueError("字典嵌套过深，请简化输入") from None
    raise ValueError("请提供非空的字段映射或由对象组成的记录列表")


def _delimited(text, *, paste=False):
    first = text.lstrip().split("\n", 1)[0]
    delimiter = "\t" if "\t" in first else ";" if ";" in first and "," not in first else ","
    try:
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
        if paste:
            first_row = next((row for row in reader if any(row)), [])
            if len(first_row) < 2:
                raise ValueError("请粘贴至少两列数据，用制表符或逗号分隔字段名和中文名称")
            if not any(v.strip().lower() in {"字段名", "原字段名", "字段", "变量名", "field", "field_name", "column", "column_name"} for v in first_row):
                return _table(chain([HEADERS, first_row], reader))
            return _table(chain([first_row], reader))
        return _table(reader)
    except csv.Error:
        raise ValueError("请检查字典的引号、分隔符和单元格长度") from None


def _file_preview(content, filename, encoding, sheet):
    suffix = Path(filename).suffix.lower()
    if suffix == ".xlsx":
        from openpyxl import load_workbook

        try:
            with ZipFile(io.BytesIO(content)) as archive:
                if sum(item.file_size for item in archive.infolist()) > 64 * 1024 * 1024:
                    raise ValueError("工作簿解压后过大，请只保留字典工作表")
            book = load_workbook(io.BytesIO(content), read_only=True, data_only=True, keep_links=False)
            try:
                sheets = [ws.title for ws in book.worksheets]
                if not sheets or (sheet and sheet not in sheets):
                    raise ValueError("请选择有效的 Excel 工作表")
                ws = book[sheet or sheets[0]]
                try:
                    if (ws.max_row or 0) > MAX_ROWS + 1 or (ws.max_column or 0) > MAX_COLUMNS:
                        raise ValueError(f"字典最多支持 {MAX_ROWS} 行、{MAX_COLUMNS} 列")
                    return _table(ws.values, sheets=sheets, sheet=ws.title)
                except ValueError as exc:
                    if len(sheets) == 1:
                        raise
                    # 首张表可能是封面，仍需返回工作表列表让用户切换。
                    return {"headers": [], "rows": [], "sheets": sheets, "sheet": ws.title, "error": f"{exc}，请切换工作表或更换文件"}
            finally:
                book.close()
        except ValueError:
            raise
        except Exception:
            raise ValueError("无法读取 Excel 文件，请检查工作簿格式") from None
    try:
        if suffix in {".json", ".dict", ".txt"}:
            return parse_dictionary(content.decode("utf-8-sig"))
        if suffix == ".csv" and encoding in {"utf-8", "utf-8-sig", "gb18030"}:
            return _delimited(content.decode(encoding).lstrip("\ufeff"))
    except UnicodeError:
        raise ValueError("文件编码不匹配，请检查文件编码后重试") from None
    raise ValueError("请上传 CSV、XLSX、JSON、Dict 或 TXT 格式的字典文件")


def _export_frame(data, request):
    """按原始列序补齐未映射字段。显式传入的草稿可以清空已保存的说明。"""
    fields = [col["name"] for col in data["columns"]]
    if any(len(field) > 32767 for field in fields):
        raise ValueError("字段名超过 Excel 单元格的 32767 字符上限")
    entries = []
    if not request.template:
        if request.entries is None:
            entries = data.get("dictionary", [])
        else:
            entries = [(row.field, row.name, row.description, row.unit) for row in request.entries]
    frame = pd.DataFrame(entries, columns=["field", "name", "description", "unit"], dtype=object).set_index("field")
    if not frame.index.is_unique or not frame.index.isin(fields).all():
        raise ValueError("字典中存在重复或不属于当前数据集的字段")
    frame = frame.reindex(fields).fillna("").reset_index()
    frame.columns = HEADERS
    return frame


def _dictionary_workbook(frame, title):
    """用平台统一样式写出单表，首行保留导入时识别的四个列名。"""
    with TemporaryDirectory() as directory:
        path = Path(directory) / "dictionary.xlsx"
        with ExcelWriter().set_filename(str(path)) as writer:
            sheet = writer.get_sheet_by_name(title)
            dataframe2excel(frame, writer, sheet_name=sheet, start_row=1, start_col=1, index=False, decimal=None, auto_filter=True, auto_width=True, custom_cols=HEADERS, custom_format="@")
            writer.set_freeze_panes(sheet, "B2")
            # 表头和所有数据行共用工作表行高，长说明不再单独撑高某一行。
            sheet.sheet_format.defaultRowHeight = 26
            sheet.sheet_format.customHeight = True
            for column, minimum in zip("ABCD", (28, 26, 54, 32)):
                writer.set_column_width(sheet, column, max(minimum, sheet.column_dimensions[column].width))
            alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
            for row in sheet.iter_rows(min_row=2):
                for cell in row:
                    # 公式样文本与 Excel 错误码也是合法的字典内容，回导时需保留原文。
                    if cell.data_type in {"f", "e"}:
                        cell.data_type = "s"
                    cell.alignment = alignment
        return path.read_bytes()


def install_dictionary(app, workspace):
    def dictionary_source(identifier, revision=None):
        data = workspace.dataset_version(identifier, revision, include_examples=False)
        if data.get("kind") == "graph":
            raise ValueError("图数据集不支持字段字典")
        return data

    @app.get("/api/datasets/{identifier}/dictionary")
    def dictionary(identifier: str):
        data = dictionary_source(identifier)
        return {"revision": data.get("revision", 1), "dictionary_revision": data.get("dictionary_revision", 0), "dictionary": data.get("dictionary", [])}

    @app.post("/api/datasets/{identifier}/dictionary/export")
    def export_dictionary(identifier: str, request: DictionaryExport):
        data = dictionary_source(identifier, request.revision)
        title = "字典模板" if request.template else "数据字典"
        filename = quote(f"{data['name']}-{title}.xlsx", safe="")
        try:
            content = _dictionary_workbook(_export_frame(data, request), title)
        except IllegalCharacterError:
            raise ValueError("字典包含 Excel 不支持的控制字符，请清理后重试") from None
        return Response(content, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", headers={"Content-Disposition": f"attachment; filename*=UTF-8''{filename}"})

    @app.put("/api/datasets/{identifier}/dictionary")
    def save_dictionary(identifier: str, request: DictionaryUpdate):
        entries = [{"field": row.field, "name": row.name.strip(), "description": row.description.strip(), "unit": row.unit.strip()} for row in request.entries]
        return workspace.save_dictionary(identifier, entries, expected_revision=request.expected_revision, expected_dictionary_revision=request.expected_dictionary_revision)

    @app.post("/api/datasets/dictionary/file")
    def file_preview(file: UploadFile = File(...), encoding: str = Form("utf-8-sig"), sheet: str = Form("")):
        content = file.file.read(MAX_BYTES + 1)
        if len(content) > MAX_BYTES:
            raise HTTPException(413, "字典文件不能超过 5 MB")
        return _file_preview(content, file.filename or "", encoding, sheet)

    @app.post("/api/datasets/dictionary/parse")
    def text_preview(request: DictionaryText):
        if len(request.text.encode("utf-8")) > MAX_BYTES:
            raise HTTPException(413, "字典内容不能超过 5 MB")
        return _delimited(request.text, paste=True) if request.format == "paste" else parse_dictionary(request.text)

    @app.post("/api/datasets/dictionary/database")
    async def database_preview(request: DatabaseQueryRequest):
        frame = await query_dataframe(request, limits=(MAX_ROWS, MAX_COLUMNS))
        return await run_in_threadpool(_table, chain([frame.columns], frame.astype(object).where(frame.notna(), None).itertuples(index=False, name=None)))
