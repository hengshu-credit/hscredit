"""本机工作台的 Excel 表块协议，支持用户提供的表格、可见目录和版本引用。"""

import math
from copy import deepcopy
from itertools import chain

import pandas as pd
from jsonschema import Draft202012Validator

from ..skills_runtime.excel_policy import normalize_theme_color
from .assistant_catalog import AssistantCatalog
from .assistant_exports import BIN_FEATURES, EXCEL_THEME, bin_blocks, render_workbook, validate_bins
from .assistant_tools import _BINS, _FIELD, _LABEL, _tool, field_summary, table_snapshot
from .dictionary_labels import feature_map

_REFERENCE = {"type": "string", "pattern": "^[0-9a-f]{32}$", "description": "本轮手动引用或 hscredit_datasets 返回的表格 reference"}
_COLUMNS = {"type": "array", "items": _FIELD, "minItems": 1, "maxItems": 128, "uniqueItems": True}
_CELL = {"type": ["string", "number", "boolean", "null"], "maxLength": 4000, "minimum": -1e100, "maximum": 1e100}
_ROWS = {"type": "array", "maxItems": 1000, "items": {"type": "array", "minItems": 1, "maxItems": 128, "items": _CELL}}
_CATALOG = {"query": {"type": "string", "maxLength": 150, "description": "按数据集名称片段筛选，省略时包括全部可见数据集"}}


def _block(kind, description, properties, *required):
    return {
        "type": "object",
        "description": description,
        "additionalProperties": False,
        "required": ["type", *required],
        "properties": {
            "type": {"type": "string", "enum": [kind]},
            "sheet_name": {**_FIELD, "description": "相同名称在同表纵向追加，不同名称分表"},
            "title": {"type": "string", "minLength": 1, "maxLength": 240},
            **properties,
        },
    }


_BLOCKS = [
    _block("table", "直接写入用户指定的普通表格或已核实的结果。columns 为表头，rows 为逐行内容，无需平台数据集、引用或标签。可用 percent_cols 指定百分比列。", {"columns": _COLUMNS, "rows": _ROWS, "percent_cols": _COLUMNS}, "columns", "rows"),
    _block("catalog", "数据集目录总览，含表格和图，自动覆盖全部匹配项，无需引用", _CATALOG),
    _block("catalog_fields", "目录中各表格数据集的全部字段明细，无需引用", _CATALOG),
    _block("fields", "指定版本的字段明细，features 省略时列出全部字段，不需要标签", {"reference": _REFERENCE, "features": _COLUMNS}, "reference"),
    _block("binning", "指定版本的多特征分箱统计，默认按特征分表", {"reference": _REFERENCE, "features": BIN_FEATURES, **_LABEL, **_BINS}, "reference", "features", "target"),
]
_TOOL = _tool(
    "hscredit_export_workbook",
    "本轮用户要求创建、保存或导出 Excel 时默认使用 hsexcel。普通表格使用 table，无需查数据集。可按 blocks 顺序组合多个工作表、目录、字段明细和分箱。不写入原始客户样本。",
    {
        "blocks": {"type": "array", "minItems": 1, "maxItems": 32, "items": {"oneOf": _BLOCKS}},
        "theme_color": EXCEL_THEME,
    },
    "blocks",
)
_VALIDATOR = Draft202012Validator(_TOOL["inputSchema"])


def workbook_definition():
    return deepcopy(_TOOL)


def _field_rows(workspace, meta, features=None):
    source = workspace.subsets.display_path(meta) if meta.get("splitting") else meta["name"]
    aliases = feature_map(meta)
    columns = {col["name"]: col for col in meta["columns"]}
    for name in features or columns:
        if name not in columns:
            raise ValueError("字段不存在，请用 hscredit_fields 核对指定版本的原始字段名")
        info = field_summary(meta, columns[name], aliases.get(name, ""))
        missing = info["缺失数"]
        yield {
            "数据集": source,
            "数据版本": meta.get("revision", 1),
            **info,
            "样本数": meta["rows"],
            "缺失率": missing / meta["rows"] if meta["rows"] and missing is not None else None,
        }


def _catalog_table(workspace, datasets, block):
    query = block.get("query", "").strip().casefold()
    matches = [meta for meta in datasets if query in meta["name"].casefold()]
    if not matches:
        raise ValueError("没有匹配的数据集，请核对目录范围")
    if block["type"] == "catalog":
        catalog = AssistantCatalog(workspace)
        rows = [{**catalog.dataset_summary(meta), "缺失率": meta.get("missing_rate"), "重复行数": meta.get("duplicates")} for meta in matches]
        return "数据集目录", pd.DataFrame(rows)
    tables = [meta for meta in matches if meta.get("kind") != "graph"]
    if not tables:
        # 全图目录仍应能和空字段表一起交付。
        return "字段明细", pd.DataFrame(columns=["数据集", "数据版本", "字段", "中文名", "类型", "缺失数", "唯一值数", "用途", "样本数", "缺失率"])
    return "字段明细", pd.DataFrame(row for meta in tables for row in _field_rows(workspace, meta))


def _inline_table(block):
    columns, rows = block["columns"], block["rows"]
    if any(not name.strip() for name in columns) or any(len(row) != len(columns) for row in rows):
        raise ValueError("表格列名不能为空，每行的值数必须与列数相同")
    if any(isinstance(value, float) and not math.isfinite(value) for row in rows for value in row):
        raise ValueError("表格只接受有限数值，缺失值请用 null")
    if not set(block.get("percent_cols", [])).issubset(columns):
        raise ValueError("百分比列必须出现在表头中")
    return pd.DataFrame(rows, columns=columns, dtype=object)


def _prepare(workspace, blocks, resolve):
    # 在读取任何分箱数据前锁定所有引用，限制整份工作簿的投影量。
    snapshots, prepared = {}, []
    datasets = None
    projected = cells = count = 0
    for block in blocks:
        kind = block["type"]
        if any(not block[key].strip() for key in ("title", "sheet_name") if key in block):
            raise ValueError("工作表名称和标题不能为空白")
        if "reference" in block:
            ref = block["reference"]
            if ref not in snapshots:
                target = resolve(ref)
                if not target or target[1]:
                    raise ValueError("请用 hscredit_datasets 获取本轮有效的表格数据引用")
                binding, _ = target
                snapshots[ref] = table_snapshot(workspace, binding.dataset_id, binding.revision)
            meta = snapshots[ref]
        if kind == "binning":
            projected += validate_bins(meta, block)
            count += len(block["features"])
            # 生成器延迟到整份请求通过校验后再投影样本。
            prepared.append(bin_blocks(workspace, meta, block))
            continue
        options = {"percent_cols": ["缺失率"]}
        if kind == "fields":
            name, table = "字段明细", pd.DataFrame(_field_rows(workspace, meta, block.get("features")))
        elif kind == "table":
            name, table = "汇总表", _inline_table(block)
            options = {"percent_cols": block.get("percent_cols", [])}
        else:
            if datasets is None:
                datasets = workspace.list("datasets", include_examples=False)
            name, table = _catalog_table(workspace, datasets, block)
        count += 1
        cells += table.size
        if cells > 500_000:
            raise ValueError("工作簿表格超过 50 万个单元格，请按数据集名称筛选或分批导出")
        prepared.append([(block.get("sheet_name", name), block.get("title", name), table, options)])
    if count > 64 or projected > 5_000_000:
        raise ValueError("工作簿最多 64 个内容块，分箱投影最多 500 万个单元格，请分批导出")
    return chain.from_iterable(prepared)


def export_workbook(workspace, arguments, directory, resolve):
    """集中校验并只发布完整工作簿，引用令牌和样本值不进入工作簿。"""
    color = arguments.get("theme_color") if isinstance(arguments, dict) else None
    theme = normalize_theme_color(color) if color is not None else None
    if not _VALIDATOR.is_valid(arguments):
        raise ValueError("请核对 blocks 的类型和参数。fields 需要 reference，binning 还需 features 和 target，table 需要 columns 和 rows")
    blocks = arguments["blocks"]
    layout = _prepare(workspace, blocks, resolve)
    name = "数据集总览" if all(b["type"] in {"catalog", "catalog_fields"} for b in blocks) else "综合工作簿"
    return render_workbook(directory, name, layout, theme_color=theme)
