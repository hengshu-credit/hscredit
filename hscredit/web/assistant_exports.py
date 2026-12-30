"""通过内嵌技能生成分箱图、统计表和多内容工作簿。"""

import math
import re
from contextlib import nullcontext
from pathlib import Path

from jsonschema import Draft202012Validator

from .assistant_tools import _BINS, _FIELD, _LABEL, _STATS, _bin_table, _label_config, validate_features
from .form_catalog import METHOD_NAMES

BIN_FEATURES = {"type": "array", "items": _FIELD, "minItems": 1, "maxItems": 32, "uniqueItems": True, "description": "决策时可用的数值字段，PNG 仅一个，Excel 可传多个"}
EXPORT_PROPERTIES = {
    "skill": {"type": "string", "enum": ["hsviz", "hsexcel"], "description": "hsviz 生成单特征分箱图 PNG，hsexcel 导出一个或多个特征的分箱统计 XLSX"},
    "features": BIN_FEATURES,
    **_LABEL,
    **_BINS,
}
EXPORT_REQUIRED = ["skill", "features", "target"]
_VALIDATOR = Draft202012Validator({"type": "object", "properties": EXPORT_PROPERTIES, "required": EXPORT_REQUIRED, "additionalProperties": False})
_BIN_FORMAT = {
    "percent_cols": ["样本占比", "坏样本率", "分档KS值"],
    "condition_cols": ["样本占比", "坏样本率"],
    "color_cols": ["分档KS值"],
    "custom_cols": ["分档WOE值", "分档IV值", "LIFT值", "指标IV值"],
    "custom_format": "0.0000",
}


def _render(directory, name, operation, tables, parameters):
    """仅开放固定的内存对象调用，发布前核对技能返回的实际文件。"""
    from ..excel.writer import literal_strings
    from ..skills_runtime import execute_skill
    from ..skills_runtime.operations import register_excel_operations, register_viz_operations
    from ..skills_runtime.registry import OperationRegistry

    registry = OperationRegistry()
    if operation == "plot":
        from ..core.viz.utils import _threaded_agg_rendering

        register_viz_operations(registry)
        skill, fmt, rendering = "hsviz", "png", _threaded_agg_rendering()
    else:
        register_excel_operations(registry)
        skill, fmt, rendering = "hsexcel", "xlsx", nullcontext()
    directory = Path(directory).resolve()
    request = {
        "version": "1",
        "operation": operation,
        "inputs": {key: {"kind": "object_ref", "ref": key} for key in tables},
        "parameters": parameters,
        "output": {"directory": str(directory), "name": name, "format": fmt},
        "environment": {"mode": "current", "install_missing": False},
    }
    # 数据集名称、字段名及自定义表中的公式样文本均按原文写入。
    with rendering, literal_strings():
        receipt = execute_skill(skill, request, objects=tables, registry=registry)
    (item,) = receipt["artifacts"]
    path = Path(item["path"]).resolve(strict=True)
    if directory not in path.parents or path.name != f"{name}.{fmt}" or not path.is_file():
        raise ValueError("技能未生成预期文件")
    return path, receipt["summary"]


def render_workbook(directory, name, blocks):
    """将服务端装配好的表块一次性交给 workbook，回执不含表格内容或临时路径。"""
    tables, layout = {}, []
    for sheet, title, frame, options in blocks:
        key = f"t{len(tables)}"
        tables[key] = frame
        layout.append({"input": key, "sheet_name": sheet, "title": title, "options": options})
    try:
        path, summary = _render(directory, name, "workbook", tables, {"blocks": layout, "index": False, "decimal": None, "auto_width": True})
        return path, {"技能": "hsexcel", "操作": "workbook", "工作表": summary["sheets"], "内容块数": len(layout)}
    except Exception:
        raise ValueError("工作簿导出失败，请核对表格内容、格式及工作簿依赖") from None


def validate_bins(meta, args):
    """读取前验证特征、标签口径和整块投影规模。"""
    features = args["features"]
    validate_features(meta, features, args["target"])
    numeric = {col["name"] for col in meta["columns"] if col["kind"] == "numeric"}
    if not numeric.issuperset(features):
        raise ValueError("分箱导出请选择数值特征，查看其他类型的字段明细请用 fields")
    if isinstance(args.get("positive_label"), float) and not math.isfinite(args["positive_label"]):
        raise ValueError("正类取值必须为有限数值")
    _label_config(args)
    return meta["rows"] * (len(features) + 1)


def bin_tables(workspace, meta, args):
    """单次投影固定版本，所有特征复用平台的分箱和标签计算。"""
    features, target = args["features"], args["target"]
    labels, method = _label_config(args), args.get("method", "quantile")
    positive = args.get("positive_label", 1)
    condition = f"{target} > {args['dpd']}" if "dpd" in args else f"{target} = {positive if not isinstance(positive, str) else '指定正类'}"
    try:
        data = workspace.read_snapshot_columns(meta, [*features, target])
        results = []
        for feature in features:
            label, table = _bin_table(data, labels, feature, method, int(args.get("bins", 5)))
            table = table[[*_STATS, "指标IV值"]].copy()
            table.attrs.clear()
            title = re.sub(r"[\x00-\x1f$]", " ", f"{METHOD_NAMES[method]}分箱 · {feature} · {condition}")
            results.append((feature, label, title, table))
        return results
    except Exception:
        raise ValueError("分箱导出失败，请检查有效标签及特征分布") from None


def bin_blocks(workspace, meta, args):
    source = workspace.subsets.display_path(meta) if meta.get("splitting") else meta["name"]
    for feature, _, title, table in bin_tables(workspace, meta, args):
        # 不同快照的同名特征可以放到同一张表，要保留各自的来源和口径。
        title = f"{source} · 版本 {meta.get('revision', 1)} · {title}"
        if args.get("title"):
            title = f"{args['title']} · {title}"
        yield args.get("sheet_name", feature), title, table, _BIN_FORMAT


def export_skill(workspace, meta, args, output_dir):
    """兼容原单字段图表和回执，多字段分箱自动写入同一个工作簿。"""
    if not _VALIDATOR.is_valid(args):
        raise ValueError("请核对导出技能、字段、标签及分箱参数")
    if args["skill"] == "hsviz" and len(args["features"]) != 1:
        raise ValueError("分箱图每次请选择一个数值字段")
    if validate_bins(meta, args) > 5_000_000:
        raise ValueError("投影超过 500 万个单元格，请使用平台后台任务")
    if len(args["features"]) > 1:
        path, result = render_workbook(output_dir, "分箱统计", bin_blocks(workspace, meta, args))
        return path, {**result, "数据版本": meta.get("revision", 1), "字段": args["features"]}

    ((feature, label, title, table),) = bin_tables(workspace, meta, args)
    try:
        if args["skill"] == "hsviz":
            operation = "plot"
            parameters = {"plot": "bin_plot", "kwargs": {"title": title, "figsize": [12, max(6, 2 + len(table) * 0.55)], "dpi": 150}}
            path, _ = _render(output_dir, "分箱坏率图", operation, {"data": table}, parameters)
        else:
            operation = "dataframe_to_excel"
            parameters = {"sheet_name": "分箱统计", "title": title, "decimal": None, "auto_width": True, **_BIN_FORMAT}
            path, _ = _render(output_dir, "分箱统计", operation, {"data": table.set_index("分箱")}, parameters)
    except Exception:
        raise ValueError("导出失败，请检查有效标签、特征分布及绘图和工作簿依赖") from None
    total, bad = int(table["样本总数"].sum()), int(table["坏样本数"].sum())
    return path, {
        "技能": args["skill"],
        "操作": operation,
        "数据版本": meta.get("revision", 1),
        "字段": feature,
        "标签": label,
        "方法": METHOD_NAMES[args.get("method", "quantile")],
        "分箱数": len(table),
        "有效样本数": total,
        "坏样本数": bad,
        "坏样本率": bad / total,
        "指标IV值": float(table["指标IV值"].iloc[0]),
    }
