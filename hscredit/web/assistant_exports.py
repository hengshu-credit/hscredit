"""将助手当前快照的聚合分箱表交给内嵌绘图和 Excel 技能。"""

import math
import re
from pathlib import Path

from jsonschema import Draft202012Validator

from .assistant_tools import _BINS, _FIELD, _LABEL, _STATS, _bin_table, _label_config, validate_features
from .form_catalog import METHOD_NAMES

EXPORT_PROPERTIES = {
    "skill": {"type": "string", "enum": ["hsviz", "hsexcel"], "description": "hsviz 生成分箱坏率图 PNG，hsexcel 生成分箱统计工作簿 XLSX"},
    "features": {"type": "array", "items": _FIELD, "minItems": 1, "maxItems": 1, "description": "一个决策时可用的数值字段"},
    **_LABEL,
    **_BINS,
}
EXPORT_REQUIRED = ["skill", "features", "target"]
_VALIDATOR = Draft202012Validator({"type": "object", "properties": EXPORT_PROPERTIES, "required": EXPORT_REQUIRED, "additionalProperties": False})


def _render(skill, table, title, directory):
    """只将汇总表作为内存对象传给固定操作，输出目录由服务端的临时工作区决定。"""
    from ..core.viz.utils import _threaded_agg_rendering
    from ..skills_runtime import execute_skill
    from ..skills_runtime.operations import register_excel_operations, register_viz_operations
    from ..skills_runtime.registry import OperationRegistry

    registry = OperationRegistry()
    if skill == "hsviz":
        register_viz_operations(registry)
        operation, name, fmt = "plot", "分箱坏率图", "png"
        parameters = {"plot": "bin_plot", "kwargs": {"title": title, "figsize": [12, max(6, 2 + len(table) * 0.55)], "dpi": 150}}
    else:
        register_excel_operations(registry)
        operation, name, fmt = "dataframe_to_excel", "分箱统计", "xlsx"
        table = table.set_index("分箱")
        parameters = {
            "sheet_name": name,
            "title": title,
            "decimal": None,
            "auto_width": True,
            "percent_cols": ["样本占比", "坏样本率", "分档KS值"],
            "condition_cols": ["样本占比", "坏样本率"],
            "color_cols": ["分档KS值"],
            "custom_cols": ["分档WOE值", "分档IV值", "LIFT值", "指标IV值"],
            "custom_format": "0.0000",
        }
    request = {
        "version": "1",
        "operation": operation,
        "inputs": {"data": {"kind": "object_ref", "ref": "bins"}},
        "parameters": parameters,
        "output": {"directory": str(directory), "name": name, "format": fmt},
        "environment": {"mode": "current", "install_missing": False},
    }
    with _threaded_agg_rendering():
        receipt = execute_skill(skill, request, objects={"bins": table}, registry=registry)
    (item,) = receipt["artifacts"]
    path = Path(item["path"]).resolve(strict=True)
    if directory not in path.parents or path.name != f"{name}.{fmt}" or not path.is_file():
        raise ValueError("技能未生成预期文件")
    return path, operation


def export_skill(workspace, meta, args, output_dir):
    """生成一个聚合制品，返回供调用端投递的临时文件和可向模型公开的数字摘要。

    :param workspace: 平台工作区。
    :param meta: 已核对版本的表格快照元数据。
    :param args: 去除引用编号后的导出参数。
    :param output_dir: 由平台提供的独立临时目录。
    """
    if not _VALIDATOR.is_valid(args) or any(isinstance(value, float) and not math.isfinite(value) for value in args.values()):
        raise ValueError("请核对导出技能、字段、标签及分箱参数")
    feature, target = args["features"][0], args["target"]
    validate_features(meta, [feature], target)
    if not any(col["name"] == feature and col["kind"] == "numeric" for col in meta["columns"]):
        raise ValueError("分箱图和工作簿仅支持数值特征")
    if meta["rows"] * 2 > 5_000_000:
        raise ValueError("投影超过 500 万个单元格，请使用平台后台任务")
    labels = _label_config(args)
    method = args.get("method", "quantile")
    try:
        data = workspace.read_snapshot_columns(meta, [feature, target])
        label, table = _bin_table(data, labels, feature, method, int(args.get("bins", 5)))
        table = table[[*_STATS, "指标IV值"]].copy()
        table.attrs.clear()
        # 固定标题前缀，字段名仅作为展示文本，禁用其中的控制符和数学标记。
        positive = args.get("positive_label", 1)
        condition = f"{target[:24]} > {args['dpd']}" if "dpd" in args else f"{target[:24]} = {positive if not isinstance(positive, str) else '指定正类'}"
        title = re.sub(r"[\x00-\x1f$]", " ", f"{METHOD_NAMES[method]}分箱 · {feature[:32]} · {condition}")
        path, operation = _render(args["skill"], table, title, Path(output_dir).resolve())
    except Exception:
        # 库异常和默认制品清单可能包含本机路径、样本值，不将它们透传给模型。
        raise ValueError("导出失败，请检查有效标签、特征分布及绘图和工作簿依赖") from None
    total, bad = int(table["样本总数"].sum()), int(table["坏样本数"].sum())
    return path, {
        "技能": args["skill"],
        "操作": operation,
        "数据版本": meta.get("revision", 1),
        "字段": feature,
        "标签": label,
        "方法": METHOD_NAMES[method],
        "分箱数": len(table),
        "有效样本数": total,
        "坏样本数": bad,
        "坏样本率": bad / total,
        "指标IV值": float(table["指标IV值"].iloc[0]),
    }
