"""通过内嵌技能生成分箱图、统计表和多内容工作簿。"""

import math
import re
from contextlib import nullcontext
from pathlib import Path

from jsonschema import Draft202012Validator

from ..skills_runtime.excel_policy import THEME_COLORS, normalize_theme_color
from .assistant_tools import _BINS, _FIELD, _LABEL, _STATS, _bin_table, _label_config, read_skill_frame, validate_features
from .form_catalog import METHOD_NAMES
from .targets import label_map

BIN_FEATURES = {"type": "array", "items": _FIELD, "minItems": 1, "maxItems": 32, "uniqueItems": True, "description": "决策时可用的字段。分箱支持数值和类别，按箱号显示类别"}
EXCEL_THEME = {"type": ["string", "null"], "maxLength": 7, "description": f"整份 Excel 共用一个主题色。省略或传 default 使用 {THEME_COLORS[0]}。可选色卡为 " + "、".join(THEME_COLORS)}
PLOT_NAMES = {
    "bin_plot": "分箱坏率图",
    "hist_plot": "直方图",
    "corr_plot": "相关性热力图",
    "roc_plot": "ROC曲线",
    "ks_plot": "KS曲线",
    "pr_plot": "PR曲线",
    "gain_plot": "累计增益曲线",
    "lift_plot": "提升图",
    "calibration_plot": "概率校准图",
}
EXPORT_PROPERTIES = {
    "skill": {"type": "string", "enum": ["hsviz", "hsexcel"], "description": "hsviz 批量绘制 PNG，此入口兼容 hsexcel 数值分箱表。通用 Excel 创建和保存用 hscredit_export_workbook。"},
    "features": BIN_FEATURES,
    "theme_color": EXCEL_THEME,
    "plot": {"type": "string", "enum": list(PLOT_NAMES), "description": "仅 hsviz，默认 bin_plot。corr_plot 至少两个数值字段且不传标签，hist_plot 可不传标签，其余必须传 target"},
    "score_direction": {"type": "string", "enum": ["higher_risk", "higher_safe"], "description": "仅 ROC、KS、PR、提升和增益图。默认值越大风险越高，高分安全填 higher_safe"},
    **_LABEL,
    **_BINS,
}
EXPORT_SCHEMA = {
    "type": "object",
    "properties": EXPORT_PROPERTIES,
    "required": ["skill", "features"],
    "additionalProperties": False,
    "if": {"required": ["theme_color"]},
    "then": {"properties": {"skill": {"const": "hsexcel"}}},
    "dependentRequired": {"dpd": ["target"], "positive_label": ["target"]},
    "not": {"required": ["dpd", "positive_label"]},
    "oneOf": [
        {"properties": {"skill": {"const": "hsexcel"}, "plot": False, "score_direction": False}, "required": ["target"]},
        {"properties": {"skill": {"const": "hsviz"}, "plot": {"const": "bin_plot"}, "features": {"maxItems": 8}, "score_direction": False}, "required": ["target"]},
        {"properties": {"skill": {"const": "hsviz"}, "plot": {"const": "hist_plot"}, "method": False, "score_direction": False, "features": {"maxItems": 8}}, "required": ["plot"]},
        {"properties": {"skill": {"const": "hsviz"}, "plot": {"const": "corr_plot"}, "method": False, "bins": False, "target": False, "score_direction": False, "features": {"minItems": 2}}, "required": ["plot"]},
        {
            "properties": {"skill": {"const": "hsviz"}, "plot": {"enum": ["roc_plot", "ks_plot", "pr_plot", "lift_plot", "gain_plot", "calibration_plot"]}, "method": False, "features": {"maxItems": 8}},
            "required": ["plot", "target"],
            "if": {"properties": {"plot": {"const": "calibration_plot"}}},
            "then": {"properties": {"score_direction": False}},
        },
    ],
}
_VALIDATOR = Draft202012Validator(EXPORT_SCHEMA)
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


def render_workbook(directory, name, blocks, *, theme_color=None):
    """将服务端装配好的表块一次性交给 workbook，回执不含表格内容或临时路径。"""
    tables, layout = {}, []
    for sheet, title, frame, options in blocks:
        key = f"t{len(tables)}"
        tables[key] = frame
        layout.append({"input": key, "sheet_name": sheet, "title": title, "options": options})
    parameters = {"blocks": layout, "index": False, "decimal": None, "auto_width": True}
    if theme_color:
        parameters["theme_color"] = theme_color
    try:
        path, summary = _render(directory, name, "workbook", tables, parameters)
        receipt = {"技能": "hsexcel", "操作": "workbook", "工作表": summary["sheets"], "内容块数": len(layout)}
        if theme_color:
            receipt["主题色"] = summary["theme_color"]
        return path, receipt
    except Exception:
        raise ValueError("工作簿导出失败，请核对表格内容、格式及工作簿依赖") from None


def validate_bins(meta, args):
    """读取前验证特征、标签口径和整块投影规模。"""
    features = args["features"]
    validate_features(meta, features, args["target"])
    kinds = {"numeric"} if args.get("skill") == "hsexcel" else {"numeric", "category"}
    if not {col["name"] for col in meta["columns"] if col["kind"] in kinds}.issuperset(features):
        raise ValueError("请选择可分箱的字段，类别分箱表请用工作簿的 binning 块")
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
    data = read_skill_frame(workspace, meta, [*features, target], args, action="分箱导出")
    try:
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


def export_charts(workspace, meta, args, directory):
    """相关性图一次使用全部字段，其余逐字段绘制。所有图片完成后再交给工作区。"""
    if not _VALIDATOR.is_valid(args) or args["skill"] != "hsviz":
        raise ValueError("请核对绘图参数")
    features = args["features"]
    plot = args.get("plot", "bin_plot")
    validate_features(meta, features, args.get("target"))
    if meta["rows"] * (len(features) + (1 if "target" in args else 0)) > 5_000_000:
        raise ValueError("投影超过 500 万个单元格，请分批绘制")
    if plot == "corr_plot" or len(features) == 1:
        return [export_skill(workspace, meta, args, directory)]
    if len(features) > 8:
        raise ValueError("一次最多生成 8 张图片，请分批绘制")
    return [export_skill(workspace, meta, {**args, "features": [feature]}, directory / str(i)) for i, feature in enumerate(features)]


def _chart(workspace, meta, args, directory):
    """将指定版本的数值列送到受控绘图入口，不向助手返回原始行。"""
    import numpy as np

    plot, features, target = args["plot"], args["features"], args.get("target")
    if plot == "corr_plot":
        if len(features) < 2 or set(args) - {"skill", "features", "plot"}:
            raise ValueError("相关性热力图需要多个数值字段，不传标签或分箱参数")
    elif len(features) != 1:
        raise ValueError("每张图需要一个数值字段")
    if "method" in args or ("bins" in args and plot not in {"hist_plot", "gain_plot", "lift_plot", "calibration_plot"}):
        raise ValueError("该图不支持指定的分箱参数")
    if "score_direction" in args and plot in {"hist_plot", "calibration_plot"}:
        raise ValueError("直方图和校准图不接受评分方向")
    if not target and (plot not in {"corr_plot", "hist_plot"} or {"dpd", "positive_label"}.intersection(args)):
        raise ValueError("请指定目标字段 target")
    validate_features(meta, features, target)
    if not {c["name"] for c in meta["columns"] if c["kind"] == "numeric"}.issuperset(features):
        raise ValueError("该图需要数值字段")
    columns = features + ([target] if target else [])
    if meta["rows"] * len(columns) > 5_000_000:
        raise ValueError("投影超过 500 万个单元格，请分批绘制")
    labels = _label_config(args) if target else None
    data = read_skill_frame(workspace, meta, columns, args, action="绘图")
    try:
        data.attrs.clear()
        data = data.replace([np.inf, -np.inf], np.nan)
        name = PLOT_NAMES[plot]
        options = {"dpi": 150}
        summary = {"技能": "hsviz", "操作": "plot", "图表": name, "数据版本": meta.get("revision", 1)}
        if plot == "corr_plot":
            data.columns = [re.sub(r"[\x00-\x1f$]", " ", c) for c in features]
            inputs = {"data": data}
            options.update(annot=len(features) <= 12, figsize=(12, 10))
            summary.update(字段=features, 样本数=len(data))
        else:
            feature = features[0]
            score = data[feature]
            valid = score.notna()
            if target:
                label = next(iter(label_map(data, labels).values()))
                valid &= label.notna()
                label = label[valid].astype(int)
                if label.nunique() != 2:
                    raise ValueError
                summary.update(标签=target, 坏样本数=int(label.sum()))
            score = score[valid].astype(float)
            if score.empty:
                raise ValueError
            summary.update(字段=feature, 有效样本数=len(score))
            options["title"] = re.sub(r"[\x00-\x1f$]", " ", f"{name} · {feature}")
            if plot == "hist_plot":
                inputs = {"score": score}
                if target:
                    inputs["y_true"] = label
            else:
                if plot == "calibration_plot":
                    if not score.between(0, 1).all():
                        raise ValueError
                else:
                    direction = args.get("score_direction", "higher_risk")
                    summary["评分方向"] = "高分安全" if direction == "higher_safe" else "高分高风险"
                    if plot in {"ks_plot", "roc_plot"}:
                        options["score_direction"] = direction
                    elif direction == "higher_safe":
                        score = -score
                inputs = {"score": score, "target": label} if plot == "ks_plot" else {"y_true": label, "y_score": score}
            if "bins" in args:
                options["bins" if plot == "hist_plot" else "n_bins"] = int(args["bins"])
        path, _ = _render(directory, name, "plot", inputs, {"plot": plot, "kwargs": options})
        return path, summary
    except Exception:
        raise ValueError("绘图失败，请检查有效数值、正类及标签分布。校准图需要 0 至 1 的坏样本概率") from None


def export_skill(workspace, meta, args, output_dir):
    """兼容原单字段图表和回执，多字段分箱自动写入同一个工作簿。"""
    if not _VALIDATOR.is_valid(args):
        raise ValueError("请核对导出技能、字段、标签及分箱参数")
    theme = normalize_theme_color(args["theme_color"]) if "theme_color" in args else None
    if args["skill"] == "hsexcel" and {"plot", "score_direction"}.intersection(args):
        raise ValueError("绘图参数仅供 hsviz 使用")
    if args.get("plot", "bin_plot") != "bin_plot":
        return _chart(workspace, meta, args, output_dir)
    if "target" not in args or "score_direction" in args:
        raise ValueError("分箱需指定 target，不接受评分方向")
    if args["skill"] == "hsviz" and len(args["features"]) != 1:
        raise ValueError("单张分箱图请选择一个数值字段或类别字段")
    if validate_bins(meta, args) > 5_000_000:
        raise ValueError("投影超过 500 万个单元格，请使用平台后台任务")
    if len(args["features"]) > 1:
        path, result = render_workbook(output_dir, "分箱统计", bin_blocks(workspace, meta, args), theme_color=theme)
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
            if theme:
                parameters["theme_color"] = theme
            path, _ = _render(output_dir, "分箱统计", operation, {"data": table.set_index("分箱")}, parameters)
    except Exception:
        raise ValueError("导出失败，请检查有效标签、特征分布及绘图和工作簿依赖") from None
    total, bad = int(table["样本总数"].sum()), int(table["坏样本数"].sum())
    return path, {
        "技能": args["skill"],
        **({"主题色": "#" + theme} if theme else {}),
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
