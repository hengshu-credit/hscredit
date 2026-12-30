"""hscredit 其余 Skills 的统一、白名单化操作适配器。"""

from __future__ import annotations

import inspect
import re
from typing import Mapping

import matplotlib.pyplot as plt
import pandas as pd

from ...excel import ExcelWriter, dataframe2excel
from ..artifacts import summarize_dataframe
from ..errors import SkillExecutionError
from ..registry import OperationSpec
from .binning import _data, _overdue_summary, _parameters, _safe_sheet_name, _target_parameters, _vector, _write_workbook
from .common import input_value as _input
from .common import invalid, options, resolve, table, tables
from .components import SELECTORS, create_component, rule, rules
from .models import register_model_operations as register_model_operations


def _rule_objects(context, params, key="rules"):
    from ...core.rules import Rule

    items = rules(params.pop(key, None), context)
    if not items or not all(isinstance(item, Rule) for item in items):
        raise invalid(f"{key} 需要至少一条有效规则", f"parameters.{key}")
    return items


def _rule_report(context) -> dict:
    from ...utils.targets import bind_targets

    params = _target_parameters(context, context.request.parameters)
    items = _rule_objects(context, params)
    if params.get("prior_rules") is not None:
        params["prior_rules"] = rule(params["prior_rules"], context)
    label_summary = _overdue_summary(params)
    data, targets = bind_targets(
        _data(context),
        params.get("target"),
        params.pop("overdue", None),
        params.pop("dpds", None),
        params.get("del_grey", False),
        params.get("overdue_operator", ">"),
        default_target="target",
        handle_missing_target=params.get("handle_missing_target", "drop"),
    )
    params["target"] = targets
    # 列表保留同名规则及原顺序，工作表名称由统一写入器消歧。
    reports = [(item.name or f"规则{i + 1}", item.report(data, **params)) for i, item in enumerate(items)]
    if context.summary_only:
        return {"summary": {"reports": [summarize_dataframe(report) for _, report in reports], **label_summary}}
    _write_workbook(context, reports)
    return {"summary": {"rules": len(items), "rows": len(data), **label_summary}}


def _ruleset_analysis(context) -> dict:
    from ...report import ruleset_analysis

    params = _target_parameters(context, context.request.parameters)
    items = _rule_objects(context, params)
    result = table(context, ruleset_analysis(_data(context), items, **params), "规则集分析")
    result["summary"].update(_overdue_summary(params))
    return result


def _rule_swap_analysis(context) -> dict:
    from ...report import rule_swap_analysis

    params = _target_parameters(context, context.request.parameters)
    if "score" not in params:
        raise invalid("规则置换需要 score 评分字段", "parameters.score")
    for key in ("rules_in", "rules_out", "rules_base"):
        if params.get(key) is not None and params[key] != []:
            params[key] = _rule_objects(context, params, key)
    for key in ("reference_data", "bin_table", "original_pass"):
        if key in context.request.inputs:
            if key in params:
                raise invalid(f"inputs.{key} 与 parameters.{key} 不能重复指定")
            params[key] = _input(context, key)
        elif key in params:
            params[key] = resolve(context, params[key])
    result = rule_swap_analysis(_data(context), **params)
    tables(context, result)
    return {"summary": {"tables": list(result), **_overdue_summary(params)}}


def _rule_flow_report(context) -> dict:
    from ...core.rules import RuleFlow

    params = options(context, {"rules", "mode", "name", "n_jobs", "parallel_backend", "parallel_config", "date", "freq", "group", "dropna"})
    items = _rule_objects(context, params)
    grouping = {key: params.pop(key) for key in ("date", "freq", "group", "dropna") if key in params}
    flow = RuleFlow(items, **params)
    return table(context, flow.report(_data(context), **grouping), "规则流报告")


def register_rule_operations(registry) -> None:
    for name, handler in [
        ("rule_report", _rule_report),
        ("ruleset_analysis", _ruleset_analysis),
        ("rule_swap_analysis", _rule_swap_analysis),
        ("rule_flow_report", _rule_flow_report),
    ]:
        registry.register(OperationSpec("hsrule", name, handler))


_SELECTOR_OVERDUE = {"overdue", "dpds", "overdue_operator", "del_grey", "handle_missing_target"}


def _selector_overdue(frame, params):
    """筛选器每次接收一个标签，沿用报告的阈值、剔灰与缺失处理。"""
    from ...utils.targets import bind_targets

    labels = {key: params[key] for key in _SELECTOR_OVERDUE.intersection(params)}
    info = _overdue_summary(labels)
    if len(info.get("label_combinations", [])) != 1:
        raise invalid("每次筛选请指定一个 overdue 字段和一个 dpds 阈值", "parameters.overdue")
    bound, targets = bind_targets(frame, **labels)
    target = targets.names()[0]
    values = bound[targets.columns[0]]
    valid = values.notna()
    if not valid.any():
        raise invalid("剔除灰样本和缺失标签后没有可用样本", "parameters.overdue")
    # 排除源逾期列、已有标签和平台约定的贷后结果列，避免它们混入候选集。
    excluded = set(targets.source_columns) | {"target", target}
    excluded.update(col for col in frame if re.fullmatch(r"(?:CURRENT_)?DPD|(?:MOB|FPD)\d*", str(col), re.I))
    features = params.get("features")
    if features is not None and excluded.intersection([features] if isinstance(features, str) else features):
        raise invalid("请从候选特征中移除逾期来源及贷后标签字段", "parameters.features")
    result = frame.loc[valid, ~frame.columns.isin(excluded)].copy()
    result[target] = values.loc[valid].astype(int)
    info.update(rows=len(result), target_names=[target], handle_missing_target=targets.handle_missing_target)
    return result, target, info


def _selector_fit(context) -> dict:
    params = options(context, {"selector", "selector_params", "features", "target"} | _SELECTOR_OVERDUE)
    name = params.get("selector", "IVSelector")
    if name not in SELECTORS:
        raise invalid(f"不允许的筛选器名称“{name}”", "parameters.selector")
    ctor = dict(params.get("selector_params", {}))
    if "target" in params and "target" in ctor and params["target"] != ctor["target"]:
        raise invalid("target 与 selector_params.target 指定的目标不一致", "parameters.target")
    target = params.get("target", ctor.get("target", "target"))
    frame = _data(context)
    info = {}
    if _SELECTOR_OVERDUE.intersection(params):
        if "y" in context.request.inputs or params.get("target") is not None or ctor.get("target") is not None:
            raise invalid("逾期标签不能同时指定 target 或 inputs.y", "parameters.overdue")
        frame, target, info = _selector_overdue(frame, params)
    ctor["target"] = target
    # 保留技能原有的纯特征导出，显式 target_rm=false 时由筛选器保留原表目标列。
    ctor.setdefault("target_rm", True)
    selector = create_component(context, name, ctor)
    y = _vector(_input(context, "y", required=False), "inputs.y")
    if "target" in params and target is not None and target not in frame and y is None:
        raise SkillExecutionError(code="COLUMN_MISSING", message=f"数据缺少目标字段“{target}”", field="parameters.target")
    features = params.get("features")
    if features is not None:
        features = [features] if isinstance(features, str) else list(features)
        if not features or target in features or len(set(features)) != len(features):
            raise invalid("features 须为不含目标列的非空、不重复特征列表", "parameters.features")
        if any(col not in frame for col in features):
            raise SkillExecutionError(code="COLUMN_MISSING", message="筛选特征不在输入数据中", field="parameters.features")
        frame = frame.loc[:, features + ([target] if target in frame else [])]
    # 目标提取、外部 y 优先级和无监督筛选统一由筛选器处理。
    selector.fit(frame, y)
    summary, details = selector.report()
    selected = list(selector.selected_features_)
    if context.summary_only:
        decisions = details.loc[details["记录类型"] == "特征决策", ["特征", "指标名称", "指标值", "比较符", "有效阈值", "筛选结果"]]
        return {"summary": {"selected": selected, "decisions": decisions.to_dict("records"), **info}}
    tables(context, {"筛选结果": selector.transform(frame)})
    report = {"筛选汇总": summary.to_dict("records"), "筛选明细": details.to_dict("records")}
    report_path = context.artifacts.write_json(f"{context.request.output.name}-report.json", report)
    context.artifacts.publish(report_path, f"{context.request.output.name}-report.json", artifact_type="json")
    return {"summary": {"selector": name, "selected": selected, "report": report, **info}}


def register_selector_operations(registry) -> None:
    registry.register(OperationSpec("hsselect", "selector_fit", _selector_fit))


_VIZ_NAMES = {
    "bin_plot",
    "bin_2d_plot",
    "corr_plot",
    "ks_plot",
    "hist_plot",
    "psi_plot",
    "dataframe_plot",
    "distribution_plot",
    "bin_trend_plot",
    "batch_bin_trend_plot",
    "bin_overdues_plot",
    "plot_weights",
    "plot_model_feature_importance",
    "plot_model_sample_shap",
    "roc_plot",
    "pr_plot",
    "lift_plot",
    "gain_plot",
    "confusion_matrix_plot",
    "calibration_plot",
    "calibration_bias_plot",
    "plot_graph",
    "plot_embeddings",
    "score_dist_plot",
    "score_bin_plot",
    "threshold_analysis_plot",
    "strategy_compare_plot",
    "vintage_plot",
    "feature_importance_plot",
    "approval_rate_trend_plot",
    "bad_rate_trend_plot",
    "metric_comparison_plot",
    "variable_iv_plot",
    "variable_woe_trend_plot",
    "variable_psi_heatmap",
    "variable_importance_grouped_plot",
    "variable_missing_badrate_plot",
    "score_ks_plot",
    "score_distribution_comparison_plot",
    "score_badrate_bin_plot",
    "score_lift_plot",
    "score_approval_badrate_curve",
    "rule_swap_plot",
    "strategy_simulation_plot",
    "feature_trend_by_time",
    "feature_drift_comparison",
    "feature_effectiveness_by_segment",
    "feature_cross_heatmap",
    "population_drift_monitor",
    "segment_scorecard_comparison",
    "plot_tree",
    "plot_tree_matplotlib",
    "plot_tree_pyecharts",
    "plot_tree_graphviz",
    "tree_leaf_comparison_plot",
}


def _viz_arguments(context, params, signature):
    """支持按同名参数传表，也支持单独或嵌套的输入引用。"""
    raw = params.get("kwargs", {})
    if not isinstance(raw, Mapping):
        raise invalid("绘图 kwargs 必须为对象", "parameters.kwargs")

    def references(value):
        if isinstance(value, Mapping):
            if set(value) == {"input"}:
                yield value["input"]
            else:
                for item in value.values():
                    yield from references(item)
        elif isinstance(value, list):
            for item in value:
                yield from references(item)

    referenced = set(references(raw))
    kwargs = {key: resolve(context, value) for key, value in raw.items()}
    for key in context.request.inputs:
        if key in referenced:
            continue
        if key in kwargs:
            raise invalid(f"inputs.{key} 与 parameters.kwargs.{key} 不能重复指定")
        kwargs[key] = _input(context, key)
    if {"save", "save_dir"}.intersection(kwargs):
        raise invalid("绘图保存路径由 output 统一管理，请移除 save 和 save_dir")
    # 表格入口保留列名参数。向量入口既可分别传单列文件，也可从同一张表按列名取值。
    vectors = {"score", "y", "y_true", "y_pred", "y_prob", "y_score", "sample_weight", "target", "importance"}
    if "data" in kwargs and "data" not in signature.parameters:
        if "df" in signature.parameters and "df" not in kwargs:
            kwargs["df"] = kwargs.pop("data")
        elif vectors.intersection(signature.parameters):
            frame = kwargs.pop("data")
            if not isinstance(frame, pd.DataFrame):
                raise invalid("按列名绘图需要 DataFrame", "inputs.data")
            if params["plot"] == "hist_plot" and "score" not in kwargs:
                kwargs["score"] = _vector(frame, "inputs.data")
            for key in vectors.intersection(signature.parameters):
                if isinstance(kwargs.get(key), str):
                    field = kwargs[key]
                    if field not in frame:
                        raise invalid(f"输入表缺少绘图字段“{field}”", f"parameters.kwargs.{key}")
                    kwargs[key] = frame[field]
    for key in vectors.intersection(kwargs):
        kwargs[key] = _vector(kwargs[key], key)
    if params["plot"] == "bin_2d_plot" and "binner" in kwargs:
        kwargs.setdefault("data", kwargs["binner"])
    if "show" in signature.parameters:
        kwargs.setdefault("show", False)
    return kwargs


def _viz_plot(context) -> dict:
    params = options(context, {"plot", "kwargs"})
    plot_name = params.get("plot")
    if not isinstance(plot_name, str) or plot_name not in _VIZ_NAMES:
        raise invalid(f"不允许的可视化名称“{plot_name}”", "parameters.plot")
    import hscredit.core.viz as viz

    function = getattr(viz, plot_name)
    signature = inspect.signature(function)
    kwargs = _viz_arguments(context, params, signature)
    if plot_name in {"plot_graph", "plot_embeddings"}:
        kwargs.setdefault("backend", "matplotlib")
    configurable_backend = plot_name in {"plot_tree", "plot_graph", "plot_embeddings"}
    interactive = plot_name == "plot_tree_pyecharts" or (configurable_backend and kwargs.get("backend") == "pyecharts")
    fmt = (context.request.output.format or ("html" if interactive else "png")).lower()
    if fmt not in ({"html"} if interactive else {"png", "svg"}):
        raise invalid("Pyecharts 输出 HTML，静态图输出 PNG 或 SVG", "output.format")
    name = context.request.output.name
    staged = context.artifacts.stage_path(f"{name}.{fmt}")
    if "save" in signature.parameters:
        kwargs["save"] = str(staged)
    result = function(**kwargs)
    if isinstance(result, dict):
        figures = [(str(key), figure) for key, figure in result.items() if hasattr(figure, "savefig")]
    else:
        items = result if isinstance(result, tuple) else (result,)
        figures = [(name, item) for item in items if hasattr(item, "savefig")]
    try:
        if isinstance(result, dict) and figures:
            # 批量图按特征逐张发布，不额外复制首图；原始字段不能成为路径分隔符。
            used = set()
            for key, figure in figures:
                part = _safe_sheet_name(re.sub(r'[<>"|\x00-\x1f]', "-", key), used)
                child = context.artifacts.stage_path(f"{name}-{part}.{fmt}")
                figure.savefig(child, format=fmt, dpi=kwargs.get("dpi", 150), bbox_inches="tight")
                context.artifacts.publish(child, child.name, artifact_type="image")
        else:
            if not staged.is_file() and figures:
                figures[0][1].savefig(staged, format=fmt, bbox_inches="tight")
            if not staged.is_file() or not staged.stat().st_size:
                raise SkillExecutionError(code="ARTIFACT_WRITE_FAILED", message=f"绘图操作“{plot_name}”没有生成文件")
            context.artifacts.publish(staged, staged.name, artifact_type="html" if interactive else "image")
    finally:
        for _, figure in figures:
            plt.close(figure)
    operator_parameter = signature.parameters.get("overdue_operator")
    label_summary = (
        {}
        if kwargs.get("bin_table") is not None
        else _overdue_summary(
            kwargs,
            default_operator=operator_parameter.default if operator_parameter else ">",
            paired=plot_name in {"bin_overdues_plot", "distribution_plot"},
        )
    )
    return {"summary": {"plot": plot_name, "format": fmt, "figures": len(figures) or 1, **label_summary}}


def register_viz_operations(registry) -> None:
    registry.register(OperationSpec("hsviz", "plot", _viz_plot))


def _freeze_panes(options):
    """使用 Excel 坐标指定首个可滚动单元格。"""
    from openpyxl.utils.cell import coordinate_to_tuple

    cell = options.pop("freeze_panes", None)
    if cell is None:
        return None
    if isinstance(cell, str) and re.fullmatch(r"[a-zA-Z]{1,3}[1-9][0-9]{0,6}", cell):
        row, column = coordinate_to_tuple(cell.upper())
        if row <= 1048576 and column <= 16384:
            return cell.upper()
    raise invalid("freeze_panes 须为有效的 Excel 单元格坐标，例如 B5", "parameters.freeze_panes")


def _excel_export(context) -> dict:
    table = _data(context)
    params = dict(context.request.parameters)
    sheet_name = params.pop("sheet_name", "数据")
    if {"save", "excel_writer", "blocks"} & params.keys():
        raise invalid("单表导出只从 output 获取路径，多块内容请使用 workbook", "parameters")
    freeze = _freeze_panes(params)
    staged = context.artifacts.stage_path(f"{context.request.output.name}.xlsx")
    params.setdefault("index", True)
    with ExcelWriter(**resolve(context, params.pop("writer_params", {}))).set_filename(str(staged)) as writer:
        used = {writer.style_sheet.title.casefold()} if writer.style_sheet is not None else set()
        sheet_name = _safe_sheet_name(sheet_name, used)
        dataframe2excel(table, writer, sheet_name=sheet_name, **resolve(context, params))
        if freeze:
            writer.set_freeze_panes(sheet_name, freeze)
    context.artifacts.publish(staged, f"{context.request.output.name}.xlsx", artifact_type="excel")
    return {"summary": {**summarize_dataframe(table), "sheets": writer.workbook.sheetnames}}


def _excel_blocks(context, blocks, defaults):
    """按声明顺序装配表块。先解析布局，再解析样式中的引用，避免把仅含 input 的块替换成表。"""
    if not isinstance(blocks, list) or not blocks:
        raise invalid("请提供至少一个输入表或指定非空的 blocks 列表", "parameters.blocks")
    tables = {}
    for i, block in enumerate(blocks):
        field = f"parameters.blocks[{i}]"
        if not isinstance(block, Mapping) or set(block) - {"input", "sheet_name", "title", "options"}:
            raise invalid("表块只接受 input、sheet_name、title 和 options", field)
        name = block.get("input")
        if not isinstance(name, str) or not name.strip() or name not in context.request.inputs:
            raise invalid("表块的 input 必须引用已声明的输入表", f"{field}.input")
        sheet = block.get("sheet_name", name)
        if not isinstance(sheet, str) or not sheet.strip():
            raise invalid("工作表名称必须为非空字符串", f"{field}.sheet_name")
        options = block.get("options", {})
        if not isinstance(options, Mapping) or {"writer_params", "title", "start_row"}.intersection(options):
            raise invalid("options 必须为对象，不能包含 writer_params、title 或 start_row", f"{field}.options")
        params = {**defaults, **options}
        if "title" in block:
            params["title"] = block["title"]
        if params.get("title") is not None and not isinstance(params["title"], str):
            raise invalid("表块标题必须是字符串或空值", f"{field}.title")
        if not isinstance(params["index"], bool):
            raise invalid("index 必须为布尔值", f"{field}.options.index")
        # 其余字段由 dataframe2excel 显式声明，以下选项通过 **kwargs 交给 insert_df2sheet。
        forwarded = {"merge_column", "index", "merge", "merge_index", "merge_header", "freeze_panes"}
        _parameters(
            dataframe2excel,
            {key: value for key, value in params.items() if key not in forwarded},
            reserved=("data", "excel_writer", "sheet_name", "writer_params"),
        )
        if name not in tables:
            table = _input(context, name)
            if not isinstance(table, pd.DataFrame) or not len(table.columns):
                raise invalid(f"inputs.{name} 必须是至少包含一列的 DataFrame", f"inputs.{name}")
            tables[name] = table
        yield sheet, tables[name], resolve(context, params)


def _excel_workbook(context) -> dict:
    defaults = {"index": True, **context.request.parameters}
    blocks = defaults.pop("blocks", [{"input": name} for name in context.request.inputs])
    writer_params = defaults.pop("writer_params", {})
    if not isinstance(writer_params, Mapping):
        raise invalid("writer_params 必须为对象", "parameters.writer_params")
    layout = list(_excel_blocks(context, blocks, defaults))
    staged = context.artifacts.stage_path(f"{context.request.output.name}.xlsx")
    with ExcelWriter(**resolve(context, writer_params)).set_filename(str(staged)) as writer:
        # 已有业务表允许按原名写入。模板页将在保存时移除，必须避开它和已有表的大小写冲突。
        existing = {ws.title for ws in writer.workbook if ws is not writer.style_sheet}
        used = {title.casefold() for title in writer.workbook.sheetnames}
        names, next_rows, frozen = {}, {}, {}
        for sheet, table, options in layout:
            if sheet not in names:
                names[sheet] = sheet if sheet in existing else _safe_sheet_name(sheet, used)
            if sheet in next_rows:
                options["start_row"] = next_rows[sheet]
            freeze = _freeze_panes(options)
            if freeze and frozen.setdefault(sheet, freeze) != freeze:
                raise invalid("同一工作表只能设置一个冻结位置", "parameters.blocks")
            # 写入器的返回坐标已计入标题、图片和多级表头，再留一行间隔。
            end_row, _ = dataframe2excel(table, writer, sheet_name=names[sheet], **options)
            next_rows[sheet] = end_row + 1
        for sheet, cell in frozen.items():
            writer.set_freeze_panes(names[sheet], cell)
    context.artifacts.publish(staged, f"{context.request.output.name}.xlsx", artifact_type="excel")
    return {"summary": {"sheets": writer.workbook.sheetnames}}


def register_excel_operations(registry) -> None:
    registry.register(OperationSpec("hsexcel", "dataframe_to_excel", _excel_export))
    registry.register(OperationSpec("hsexcel", "workbook", _excel_workbook))


def _capabilities(context) -> dict:
    from .components import MODELS
    from ..registry import ensure_default_operations

    registry = ensure_default_operations()
    params = options(context, {"skill"})
    requested = params.get("skill")
    skills = registry.list_skills()
    if "skill" in params:
        if requested not in skills:
            raise invalid("未知技能，请省略 skill 获取可用目录", "parameters.skill")
        skills = (requested,)
    summary = {"skills": {skill: list(registry.list_operations(skill)) for skill in skills}}
    if requested == "hsviz":
        summary["plot"] = sorted(_VIZ_NAMES)
    elif requested == "hsmodel":
        summary["model"] = list(MODELS)
    elif requested == "hsselect":
        summary["selector"] = list(SELECTORS)
    return {"summary": summary}


def register_hscredit_operations(registry) -> None:
    registry.register(OperationSpec("hscredit", "capabilities", _capabilities))
