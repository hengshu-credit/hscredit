"""hsbin 分箱统计与分箱器操作适配器。"""

import inspect
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Tuple

import numpy as np
import pandas as pd

from ...core.binning import OptimalBinning, OptimalBinning2D
from ...excel import ExcelWriter, dataframe2excel
from ...utils.input_utils import normalize_dpd_values
from ...report.feature_analyzer import (
    benchmark_binning_methods,
    feature_efficiency_analysis,
    feature_bin_stats,
    feature_bin_stats_2d,
    feature_binning_summary,
    feature_group_binning_summary,
)
from ..artifacts import summarize_dataframe
from ..errors import SkillExecutionError
from ..registry import OperationSpec


def _parameters(
    function,
    parameters: Mapping[str, Any],
    *,
    reserved: Iterable[str] = ("data",),
    allow_var_keyword: bool = False,
    extra: Iterable[str] = (),
) -> Dict[str, Any]:
    """校验目标函数参数，并可按需放行 ``**kwargs`` 。"""
    signature = inspect.signature(function)
    has_var_keyword = any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in signature.parameters.values())
    allowed = {name for name, parameter in signature.parameters.items() if parameter.kind not in {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}}
    allowed.update(extra)
    reserved = set(reserved) | {"save", "output_dir", "excel_path", "excel_writer"}
    allowed.difference_update(reserved)
    unknown = sorted(set(parameters) - allowed)
    if allow_var_keyword and has_var_keyword:
        unknown = [name for name in unknown if name in reserved]
    if unknown:
        raise SkillExecutionError(
            code="SCHEMA_INVALID",
            message=f"操作“{function.__name__}”不支持参数：{'、'.join(unknown)}",
            field=f"parameters.{unknown[0]}",
        )
    return dict(parameters)


def _data(context) -> pd.DataFrame:
    spec = context.request.inputs.get("data")
    if spec is None:
        raise SkillExecutionError(code="SCHEMA_INVALID", message="缺少 inputs.data", field="inputs.data")
    value = context.resolver.resolve(spec)
    if not isinstance(value, pd.DataFrame):
        raise SkillExecutionError(code="SCHEMA_INVALID", message="inputs.data 必须解析为 DataFrame", field="inputs.data")
    if value.empty:
        raise SkillExecutionError(code="SCHEMA_INVALID", message="inputs.data 不能为空", field="inputs.data")
    return value


def _vector(value, name):
    """CSV、Excel、Parquet 的单列投影保持索引，供一维标签及业务字段使用。"""
    if isinstance(value, pd.DataFrame):
        if value.shape[1] != 1:
            raise SkillExecutionError(code="SCHEMA_INVALID", message=f"{name} 需要一列数据，请通过 columns 指定单列", field=name)
        return value.iloc[:, 0]
    return value


def _target_parameters(context, parameters):
    """统一装配标签和 date/group/amount 的数据对象引用。"""
    from .common import resolve

    params = dict(parameters)
    for name in ("target", "date", "group", "amount"):
        if name in context.request.inputs:
            if params.get(name) is not None:
                raise SkillExecutionError(code="SCHEMA_INVALID", message=f"inputs.{name} 与 parameters.{name} 不能重复指定")
            params[name] = context.resolver.resolve(context.request.inputs[name])
        elif name in params:
            params[name] = resolve(context, params[name])
        if name in params:
            if name == "target" and isinstance(params[name], Mapping):
                params[name] = {key: _vector(value, f"target.{key}") for key, value in params[name].items()}
            else:
                params[name] = _vector(params[name], name)
    return params


def _as_parameter_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, (list, tuple, np.ndarray, pd.Index, pd.Series)):
        return list(value)
    return [value]


def _label_combinations(parameters: Mapping[str, Any], *, paired: bool = False) -> list:
    overdue = parameters.get("overdue")
    overdue_fields = _as_parameter_list(overdue)
    if not overdue_fields or parameters.get("dpds") is None:
        return []
    dpds = normalize_dpd_values(parameters["dpds"], deduplicate=not paired)
    pairs = zip(overdue_fields, dpds) if paired else ((column, dpd) for column in overdue_fields for dpd in dpds)
    return [{"overdue": column, "dpd": dpd} for column, dpd in dict.fromkeys(pairs)]


def _overdue_summary(parameters: Mapping[str, Any], *, default_operator: str = ">", paired: bool = False) -> dict:
    """记录实际生成的逾期标签组合；配对图形保留一一对应的阈值。"""
    summary = {}
    configured = parameters.get("bin_params") or {}
    grey = parameters.get("del_grey")
    grey = configured.get("del_grey", False) if grey is None else grey
    target = parameters.get("target")
    if target is not None:
        names = list(target) if isinstance(target, Mapping) else [target if isinstance(target, str) else getattr(target, "name", None) or "target"]
        summary.update(target_mode="target", target_names=names, del_grey=bool(grey))
    combinations = _label_combinations(parameters, paired=paired)
    if combinations:
        summary["label_combinations"] = combinations
        operator = parameters.get("overdue_operator")
        summary["overdue_operator"] = configured.get("overdue_operator", default_operator) if operator is None else operator
        summary["del_grey"] = bool(grey)
    return summary


def _summarize_binning_table(table: pd.DataFrame, parameters: Mapping[str, Any]) -> dict:
    return {**summarize_dataframe(table), **_overdue_summary(parameters)}


def _safe_sheet_name(name: str, used: set) -> str:
    """清洗工作表名称，按 Excel 不区分大小写的规则在 used 中登记唯一键。"""
    cleaned = re.sub(r"[\x00-\x1f\\/*?:\[\]]", "-", str(name)).strip(" '") or "数据"
    base = cleaned[:31].rstrip(" '")
    candidate = base
    counter = 2
    while candidate.casefold() in used:
        suffix = f"-{counter}"
        candidate = f"{base[:31 - len(suffix)]}{suffix}"
        counter += 1
    used.add(candidate.casefold())
    return candidate


def _write_workbook(context, tables: Iterable[Tuple[str, pd.DataFrame]]) -> None:
    staged = context.artifacts.stage_path(f"{context.request.output.name}.xlsx")
    with ExcelWriter().set_filename(str(staged)) as writer:
        used = {title.casefold() for title in writer.workbook.sheetnames}
        for raw_name, table in tables:
            if not isinstance(table, pd.DataFrame):
                continue
            sheet_name = _safe_sheet_name(raw_name, used)
            dataframe2excel(table, writer, sheet_name=sheet_name, index=True, auto_width=True)
    context.artifacts.publish(
        staged,
        f"{context.request.output.name}.xlsx",
        artifact_type="excel",
    )


def _bin_stats(context, function, sheet):
    """完整保留统计表、显式请求的分箱规则和可复用分箱器。"""
    from .common import artifact, input_value, invalid, json_artifact, resolve

    params = _target_parameters(context, _parameters(function, context.request.parameters, allow_var_keyword=True))
    if "binner" in context.request.inputs:
        if params.get("binner") is not None:
            raise invalid("inputs.binner 与 parameters.binner 不能重复指定", "parameters.binner")
        params["binner"] = input_value(context, "binner")
    elif "binner" in params:
        params["binner"] = resolve(context, params["binner"])
    if function is feature_bin_stats_2d and "return_rules" in params:
        raise invalid("二维分箱请使用 return_binner 保存分箱器", "parameters.return_rules")
    result = function(_data(context), **params)
    table = result[0] if isinstance(result, tuple) else result
    if context.summary_only:
        # 工作台对输入字段和箱数另有限制，须完整返回所有箱，含单列的缺失箱。
        return {"summary": {**summarize_dataframe(table, preview_rows=len(table)), **_overdue_summary(params)}}
    _write_workbook(context, [(sheet, table)])
    summary = _summarize_binning_table(table, params)
    if params.get("return_rules"):
        json_artifact(context, result[1], "-rules")
    if params.get("return_binner"):
        fitted = result[-1]
        if isinstance(fitted, Mapping):
            summary["binners"] = {}
            for index, (feature, binner) in enumerate(fitted.items(), start=1):
                suffix = f"-binner-{index}"
                artifact(context, binner, suffix)
                summary["binners"][feature] = f"{context.request.output.name}{suffix}.joblib"
        else:
            artifact(context, fitted)
    return {"summary": summary}


def _feature_bin_stats(context) -> dict:
    return _bin_stats(context, feature_bin_stats, "分箱统计")


def _feature_bin_stats_2d(context) -> dict:
    return _bin_stats(context, feature_bin_stats_2d, "二维分箱统计")


def _benchmark_binning_methods(context) -> dict:
    params = _parameters(
        benchmark_binning_methods,
        context.request.parameters,
        allow_var_keyword=True,
    )
    params = _target_parameters(context, params)
    table = benchmark_binning_methods(_data(context), **params)
    _write_workbook(context, [("方法对比", table)])
    summary_params = dict(params)
    if all(summary_params.get(key) is None for key in ("target", "overdue", "dpds")):
        summary_params.update(overdue="MOB1", dpds=[3, 0])
    return {"summary": _summarize_binning_table(table, summary_params)}


def _flatten_tables(tables: Mapping[str, Any]) -> Iterable[Tuple[str, pd.DataFrame]]:
    for feature, methods in tables.items():
        if isinstance(methods, pd.DataFrame):
            yield str(feature), methods
            continue
        for method, value in methods.items():
            if isinstance(value, pd.DataFrame):
                yield f"{feature}-{method}", value
                continue
            for group, table in value.items():
                if isinstance(table, pd.DataFrame):
                    yield f"{feature}-{method}-{group}", table


def _feature_binning_summary(context) -> dict:
    params = _parameters(feature_binning_summary, context.request.parameters, reserved=("data", "return_rules", "return_binner"), allow_var_keyword=True)
    params = _target_parameters(context, params)
    tables, summary = feature_binning_summary(_data(context), **params)
    workbook_tables = [("分箱摘要", summary), *_flatten_tables(tables)]
    _write_workbook(context, workbook_tables)
    return {"summary": _summarize_binning_table(summary, params)}


def _feature_group_binning_summary(context) -> dict:
    params = _parameters(feature_group_binning_summary, context.request.parameters, reserved=("data", "return_rules", "return_binner"), allow_var_keyword=True)
    params = _target_parameters(context, params)
    tables, summary = feature_group_binning_summary(_data(context), **params)
    workbook_tables = [("分组摘要", summary), *_flatten_tables(tables)]
    _write_workbook(context, workbook_tables)
    return {"summary": _summarize_binning_table(summary, params)}


def _feature_efficiency_analysis(context) -> dict:
    params = _parameters(
        feature_efficiency_analysis,
        context.request.parameters,
        reserved=("data", "save", "output_dir"),
    )
    params = _target_parameters(context, params)
    comparison = context.artifacts.stage_path(f"{context.request.output.name}-comparison.png")
    trend_dir = context.artifacts.stage_path("efficiency-trends/.anchor").parent
    result = feature_efficiency_analysis(
        _data(context),
        save=str(comparison),
        output_dir=str(trend_dir),
        **params,
    )
    manual_table = result["manual_table"]
    auto_table = result["auto_table"]
    _write_workbook(context, [("手工分箱", manual_table), ("自动分箱", auto_table)])

    rules_path = context.artifacts.write_json(
        f"{context.request.output.name}-rules.json",
        {"manual_rules": result["manual_rules"], "auto_rules": result["auto_rules"]},
    )
    context.artifacts.publish(
        rules_path,
        f"{context.request.output.name}-rules.json",
        artifact_type="json",
    )

    published = set()
    image_paths = [comparison]
    image_paths.extend(result.get("saved_paths", {}).values())
    for path in image_paths:
        source_path = Path(path).resolve()
        if context.artifacts.staging_dir not in source_path.parents:
            raise SkillExecutionError(
                code="ARTIFACT_WRITE_FAILED",
                message=f"效率分析图片越过临时目录：{source_path}",
            )
        if source_path.is_file() and source_path not in published:
            published.add(source_path)
            context.artifacts.publish(source_path, source_path.name, artifact_type="image")

    import matplotlib.pyplot as plt

    figures = [
        result.get("comparison_figure"),
        *result.get("trend_figures", {}).values(),
        *result.get("comparison_figures", {}).values(),
    ]
    for figure in figures:
        if figure is not None:
            plt.close(figure)
    return {
        "summary": {
            "feature": result["feature"],
            "target": result["target"],
            "manual_rows": int(len(manual_table)),
            "auto_rows": int(len(auto_table)),
            **_overdue_summary({**params, "dpds": params.get("dpds")}),
        }
    }


def _fit_inputs(context, parameters: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.Series, list, str]:
    from ...utils.arguments import normalize_features

    data = _data(context)
    try:
        features = normalize_features(parameters.pop("features", None), required=True)
    except (TypeError, ValueError) as exc:
        raise SkillExecutionError(
            code="SCHEMA_INVALID",
            message=str(exc),
            field="parameters.features",
        ) from exc
    missing = [column for column in features if column not in data.columns]
    if missing:
        raise SkillExecutionError(
            code="COLUMN_MISSING",
            message=f"数据缺少分箱字段：{'、'.join(missing)}",
            field="parameters.features",
        )
    target = parameters.pop("target", "target")
    if "y" in context.request.inputs:
        y = _vector(context.resolver.resolve(context.request.inputs["y"]), "inputs.y")
        y = y if isinstance(y, pd.Series) else pd.Series(y, index=data.index, name=str(target))
    else:
        if target not in data.columns:
            raise SkillExecutionError(
                code="COLUMN_MISSING",
                message=f"数据缺少目标字段“{target}”",
                field="parameters.target",
            )
        y = data[target]
    return data[features].copy(), y, features, str(target)


def _save_binner(context, binner: Any) -> None:
    staged = context.artifacts.stage_path(f"{context.request.output.name}.joblib")
    binner.save_artifact(staged)
    context.artifacts.publish(
        staged,
        f"{context.request.output.name}.joblib",
        artifact_type="hscredit-artifact",
    )


def _binner_tables(binner: Any, transformed: pd.DataFrame) -> list:
    tables = [("转换结果", transformed)]
    if isinstance(binner, OptimalBinning2D):
        tables.append(("二维分箱表", binner.get_bin_table()))
        return tables
    for feature in binner.feature_names_in_:
        tables.append((f"{feature}-分箱表", binner.get_bin_table(feature)))
    return tables


def _optimal_binning_fit(context) -> dict:
    params = dict(context.request.parameters)
    metric = params.pop("metric", "indices")
    X, y, features, target = _fit_inputs(context, params)
    # 方法专属参数统一交给 OptimalBinning 的参数白名单校验。
    ctor = _parameters(OptimalBinning, params, allow_var_keyword=True)
    binner = OptimalBinning(target=target, **ctor)
    binner.fit(X, y)
    transformed = binner.transform(X, metric=metric)
    transformed = transformed if isinstance(transformed, pd.DataFrame) else pd.DataFrame(transformed, columns=features)
    _save_binner(context, binner)
    _write_workbook(context, _binner_tables(binner, transformed))
    return {"summary": summarize_dataframe(transformed)}


def _optimal_binning_fit_transform(context) -> dict:
    return _optimal_binning_fit(context)


def _resolve_binner(context, expected_type):
    spec = context.request.inputs.get("binner")
    if spec is None:
        raise SkillExecutionError(code="SCHEMA_INVALID", message="缺少 inputs.binner", field="inputs.binner")
    binner = context.resolver.resolve(spec)
    if not isinstance(binner, expected_type):
        raise SkillExecutionError(
            code="SCHEMA_INVALID",
            message=f"inputs.binner 必须解析为 {expected_type.__name__}",
            field="inputs.binner",
        )
    return binner


def _optimal_binning_transform(context) -> dict:
    from ...utils.arguments import normalize_features

    binner = _resolve_binner(context, OptimalBinning)
    data = _data(context)
    params = dict(context.request.parameters)
    features = normalize_features(params.pop("features", list(binner.feature_names_in_)), required=True)
    metric = params.pop("metric", "indices")
    if params:
        unknown = sorted(params)
        raise SkillExecutionError(
            code="SCHEMA_INVALID",
            message=f"optimal_binning_transform 不支持参数：{'、'.join(unknown)}",
            field=f"parameters.{unknown[0]}",
        )
    transformed = binner.transform(data[features], metric=metric)
    transformed = transformed if isinstance(transformed, pd.DataFrame) else pd.DataFrame(transformed, columns=features)
    _write_workbook(context, _binner_tables(binner, transformed))
    return {"summary": summarize_dataframe(transformed)}


def _optimal_binning_2d_fit(context) -> dict:
    from ...utils.arguments import normalize_features

    params = dict(context.request.parameters)
    metric = params.pop("metric", "indices")
    params["features"] = normalize_features(params.get("features"), x1=params.pop("x1", None), x2=params.pop("x2", None), size=2, required=True)
    X, y, features, target = _fit_inputs(context, params)
    if len(features) != 2:
        raise SkillExecutionError(
            code="SCHEMA_INVALID",
            message="OptimalBinning2D 必须且只能接收两个特征",
            field="parameters.features",
        )
    ctor = _parameters(OptimalBinning2D, params)
    binner = OptimalBinning2D(target=target, **ctor)
    binner.fit(X, y, features=features)
    transformed = binner.transform(X, metric=metric)
    _save_binner(context, binner)
    _write_workbook(context, _binner_tables(binner, transformed))
    return {"summary": summarize_dataframe(transformed)}


def _optimal_binning_2d_transform(context) -> dict:
    from ...utils.arguments import normalize_features

    binner = _resolve_binner(context, OptimalBinning2D)
    data = _data(context)
    params = dict(context.request.parameters)
    selected = params.pop("features", None)
    x1, x2 = params.pop("x1", None), params.pop("x2", None)
    if selected is None and x1 is None and x2 is None:
        selected = [binner.feature_x_, binner.feature_y_]
    features = normalize_features(selected, x1=x1, x2=x2, size=2, required=True)
    metric = params.pop("metric", "indices")
    if params:
        unknown = sorted(params)
        raise SkillExecutionError(
            code="SCHEMA_INVALID",
            message=f"optimal_binning_2d_transform 不支持参数：{'、'.join(unknown)}",
            field=f"parameters.{unknown[0]}",
        )
    transformed = binner.transform(data[features], metric=metric)
    _write_workbook(context, _binner_tables(binner, transformed))
    return {"summary": summarize_dataframe(transformed)}


def register_binning_operations(registry) -> None:
    """登记 hsbin 首批表格操作。"""
    handlers = OrderedDict(
        [
            ("feature_bin_stats", _feature_bin_stats),
            ("feature_bin_stats_2d", _feature_bin_stats_2d),
            ("benchmark_binning_methods", _benchmark_binning_methods),
            ("feature_binning_summary", _feature_binning_summary),
            ("feature_group_binning_summary", _feature_group_binning_summary),
            ("feature_efficiency_analysis", _feature_efficiency_analysis),
            ("optimal_binning_fit", _optimal_binning_fit),
            ("optimal_binning_fit_transform", _optimal_binning_fit_transform),
            ("optimal_binning_transform", _optimal_binning_transform),
            ("optimal_binning_2d_fit", _optimal_binning_2d_fit),
            ("optimal_binning_2d_transform", _optimal_binning_2d_transform),
        ]
    )
    for name, handler in handlers.items():
        registry.register(OperationSpec("hsbin", name, handler))
