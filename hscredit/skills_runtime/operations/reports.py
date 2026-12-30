"""hsreport 完整 Excel 报告操作适配器。"""

from collections import OrderedDict
from contextlib import closing
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
from openpyxl import load_workbook

from ...report import auto_feature_analysis, auto_model_report, swap_out_report
from ...report.result import ReportResult
from ..artifacts import summarize_dataframe
from ..errors import SkillExecutionError
from ..registry import OperationSpec
from .binning import _data, _parameters, _label_combinations, _overdue_summary, _target_parameters
from .common import resolve
from .components import rule

_FEATURE_SUMMARY_COLUMNS = (
    "特征名",
    "字段类型",
    "样本数",
    "缺失率",
    "唯一值数",
    "IV",
    "KS",
    "趋势",
    "PSI",
)


def _stage_workbook(context) -> Path:
    return context.artifacts.stage_path(f"{context.request.output.name}.xlsx")


def _validate_and_publish_workbook(context, staged: Path) -> list:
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
    context.artifacts.publish(
        staged,
        f"{context.request.output.name}.xlsx",
        artifact_type="excel",
    )
    return sheets


def _report_payload(summary, result):
    """兼容结构化报告，保留执行诊断，不把暂存目录写入交付回执。"""
    warnings = []
    if isinstance(result, ReportResult):
        summary.update(mode=result.mode, complete=result.complete, sections=summarize_dataframe(result.status_table()))
        for name, section in result.sections.items():
            if section.status in {"失败", "未执行"}:
                warnings.append(f"{name}：{section.status}，{section.reason}")
    return {"summary": summary, "warnings": warnings}


def _publish_report_images(context, image_dir: Path) -> None:
    if not image_dir.is_dir():
        return
    for path in sorted(image_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".png", ".svg"}:
            continue
        relative = path.relative_to(image_dir)
        context.artifacts.publish(
            path,
            str(Path(f"{context.request.output.name}-assets") / relative),
            artifact_type="image",
        )


def _extract_feature_summary(staged: Path) -> pd.DataFrame:
    """从报告工作簿提取“变量综合统计”的关键列。"""
    workbook = None
    try:
        workbook = load_workbook(staged, read_only=True, data_only=True)
        for worksheet in workbook.worksheets:
            title_row = next(
                (row_number for row_number, values in enumerate(worksheet.iter_rows(values_only=True), start=1) if any(isinstance(value, str) and value.endswith("变量综合统计") for value in values)),
                None,
            )
            if title_row is None:
                continue

            header_row = None
            header_positions = {}
            for row_number, values in enumerate(
                worksheet.iter_rows(
                    min_row=title_row + 1,
                    max_row=min(title_row + 5, worksheet.max_row),
                    values_only=True,
                ),
                start=title_row + 1,
            ):
                if "特征名" not in values:
                    continue
                header_row = row_number
                header_positions = {value: index for index, value in enumerate(values) if isinstance(value, str)}
                break
            if header_row is None:
                continue

            selected_columns = [column for column in _FEATURE_SUMMARY_COLUMNS if column in header_positions]
            records = []
            feature_position = header_positions["特征名"]
            for values in worksheet.iter_rows(min_row=header_row + 1, values_only=True):
                if not any(value is not None for value in values):
                    if records:
                        break
                    continue
                feature_name = values[feature_position] if feature_position < len(values) else None
                if feature_name is None:
                    break
                records.append({column: values[header_positions[column]] if header_positions[column] < len(values) else None for column in selected_columns})
            return pd.DataFrame(records, columns=selected_columns)
    except Exception as exc:
        raise SkillExecutionError(
            code="ARTIFACT_WRITE_FAILED",
            message=f"无法读取报告中的变量综合统计：{exc}",
            cause=exc,
        ) from exc
    finally:
        if workbook is not None:
            workbook.close()

    raise SkillExecutionError(
        code="ARTIFACT_WRITE_FAILED",
        message="报告中缺少变量综合统计",
    )


def _auto_feature_analysis(context) -> dict:
    params = _parameters(
        auto_feature_analysis,
        context.request.parameters,
        reserved=("data", "save", "output_dir"),
    )
    params = _target_parameters(context, params)
    staged = _stage_workbook(context)
    image_dir = context.artifacts.stage_path("report-images/.anchor").parent
    report = auto_feature_analysis(
        _data(context),
        save=str(staged),
        output_dir=str(image_dir),
        **params,
    )
    if isinstance(report, ReportResult):
        if "结束位置" not in report.metadata:
            errors = [section.reason for section in report.sections.values() if section.status == "失败"]
            raise SkillExecutionError(code="HSCREDIT_EXECUTION_FAILED", message="特征报告未完成：" + "、".join(errors))
        end_row, end_col = report.metadata["结束位置"]
    else:
        end_row, end_col = report
    feature_summary = _extract_feature_summary(staged)
    sheets = _validate_and_publish_workbook(context, staged)
    _publish_report_images(context, image_dir)
    summary = {
        "end_row": int(end_row),
        "end_col": int(end_col),
        "sheets": sheets,
        "label_combinations": _label_combinations(params),
        "feature_summary": summarize_dataframe(feature_summary),
    }
    summary.update(_overdue_summary(params))
    return _report_payload(summary, report)


def _resolve_model(context):
    spec = context.request.inputs.get("model")
    if spec is None:
        raise SkillExecutionError(code="SCHEMA_INVALID", message="缺少 inputs.model", field="inputs.model")
    return context.resolver.resolve(spec)


def _resolve_datasets(context, mapping: Any) -> Mapping[str, Any]:
    if not isinstance(mapping, Mapping) or not mapping:
        raise SkillExecutionError(
            code="SCHEMA_INVALID",
            message="parameters.datasets 必须是数据集名称到 inputs 键的非空映射",
            field="parameters.datasets",
        )
    resolved = OrderedDict()
    for dataset_name, input_name in mapping.items():
        if not isinstance(input_name, str) or input_name not in context.request.inputs:
            raise SkillExecutionError(
                code="SCHEMA_INVALID",
                message=f"数据集“{dataset_name}”引用了不存在的 inputs 键“{input_name}”",
                field=f"parameters.datasets.{dataset_name}",
            )
        value = context.resolver.resolve(context.request.inputs[input_name])
        if not isinstance(value, (pd.DataFrame, tuple, list)):
            raise SkillExecutionError(
                code="SCHEMA_INVALID",
                message=f"数据集“{dataset_name}”必须解析为 DataFrame 或 (X, y)",
                field=f"inputs.{input_name}",
            )
        resolved[str(dataset_name)] = value
    return resolved


def _auto_model_report(context) -> dict:
    params = _parameters(
        auto_model_report,
        context.request.parameters,
        reserved=("model", "save"),
        extra=("explain_config", "binning_constraints", "feature_psi_params"),
    )
    params = _target_parameters(context, params)
    for key in ("feature_info", "sample_weight", "prediction_method", "explain_config"):
        if key in params:
            params[key] = resolve(context, params[key])
    dataset_mapping = params.pop("datasets", None)
    datasets = _resolve_datasets(context, dataset_mapping)
    staged = _stage_workbook(context)
    report = auto_model_report(
        _resolve_model(context),
        datasets=datasets,
        save=str(staged),
        **params,
    )
    execution = report if isinstance(report, ReportResult) else getattr(report, "last_report_result_", None)
    if params.get("transactional") and execution is not None:
        # 内层事务生成带版本号的目录，按其实际制品清单交给外层技能事务。
        for item in execution.artifacts:
            path = Path(item["路径"])
            if item["类型"] == "excel":
                staged = path
            else:
                relative = path.relative_to(execution.metadata["版本目录"])
                context.artifacts.publish(path, str(relative), artifact_type=item["类型"])
    sheets = _validate_and_publish_workbook(context, staged)
    summary = {"datasets": list(datasets), "dataset_count": len(datasets), "sheets": sheets}
    if params.get("overdue") is not None:
        # 外部 (X, y) 的 y 优先，不把其标签错误归因于逾期比较符。
        generated_datasets = [name for name, value in datasets.items() if isinstance(value, pd.DataFrame) or (len(value) == 2 and value[1] is None)]
        if generated_datasets:
            summary.update(_overdue_summary(params))
            summary["label_datasets"] = generated_datasets
    else:
        summary.update(_overdue_summary(params))
    return _report_payload(summary, execution if params.get("return_result") or params.get("mode") else None)


def _swap_out_report(context) -> dict:
    params = _parameters(
        swap_out_report,
        context.request.parameters,
        reserved=("data", "save"),
    )
    params = _target_parameters(context, params)
    rules = resolve(context, params.get("rules"))
    if rules is None or (isinstance(rules, (str, list, tuple)) and not rules):
        raise SkillExecutionError(code="SCHEMA_INVALID", message="parameters.rules 不能为空", field="parameters.rules")
    params["rules"] = [rule(item, context) for item in (rules if isinstance(rules, (tuple, list)) else [rules])]
    if params.get("prior_rules") is not None:
        params["prior_rules"] = rule(params["prior_rules"], context)
    staged = _stage_workbook(context)
    swap_out_report(_data(context), save=str(staged), **params)
    sheets = _validate_and_publish_workbook(context, staged)
    return {"summary": {"rules": len(params["rules"]), "sheets": sheets, **_overdue_summary(params)}}


def register_report_operations(registry) -> None:
    """登记 hsreport 的三个完整报告操作。"""
    handlers = OrderedDict(
        [
            ("auto_feature_analysis", _auto_feature_analysis),
            ("auto_model_report", _auto_model_report),
            ("swap_out_report", _swap_out_report),
        ]
    )
    for name, handler in handlers.items():
        registry.register(OperationSpec("hsreport", name, handler))
