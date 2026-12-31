# -*- coding: utf-8 -*-
"""模型评估报告快速输出.

参考风控建模标准报告模板，提供多 Sheet 结构的模型报告，包括：
- 目录（带超链接）
- 基本信息（项目目标、样本统计、分月分布）
- 模型性能（KS/AUC/PSI、TOP n% LIFT、分月PSI、评分分箱）
- 入模变量重要性 & 分布
- 入模变量有效性分析（逐特征分箱表 + 金额口径 + PSI）
- 模型参数（评分卡详情）
- 模型部署需求
"""

from __future__ import annotations

from hscredit.utils.dates import date_groups, frequency_name
from hscredit.utils.arguments import analysis_inputs, report_inputs, normalize_freq

from ..utils.targets import TargetInput, bind_targets, validate_target_mode, reject_legacy_target_keywords

import logging
import copy
import inspect
import re
import warnings
from contextlib import contextmanager
from functools import partial, wraps
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import cloudpickle
import numpy as np
import pandas as pd

from ..excel.writer import _report_color_styles, _write_feature_summary

from ..utils.overdue import overdue_label, validate_overdue_operator
from ..core.metrics._semantics import rejection_statistics, validate_amounts
from ..utils.input_utils import normalize_dpd_values
from ._sample_stats import build_group_distribution_table, build_sample_stats_table
from ._model_context import ModelContextMixin, report_model_current, has_bound_sample_params, _model_stamp
from .result import ReportResult
from ._resources import ReportResourceMixin
from .model_explanation import build_model_explanation, explanation_to_dict, normalize_explain_config
from ..exceptions import SerializationError, ValidationError, ParallelExecutionError
from ..utils.parallel import (
    _ACTIVE_BUDGET,
    ParallelBudget,
    ParallelWorkload,
    parallel_execute,
    resolve_n_jobs,
    split_parallel_budget,
    validate_parallel_config,
)

logger = logging.getLogger(__name__)

_SUMMARY_PERCENT_METRICS = {"KS", "AUC", "坏样本率"}


@dataclass(frozen=True)
class _ModelComparisonParallelPlan:
    """模型比较外层和同时运行的数据集子任务预算。"""

    total_workers: int
    outer_workers: int
    child_workers: int
    has_parallel_children: bool


def _plan_model_comparison_parallel(
    n_jobs,
    model_task_count: int,
    dataset_task_count: int,
) -> _ModelComparisonParallelPlan:
    """在当前活动预算内按真实任务数规划模型比较并发。"""
    total_workers = resolve_n_jobs(n_jobs) or 1
    active_budget = _ACTIVE_BUDGET.get()
    if active_budget is not None:
        total_workers = min(total_workers, active_budget.available)
    total_workers = max(1, total_workers)
    model_task_count = max(0, int(model_task_count))
    dataset_task_count = max(0, int(dataset_task_count))
    has_parallel_children = model_task_count > 1 and dataset_task_count > 1 and total_workers > 1

    if has_parallel_children:
        outer_workers, child_budget = split_parallel_budget(
            total_workers,
            model_task_count,
            True,
        )
        child_workers = min(child_budget, dataset_task_count)
    elif model_task_count <= 1:
        outer_workers = 1
        child_workers = min(total_workers, max(1, dataset_task_count))
    else:
        outer_workers = min(total_workers, model_task_count)
        child_workers = 1

    return _ModelComparisonParallelPlan(
        total_workers=total_workers,
        outer_workers=max(1, outer_workers),
        child_workers=max(1, child_workers),
        has_parallel_children=has_parallel_children,
    )


def _execute_model_comparison_plan(function, tasks, plan, **kwargs):
    """执行模型外层计划，并在根调用建立等于请求总量的活动预算。"""
    token = None
    if _ACTIVE_BUDGET.get() is None:
        token = _ACTIVE_BUDGET.set(ParallelBudget(plan.total_workers, 0))
    try:
        return parallel_execute(
            function,
            tasks,
            n_jobs=plan.outer_workers,
            has_parallel_children=plan.has_parallel_children,
            **kwargs,
        )
    finally:
        if token is not None:
            _ACTIVE_BUDGET.reset(token)


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------


def _normalize_feature_names(features) -> Optional[List[str]]:
    """将特征名入参统一规整为 Python ``str`` 列表.

    兼容 numpy 数组、 ``np.str_`` 标量、pandas Index 等输入，
    避免对 numpy 数组直接做真值判断（ ``if`` / ``or`` ）时报错。
    """
    if features is None:
        return None
    if isinstance(features, str):
        return [features]
    if isinstance(features, (np.ndarray, pd.Index)):
        features = features.tolist()
    return [str(name) for name in list(features)]


def _ensure_dataframe(X, features: Optional[List[str]] = None) -> pd.DataFrame:
    from ..utils.arguments import validate_source_completion

    validate_source_completion(X)
    if isinstance(X, pd.DataFrame):
        out = X.copy()
        # numpy 字符串标量（np.str_）列名统一为 Python str，保证下游比较/索引一致
        if any(type(col) is not str and isinstance(col, str) for col in out.columns):
            out.columns = [str(col) if isinstance(col, str) else col for col in out.columns]
        return out
    arr = np.asarray(X)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    cols = _normalize_feature_names(features)
    if cols is None:
        cols = [f"feature_{i}" for i in range(arr.shape[1])]
    return pd.DataFrame(arr, columns=cols)


def _ensure_series(y, name: str = "target") -> pd.Series:
    if isinstance(y, pd.Series):
        out = y.copy()
        if out.name is None:
            out.name = name
        return out
    return pd.Series(np.asarray(y), name=name)


def _proba_pos(model, X) -> np.ndarray:
    """获取正类概率."""
    proba = np.asarray(model.predict_proba(X), dtype=float)
    if proba.ndim == 2 and proba.shape[1] >= 2:
        classes = getattr(model, "classes_", None)
        if classes is not None:
            positive = np.flatnonzero(np.asarray(classes) == 1)
            if len(positive) == 1:
                return proba[:, positive[0]]
        return proba[:, 1]
    return proba.reshape(-1)


def _safe_binary_metric(metric, y_true, y_score, **kwargs) -> float:
    """保留单类 KS 为 0 的约定，空集及单类 AUC 留空。"""
    from ..core.metrics import auc

    y_arr = np.asarray(y_true)
    effective = y_arr if kwargs.get("sample_weight") is None else y_arr[np.asarray(kwargs["sample_weight"]) > 0]
    if not len(effective) or (metric is auc and len(np.unique(effective[~pd.isna(effective)])) < 2):
        return np.nan
    return float(metric(y_arr, y_score, **kwargs))


def _summary_percent_cols(columns) -> List[Any]:
    """识别 summary 表中需要按百分比显示的列."""
    percent_cols: List[Any] = []
    for col in columns:
        metric = col[0] if isinstance(col, tuple) and col else col
        if metric in _SUMMARY_PERCENT_METRICS:
            percent_cols.append(col)
    return percent_cols


def _fitted_feature_names(model):
    names = getattr(model, "feature_names_", None)
    if names is None:
        names = getattr(model, "feature_names_in_", None)
    return _normalize_feature_names(names)


def _numeric_pipeline_names(steps, fields):
    """仅当整条预处理链保持数值字段一一对应时，恢复列转换器加前缀前的名称。"""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    transforms = [step for _, step in steps[:-1]]
    if len(transforms) == 2:
        # 平台的输入规范化函数只处理类型与非有限值，不生成新列。
        func = getattr(transforms[0], "func", None)
        if getattr(func, "__module__", None) == "hscredit.web.analysis" and getattr(func, "__name__", None) == "normalize_model_input":
            transforms = transforms[1:]
    if len(transforms) != 1 or not isinstance(transforms[0], ColumnTransformer):
        return {}
    prepare = transforms[0]
    names = {}
    for key, transformer, columns in getattr(prepare, "transformers_", []):
        if not isinstance(columns, (list, tuple, np.ndarray, pd.Index)):
            return {}
        if not len(columns) or transformer == "drop":
            continue
        components = [step for _, step in getattr(transformer, "steps", [("", transformer)])]
        if not all(isinstance(step, (SimpleImputer, StandardScaler)) for step in components):
            return {}
        if any(not isinstance(col, str) for col in columns):
            return {}
        try:
            if list(transformer.get_feature_names_out(columns)) != list(columns):
                return {}
        except (AttributeError, TypeError, ValueError):
            return {}
        names.update({f"{key}__{col}": col for col in columns})
    if len(names) != len(fields) or set(names.values()) != set(fields):
        return {}
    return names


def _model_input_frame(model, X, features):
    """按拟合字段顺序选择输入，排除报告的标签、日期和金额列。"""
    required_features = _fitted_feature_names(model)
    features = _normalize_feature_names(features)

    if required_features:
        missing = set(required_features).difference(X.columns)
        if missing:
            raise ValueError(f"数据集缺少以下模型特征: {missing}")
        return X[required_features]
    if features:
        missing = set(features).difference(X.columns)
        if missing:
            raise ValueError(f"数据集缺少以下模型特征: {missing}")
        return X[features]
    return X


def _prepare_report_dataset(task):
    """校验并准备单个报告数据集；worker 不执行模型方法。"""
    model, key, label, X, y, y_dict, features = task
    X_for_pred = _model_input_frame(model, X, features)
    if len(X) != len(y):
        raise ValueError(f"特征与标签样本数不一致: X={len(X)}, y={len(y)}")

    return key, label, X, y, y_dict, X_for_pred


def _normalize_prediction(model, result, expected_length: int, probability: bool) -> np.ndarray:
    """把唯一方法结果规整为与数据集等长的一维有限数组。"""
    try:
        raw_values = np.asarray(result)
    except (TypeError, ValueError) as exc:
        raise ValidationError("预测结果必须是数值数组") from exc
    if probability and raw_values.ndim == 2 and raw_values.shape[1] >= 2:
        from ..core.models._contracts import validate_probability_matrix

        if raw_values.shape[1] != 2:
            raise ValidationError("二分类概率必须为两列")
        classes = getattr(model, "classes_", None)
        try:
            values = validate_probability_matrix(raw_values, classes=classes, n_samples=expected_length)
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc
        positive_index = 1
        if classes is not None:
            from ._model_protocol import final_estimator
            from ..core.models._contracts import positive_class_index

            default = 1 if set(classes) == {0, 1} else classes[1]
            positive_index = positive_class_index(classes, getattr(final_estimator(model), "positive_class_", default))
        values = values[:, positive_index]
    else:
        if raw_values.ndim == 2 and raw_values.shape[1] == 1:
            raw_values = raw_values[:, 0]
        if raw_values.ndim != 1:
            raise ValidationError("method 返回值必须是一维数组或单列二维数组")
        if probability:
            from ..core.models._contracts import _probability_values

            try:
                values = _probability_values(raw_values)
            except ValueError as exc:
                raise ValidationError(str(exc)) from exc
        else:
            try:
                values = np.asarray(raw_values, dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValidationError("预测结果必须是数值数组") from exc
    if len(values) != expected_length:
        raise ValidationError(f"method 返回值长度 {len(values)} 与数据集长度 {expected_length} 不一致")
    if not probability and not np.isfinite(values).all():
        raise ValidationError("method 返回值必须全部为有限数值")
    # 固定本数据集的预测快照，并释放两列概率或复用缓冲区的底层引用。
    return values.copy()


def _invoke_named_prediction(model, X, method: str, prediction_kwargs=None) -> np.ndarray:
    """调用一次已校验的模型方法。"""
    method_name = "predict_proba" if method == "predict_prob" else method
    result = getattr(model, method_name)(X, **(prediction_kwargs or {}))
    return _normalize_prediction(model, result, len(X), probability=method_name == "predict_proba")


def _build_report_dataset(task):
    """准备数据，并在字符串 method 路径于共享 worker 中执行唯一预测。"""
    *base_task, method, prediction_kwargs = task
    prepared = _prepare_report_dataset(tuple(base_task))
    if method is None:
        return prepared
    key, label, X, y, y_dict, X_for_pred = prepared
    prediction = _invoke_named_prediction(base_task[0], X_for_pred, method, prediction_kwargs)
    return ReportDataset(name=key, label=label, X=X, y=y, prediction=prediction, y_dict=y_dict)


def _execute_report_predictions(tasks, **options):
    """保留数据集上下文，同时使概率/字段校验在串并行入口保持同一异常契约。"""
    try:
        return parallel_execute(_build_report_dataset, tasks, **options)
    except ParallelExecutionError as exc:
        if isinstance(exc.__cause__, ValidationError):
            raise ValidationError(str(exc)) from exc.__cause__
        raise


def _binary_metric_worker(task) -> Tuple[float, float, int, float]:
    """基于已缓存预测计算单个数据集/标签的确定性指标。"""
    from ..core.metrics import auc, ks

    y_true, y_proba, *options = task
    direction, weight = options if options else ("higher_risk", None)
    y_arr = np.asarray(y_true, dtype=float)
    proba_arr = np.asarray(y_proba)
    valid = np.isfinite(y_arr)
    y_arr = y_arr[valid]
    proba_arr = proba_arr[valid]
    if weight is not None:
        weight = np.asarray(weight)[valid]
    bad_rate = float(np.average(y_arr, weights=weight)) if len(y_arr) else np.nan
    return (
        _safe_binary_metric(ks, y_arr, proba_arr, sample_weight=weight),
        _safe_binary_metric(auc, y_arr, proba_arr, score_direction=direction, sample_weight=weight),
        len(y_arr),
        bad_rate,
    )


def _feature_psi_inputs(train, test, feature):
    """保持特征与标签的行位置一致。整列缺失时保留缺失箱，避免向分箱器传空表。"""
    expected, actual = train.X[feature], test.X[feature]
    valid_train, valid_test = expected.notna(), actual.notna()
    if not valid_train.any() or not valid_test.any():
        return expected, actual, np.concatenate([train.y.to_numpy(), test.y.to_numpy()])
    labels = np.concatenate([train.y.to_numpy()[valid_train.to_numpy()], test.y.to_numpy()[valid_test.to_numpy()]])
    return expected[valid_train], actual[valid_test], labels


def _psi_metric_worker(task) -> float:
    """计算一对评分分布 PSI。"""
    from ..core.metrics import psi

    expected, actual = task
    return float(psi(expected, actual))


def _feature_metric_worker(task) -> Tuple[float, float, float]:
    """计算单特征 IV/KS/PSI；不读取或修改报告实例状态。"""
    from ..core.metrics import iv, ks, psi

    y_true, train_values, test_values = task[:3]
    psi_params = task[3] if len(task) > 3 else {}

    def optional_metric(metric, *values):
        try:
            return float(metric(*values))
        except (TypeError, ValueError, ZeroDivisionError):
            return np.nan

    iv_value = optional_metric(iv, y_true, train_values)
    ks_value = optional_metric(ks, y_true, train_values)
    psi_value = optional_metric(lambda a, b: psi(a, b, **psi_params), train_values, test_values) if test_values is not None else np.nan
    return iv_value, ks_value, psi_value


def _compare_model_worker(task) -> Tuple[str, pd.DataFrame]:
    """构建单模型摘要；用于 ``compare_models`` 的模型外层并行。"""
    name, model, X_train, y_train, X_test, y_test, n_jobs, backend, config = task
    report = ModelReport(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        n_jobs=n_jobs,
        parallel_backend=backend,
        parallel_config=config,
    )
    return name, report.summary()


def _plot_filename_part(value):
    """保留图表标题中的业务名称，仅对路径分隔符等文件名保留字符转义。"""
    return re.sub(r'[%<>:"/\\|?*\x00-\x1f]', lambda match: f"%{ord(match[0]):02X}", str(value))


def _safe_close_figs():
    """安全关闭 matplotlib 图形以释放内存."""
    try:
        import matplotlib.pyplot as plt

        plt.close("all")
    except Exception:
        pass


def _safe_close_plot_result(result) -> None:
    """在线程内仅关闭当前绘图调用返回的画布，不误关其他线程图表."""
    try:
        import matplotlib.pyplot as plt

        candidate = result[0] if isinstance(result, tuple) and result else result
        if hasattr(candidate, "figure"):
            candidate = candidate.figure
        if hasattr(candidate, "savefig"):
            plt.close(candidate)
    except Exception:
        pass


@contextmanager
def _threaded_agg_rendering():
    """让当前报告工作线程使用独立 Agg 画布."""
    from ..core.viz.utils import _threaded_agg_rendering as rendering_context

    with rendering_context():
        yield


def _render_feature_plots(task):
    """单字段绘图任务只传递原始列、标签和已算好的分箱表，不序列化模型或全宽数据。"""
    from ..core.viz import bin_plot, ks_plot, psi_plot

    feature, plot_datasets, output_dir, constraints = task
    ds_keys = list(plot_datasets)
    display_name = getattr(plot_datasets[ds_keys[0]], "display_name", feature)
    failures = []

    def warn(message, *args):
        failures.append((message, tuple(str(value) for value in args)))

    group_paths: Dict[str, List[str]] = {}
    group_tables: Dict[str, pd.DataFrame] = {}

    bin_figs: List[str] = []
    for ds_key, ds in plot_datasets.items():
        path = str(output_dir / f"bin_{_plot_filename_part(feature)}_{_plot_filename_part(ds_key)}.png")
        try:
            table = ds.table
            plot_data = table.iloc[:-1].reset_index(drop=True) if len(table) > 1 else table
            figure = bin_plot(
                plot_data,
                desc=display_name,
                ending=f" {ds.label}",
                save=path,
                figsize=(12, 7),
            )
            _safe_close_plot_result(figure)
            bin_figs.append(path)
        except Exception as exc:
            warn(
                "生成特征分箱图失败 [特征=%s, 数据集=%s, 文件=%s]: %s",
                feature,
                ds.label,
                path,
                exc,
            )
    if bin_figs:
        group_paths[f"feat_bin_{feature}"] = bin_figs

    ks_figs: List[str] = []
    for ds_key, ds in plot_datasets.items():
        path = str(output_dir / f"ks_{_plot_filename_part(feature)}_{_plot_filename_part(ds_key)}.png")
        try:
            column = ds.X[feature].dropna()
            is_categorical = column.dtype == "object" or isinstance(column.dtype, (pd.StringDtype, pd.CategoricalDtype)) or (column.dtype in ["int64", "float64"] and column.nunique() <= 10)
            if is_categorical:
                continue
            target = ds.y.loc[column.index]
            if target.nunique() < 2:
                continue
            figure = ks_plot(
                column,
                target,
                title=f"{ds.label} {display_name}",
                save=path,
                figsize=(12, 7),
            )
            _safe_close_plot_result(figure)
            ks_figs.append(path)
        except Exception as exc:
            warn(
                "生成特征 KS 图失败 [特征=%s, 数据集=%s, 文件=%s]: %s",
                feature,
                ds.label,
                path,
                exc,
            )
    if ks_figs:
        group_paths[f"feat_hist_{feature}"] = ks_figs

    if len(ds_keys) >= 2:
        path = str(output_dir / f"psi_{_plot_filename_part(feature)}.png")
        try:
            train_ds = plot_datasets[ds_keys[0]]
            test_ds = plot_datasets[ds_keys[1]]
            train_values, test_values, psi_target = _feature_psi_inputs(train_ds, test_ds, feature)
            psi_result = psi_plot(
                train_values,
                test_values,
                y=psi_target,
                desc=display_name,
                save=path,
                result=True,
                plot=True,
                figsize=(15, 8),
                max_len=35,
                **constraints,
            )
            group_paths[f"feat_psi_{feature}"] = [path]
            if isinstance(psi_result, pd.DataFrame):
                group_tables[f"feat_psi_{feature}"] = psi_result
        except Exception as exc:
            warn("生成特征 PSI 图表失败 [特征=%s, 文件=%s]: %s", feature, path, exc)

    return group_paths, group_tables, failures


def _execute_plot_group(group):
    """执行一个完整图表分组；分组仅在线程后端中提交."""
    with _threaded_agg_rendering():
        return group()


def _merge_multi_label_bin_tables(tables: List[pd.DataFrame], labels: List[str]) -> pd.DataFrame:
    """将多个单标签分箱表合并为 MultiIndex 列的合并表。

    列结构：分箱详情列保持不变，其余列变为 (标签名, 列名) 的 MultiIndex。
    """
    if not tables:
        return pd.DataFrame()
    if len(tables) == 1:
        return tables[0]

    base = tables[0].copy()
    merge_cols = ["分箱标签", "指标含义", "指标名称", "指标明细"]
    available_merge = [c for c in merge_cols if c in base.columns]
    other_cols = [c for c in base.columns if c not in available_merge]

    # 重排列：合并列在前，明细列在后
    base = base[available_merge + other_cols]

    # 当没有可合并列时（cross-product 陷阱），改用 index 对齐拼接
    if not available_merge:
        result_parts = [base]
        for table, lbl in zip(tables[1:], labels[1:]):
            table_copy = table.copy()
            table_other = [c for c in table_copy.columns if c not in available_merge]
            table_multi_cols = [("分箱详情", c) for c in available_merge] + [(lbl, c) for c in table_other]
            table_copy.columns = pd.MultiIndex.from_tuples(table_multi_cols)
            result_parts.append(table_copy[table_other])
        result = pd.concat(result_parts, axis=1, keys=[labels[0]] + list(labels[1:]), names=["标签"])
        return result

    # 构建 MultiIndex 列
    multi_cols = []
    for col in base.columns:
        if col in available_merge:
            multi_cols.append(("分箱详情", col))
        else:
            multi_cols.append((labels[0], col))
    base.columns = pd.MultiIndex.from_tuples(multi_cols)

    for table, lbl in zip(tables[1:], labels[1:]):
        table_copy = table.copy()
        table_multi_cols = []
        for col in table_copy.columns:
            if col in available_merge:
                table_multi_cols.append(("分箱详情", col))
            else:
                table_multi_cols.append((lbl, col))
        table_copy.columns = pd.MultiIndex.from_tuples(table_multi_cols)
        merge_on = [("分箱详情", c) for c in available_merge]
        base = base.merge(table_copy, on=merge_on)

    return base


def _drop_bin_meta_cols(table: pd.DataFrame) -> pd.DataFrame:
    """删除分箱表中的 ``指标名称`` / ``指标含义`` 列（兼容扁平列与 MultiIndex 列）。"""
    drop_names = {"指标名称", "指标含义"}
    if isinstance(table.columns, pd.MultiIndex):
        keep = [c for c in table.columns if c[-1] not in drop_names]
    else:
        keep = [c for c in table.columns if c not in drop_names]
    return table[keep]


def _next_image_col(ws, start_col: int, width_px: int, default_width: float = 13.0) -> int:
    """根据图片像素宽度与各列实际列宽，计算紧邻图片右侧的下一列号。

    避免使用 ``insert_pic2sheet`` 固定 +8 列的返回值导致图片之间出现多余空列，
    使多张图片首尾紧挨着排列。
    """
    from openpyxl.utils import get_column_letter

    acc = 0.0
    col = start_col
    # 防御性上限，避免列宽异常时陷入死循环
    while acc < width_px and col < start_col + 60:
        dim = ws.column_dimensions.get(get_column_letter(col))
        if dim is None:
            covering = [d for d in ws.column_dimensions.values() if (d.min or 0) <= col <= (d.max or 0)]
            dim = max(covering, key=lambda d: d.min or 0) if covering else None
        width = dim.width if (dim is not None and dim.width) else default_width
        acc += width * 7.0 + 5.0
        col += 1
    return col


# ---------------------------------------------------------------------------
# 数据容器
# ---------------------------------------------------------------------------


@dataclass
class ReportDataset:
    name: str
    label: str  # 中文标签: "训练集" / "测试集" / "OOT"
    X: pd.DataFrame
    y: pd.Series
    prediction: np.ndarray
    y_dict: Optional[Dict[str, np.ndarray]] = None  # {label_name: y_array}，多标签场景下各标签的独立标签

    def __post_init__(self):
        self.y_proba = self.prediction
        self.score = self.prediction


# ---------------------------------------------------------------------------
# ModelReport
# ---------------------------------------------------------------------------


class ModelReport(ModelContextMixin, ReportResourceMixin):
    """面向报表输出的快速模型报告封装.

    参考风控建模标准报告模板，对已训练模型一站式生成多 Sheet 结构的
    Excel / HTML 报告，并提供各分项结果的获取方法（指标、分箱表、特征重要性、
    描述统计、相关性等）。支持任意多个数据集（训练/测试/OOT…）的横向对比，
    以及 ``overdue`` + ``dpds`` 的多逾期标签构建。

    **参数**

    （完整说明见  :meth:`__init__` ）

    :param X_train: 默认值为 ``None`` 。训练集特征（命名为 训练集）
    :param y_train: 默认值为 ``None`` 。训练集标签，None 时从 X_train 中通过 target / overdue+dpds 构建
    :param X_test: 默认值为 ``None`` 。测试集特征（命名为 测试集）
    :param y_test: 默认值为 ``None`` 。测试集标签，None 时从 X_test 中通过 target / overdue+dpds 构建
    :param X_oot: 默认值为 ``None`` 。跨时间验证集特征（命名为 跨时间验证集）
    :param y_oot: 默认值为 ``None`` 。跨时间验证集标签，None 时从 X_oot 中通过 target / overdue+dpds 构建
    :param prediction_method: 默认 None：分类模型 predict_proba，纯评分转换器 transform，回归模型 predict；显式方法名或 callable 优先。
    :type prediction_method: Union[str, Callable]
    :param prediction_kwargs: 默认值为 ``None`` 。推理方法的参数字典；同时支持方法名和 callable
    :type prediction_kwargs: Optional[Dict[str, Any]]
    :param explain_config: 默认使用原生特征重要性，缺少时自动计算全局 SHAP 重要性。显式设置 enabled=False 可关闭回退。
    :type explain_config: Optional[Dict[str, Any]]
    :param n_jobs: 并行总预算，默认 ``-1`` 自动按物理核与工作量调度； ``1`` 或 ``None`` 为串行，
        正整数为 worker 上限， ``0 < n_jobs < 1`` 为物理核比例（向上取整）。
        不接受布尔值、 ``0`` 或小于 ``-1`` 的值；嵌套任务共享总预算。

    :param parallel_backend: joblib 后端名称，默认 ``None`` 由模块选择；常用 ``"threading"`` 、
        ``"loky"`` 、 ``"multiprocessing"`` ，也可使用已注册后端。
        显式后端必须与 ``parallel_config`` 中的共享内存要求兼容。

    :type parallel_backend: Optional[str]
    :param parallel_config: 默认值为 ``None`` 。并行配置字典或 ``None`` 。支持 ``adaptive`` 、 ``prefer`` 、 ``require`` 、
        ``batch_size`` 、 ``pre_dispatch`` 、 ``max_nbytes`` 、 ``mmap_mode`` 、
        ``temp_folder`` 、 ``timeout`` 、 ``verbose`` 、 ``inner_max_num_threads`` 、
        ``backend_kwargs`` ；并行数和后端应分别通过对应公共参数传入。

    :type parallel_config: Optional[Dict[str, Any]]
    :param score_direction: higher_risk/higher_safe；默认按预测方法和评分刻度确定，不按标签反转概率。
    :type score_direction: Optional[str]
    :param metrics: 默认值为 ``None`` 。get_metric/ loss.metric() 等统一指标对象或名称，附加到性能表与Excel
        这些指标需要 prediction_method='predict_proba' 的概率输入。

    :param sample_weight: 默认值为 ``None`` 。加权性能对照的显式权重，主表仍按实际订单统计；可传列名、{数据集名称: 权重} 或单数据集的一维权重

    :param model: 已训练好的模型，需实现 ``predict`` / ``predict_proba``
    :param datasets: 默认值为 ``None`` 。数据集字典或列表（推荐），如 ``{'train': df, 'test': df}``
        DataFrame 需含目标列或配合 ``overdue`` / ``dpds`` 构建标签

    :type datasets: Optional[Union[List, Dict]]
    :param X_train/y_train/X_test/y_test: 兼容 sklearn 风格的数据传入方式
    :param target: 默认值为 ``None`` 。支持列名、一维 Series/ndarray/list、callable，
        或 ``{标签名: 标签数据或 callable}``；与 ``overdue+dpds`` 互斥。
        callable 接收当前完整 DataFrame；Series 按索引对齐，数组和列表按行位置对应。
        None 且未指定逾期模式时沿用模型的目标配置。
    :type target: Optional[TargetInput]
    :param overdue: 默认值为 ``None`` 。逾期天数字段名或字段名序列；与 ``dpds`` 必须同时传入，
        与 ``target`` 互斥，标签方向由 ``overdue_operator`` 控制。
    :type overdue: Optional[Union[str, List[str]]]
    :param dpds: 默认值为 ``None`` 。逾期阈值标量或非空序列，支持整数或小数；
        必须与 ``overdue`` 同时传入。按 ``overdue × dpds`` 组合生成标签。
    :type dpds: Optional[Union[int, float, List[Union[int, float]]]]
    :param overdue_operator: 比较符（>、>=、<、<=）；独立逾期参数，缺省时使用 >。
    :type overdue_operator: Optional[str]
    :param del_grey: 是否逐标签剔除灰客户。``target`` 模式剔除非 0/1 的非缺失值；缺失由 handle_missing_target 独立处理；
        逾期模式下 ``>`` 剔除 ``(0, DPD]``，``>=`` 剔除 ``(0, DPD)``，
        ``<``、``<=`` 不设置灰区。各标签独立计算有效样本分母。
        默认 False；显式标签中非 0/1 值按 0 计算，逾期标签按比较结果计算。
    :type del_grey: bool
    :param features: 默认值为 ``None`` 。特征名称列表，可选；None 时自动从模型 feature_names_ / feature_names_in_ 获取
    :type features: Optional[List[str]]

    **属性**

    - model: 传入的已训练模型

    - features: 最终使用的特征名称列表

    - _datasets: 解析后的各数据集（key ->  :class:`ReportDataset` ）

    **参考样例**

    >>> from hscredit.report import ModelReport
    >>> report = ModelReport(model, datasets={'train': train_df, 'test': test_df})
    >>> report.get_metrics()            # 各数据集指标对比
    >>> report.get_feature_importance(top_n=20)
    >>> report.to_excel('模型报告.xlsx')  # 导出多 Sheet 报告
    """

    _PERCENT_COLS = [
        "样本占比",
        "好样本占比",
        "坏样本占比",
        "坏样本率",
        "LIFT值",
        "坏账改善",
        "累积LIFT值",
        "累积坏账改善",
        "分档KS值",
    ]
    _CONDITION_COLS = ["样本占比", "坏样本率", "LIFT值", "累积LIFT值", "坏账改善", "累积坏账改善", "分档KS值"]

    _performance_title = "模型性能验证指标"
    _supports_tabular_shap = True

    def __init__(
        self,
        model,
        X_train=None,
        y_train=None,
        X_test=None,
        y_test=None,
        X_oot=None,
        y_oot=None,
        features: Optional[List[str]] = None,
        target: Optional[TargetInput] = None,
        datasets: Optional[Union[List, Dict]] = None,
        overdue: Optional[Union[str, List[str]]] = None,
        dpds: Optional[Union[int, float, List[Union[int, float]]]] = None,
        del_grey: bool = False,
        prediction_method: Optional[Union[str, Callable]] = None,
        prediction_kwargs: Optional[Dict[str, Any]] = None,
        explain_config: Optional[Dict[str, Any]] = None,
        n_jobs=-1,
        parallel_backend: Optional[str] = None,
        parallel_config: Optional[Dict[str, Any]] = None,
        *,
        overdue_operator: Optional[str] = None,
        score_direction: Optional[str] = None,
        metrics=None,
        sample_weight=None,
        show_weighted_metrics=False,
        long_format: bool = False,
        binning_reference="train",
        rules=None,
        cache_policy="full",
        handle_missing_target="drop",
        **kwargs,
    ):
        """初始化模型报告.

        数据集传入支持三种方式，内部统一规整为 ``{数据集名称: (X, y)}`` 的 dict 结构：

        1. datasets 为 dict：直接以 key 作为数据集名称，
           如 ``{'训练集': df, 'OOT': df}`` 或 ``{'train': (X, y), 'test': (X, y)}``

        2. datasets 为 list：依次命名为 数据集1、数据集2、...、数据集N

        3. X_train/X_test/X_oot 参数：依次命名为 训练集、测试集、跨时间验证集

        标签（y）解析遵循 hscredit 统一的两种传参风格：

        - sklearn 风格：显式传入 y（如 ``X_train=X, y_train=y`` 或
          ``datasets={'train': (X, y)}`` ），y 优先使用

        - scorecardpipeline 风格：数据全部在 X 中，通过 ``target='列名'`` 提取标签

        - overdue + dpds 组合：与 target 模式互斥，按 overdue_operator 比较逾期天数与阈值构建标签

        示例::

            # 方式1: datasets dict（key 即数据集名称，X 中含目标列）
            report = ModelReport(model, datasets={'训练集': train_df, 'OOT': oot_df}, target='target')

            # 方式2: datasets list（自动命名为 数据集1、数据集2）
            report = ModelReport(model, datasets=[train_df, test_df], target='target')

            # overdue/dpds 自动构建标签（X 中不含目标列，与 target 模式互斥）
            report = ModelReport(
                model,
                datasets={'建模集': df},
                overdue='dpds',     # 逾期天数列名
                dpds=[15, 7, 0],    # 任一 MOB 下 DPD > threshold 则 y=1
            )

            # 方式3: 兼容 sklearn API（显式传入 y，y 优先于 target）
            report = ModelReport(model, X_train=X, y_train=y, X_test=X_val, y_test=y_val)

            # 方式3: 含跨时间验证集
            report = ModelReport(model, X_train=X, y_train=y, X_oot=X_oot, y_oot=y_oot)

        :param model: 训练好的模型（ScoreCard / XGBoost / LightGBM / sklearn 等）
        :param datasets: 数据集字典/列表（推荐方式），dict 的 key 直接作为数据集名称
        :param X_train: 训练集特征（命名为 训练集）
        :param y_train: 训练集标签，None 时从 X_train 中通过 target / overdue+dpds 构建
        :param X_test: 测试集特征（命名为 测试集）
        :param y_test: 测试集标签，None 时从 X_test 中通过 target / overdue+dpds 构建
        :param X_oot: 跨时间验证集特征（命名为 跨时间验证集）
        :param y_oot: 跨时间验证集标签，None 时从 X_oot 中通过 target / overdue+dpds 构建
        :param features: 特征名称列表，可选；None 时自动从模型 feature_names_ / feature_names_in_ 获取
        :param target: 默认值为 ``None`` 。支持列名、一维 Series/ndarray/list、callable，
            或 ``{标签名: 标签数据或 callable}``；与 ``overdue+dpds`` 互斥。
            callable 接收当前完整 DataFrame；Series 按索引对齐，数组和列表按行位置对应。
            None 且未指定逾期模式时沿用模型的目标配置。
        :param overdue: 默认值为 ``None`` 。逾期天数字段名或字段名序列；与 ``dpds`` 必须同时传入，
            与 ``target`` 互斥，标签方向由 ``overdue_operator`` 控制。
        :param dpds: 默认值为 ``None`` 。逾期阈值标量或非空序列，支持整数或小数；
            必须与 ``overdue`` 同时传入。按 ``overdue × dpds`` 组合生成标签。
        :param overdue_operator: 比较符（>、>=、<、<=）；None 时默认 >。
            target 模式不解释 overdue_operator。

        :param del_grey: 是否逐标签剔除灰客户。``target`` 模式剔除非 0/1 的非缺失值；缺失由 handle_missing_target 独立处理；
            逾期模式下 ``>`` 剔除 ``(0, DPD]``，``>=`` 剔除 ``(0, DPD)``，
            ``<``、``<=`` 不设置灰区。各标签独立计算有效样本分母。
            默认 False；显式标签中非 0/1 值按 0 计算，逾期标签按比较结果计算。
        :param prediction_method: 默认 None：分类模型 predict_proba，纯评分转换器 transform，回归模型 predict；也支持任意已实现的方法名或 callable。
        :param prediction_kwargs: 推理方法的参数字典；同时支持方法名和 callable
        :param explain_config: 默认使用原生特征重要性，缺少时自动计算全局 SHAP 重要性。显式设置 enabled=False 可关闭回退。
        :param score_direction: higher_risk/higher_safe；默认按预测方法和评分刻度确定，不按标签反转概率。
        :param metrics: get_metric/ loss.metric() 等统一指标对象或名称，附加到性能表与Excel。
            这些指标需要 prediction_method='predict_proba' 的概率输入。

        :param sample_weight: 加权性能对照的显式权重，主表仍按实际订单统计；可传列名、{数据集名称: 权重} 或单数据集的一维权重。
        :param n_jobs: 并行工作数；-1 自动保留 CPU，None 使用兼容串行模式
        :param parallel_backend: joblib 后端，如 ``threading`` 或 ``loky``
        :param parallel_config: joblib 其他并行配置，保留调用者字典引用
        :param kwargs: 透传给 callable 的额外同名参数

        :param handle_missing_target: 缺失标签策略，默认 drop 剔除；positive 归为正样本，negative 归为负样本，raise 报错。与 del_grey 独立。

        :param show_weighted_metrics: 是否在实际订单指标右侧并列显示显式 sample_weight 的加权性能，默认 False。
        :param long_format: 多标签评分与特征分箱表是否按标签逐行输出，默认 False 按标签展开列。
        :param binning_reference: 分箱基准：train（默认）复用训练规则，independent 为各数据集独立拟合。
        :param cache_policy: 派生缓存保留策略：full（默认）保留，none 在一次公开操作结束后释放。
        :param rules: 指定分箱规则；列表用于评分，字典按特征名指定，score 或 __score__ 指定评分规则。默认 None。
        """
        if overdue_operator is not None:
            validate_overdue_operator(overdue_operator)
        if target is None and overdue is None and dpds is None:
            from ..core.models._contracts import model_target_name

            target = model_target_name(model)
        validate_target_mode(target, overdue, dpds)
        reject_legacy_target_keywords(kwargs)
        for old, new in (
            ("feature_names", "features"),
            ("method", "prediction_method"),
            ("method_kwargs", "prediction_kwargs"),
            ("user_splits", "rules"),
        ):
            if old in kwargs:
                raise TypeError(f"{old} 参数已移除，请使用 {new}")
        self.overdue, self.dpds = overdue, dpds
        self.model = model
        from ._regression_model import is_regression

        self.task_type_ = "regression" if is_regression(model) else "binary"
        if self.task_type_ == "regression" and (overdue is not None or dpds is not None or del_grey):
            raise ValidationError("回归报告不使用逾期二分类或剔灰配置，请直接提供连续目标")
        if prediction_method is None:
            from ._model_protocol import default_prediction_method

            prediction_method = default_prediction_method(model, self.task_type_)
        self.explain_config = normalize_explain_config(explain_config)
        if self.task_type_ == "regression" and self.explain_config["enabled"]:
            if self.explain_config["scope"] != "importance":
                raise ValidationError("回归报告请使用 explain_config 的 scope='importance'")
            if explain_config.get("model_output", "prediction") != "prediction":
                raise ValidationError("回归 SHAP 使用 model_output='prediction'")
            self.explain_config["model_output"] = "prediction"
        self._feature_names = _normalize_feature_names(features)
        if not isinstance(prediction_method, str) and not callable(prediction_method):
            raise ValidationError("prediction_method 必须是方法名字符串或 callable")
        if isinstance(prediction_method, str):
            normalized_method = "predict_proba" if prediction_method == "predict_prob" else prediction_method
            if not callable(getattr(model, normalized_method, None)):
                prefix = "回归报告需要连续预测值；" if self.task_type_ == "regression" else ""
                raise ValidationError(f"{prefix}prediction_method={normalized_method!r}：模型 {type(model).__name__} 不支持该方法")
        if prediction_kwargs is not None and not isinstance(prediction_kwargs, dict):
            raise ValidationError("prediction_kwargs 必须是字典或 None")
        self.prediction_method = prediction_method
        self.prediction_kwargs = dict(prediction_kwargs or {})
        if prediction_method in ("predict_proba", "predict_prob") and any(self.prediction_kwargs.get(k) for k in ("raw_score", "output_margin", "pred_leaf", "pred_contrib", "pred_contribs")):
            raise ValidationError("概率报告不能使用原始分数、叶节点或贡献值，请返回类别概率")
        self._init_model_context(score_direction, metrics, sample_weight)
        if not isinstance(show_weighted_metrics, (bool, np.bool_)):
            raise ValidationError("show_weighted_metrics 必须为布尔值")
        if show_weighted_metrics and sample_weight is None:
            raise ValidationError("加权性能对照需要显式提供 sample_weight")
        if binning_reference not in ("train", "independent"):
            raise ValidationError("binning_reference 必须为 'train' 或 'independent'")
        self.show_weighted_metrics = bool(show_weighted_metrics)
        if cache_policy not in ("full", "none"):
            raise ValidationError("cache_policy 必须为 'full' 或 'none'")
        self.cache_policy = cache_policy
        self._init_resource_state()
        if not isinstance(long_format, (bool, np.bool_)):
            raise ValidationError("long_format 必须为布尔值")
        self.long_format = bool(long_format)
        self.binning_reference = binning_reference
        self.rules = copy.deepcopy(rules)
        self._reference_binners = {}
        self._reference_locks = {}
        self.kwargs = dict(kwargs)
        if "binning_constraints" in self.kwargs:
            constraints = self.kwargs["binning_constraints"]
            if not isinstance(constraints, dict) or constraints.keys() - {"min_bin_size", "min_n_bins"}:
                raise ValidationError("binning_constraints 必须是仅包含 min_bin_size、min_n_bins 的字典")
            self.kwargs["binning_constraints"] = constraints.copy()
        # 特征的非缺失样本可能少于默认 PSI 箱占比，允许调用者显式配置，
        # 与评分 PSI 分开，保留既有报告的默认计算口径。
        feature_psi_params = self.kwargs.get("feature_psi_params", {})
        if not isinstance(feature_psi_params, dict):
            raise ValidationError("feature_psi_params 必须为字典")
        if "feature_psi_params" in self.kwargs:
            self.kwargs["feature_psi_params"] = copy.deepcopy(feature_psi_params)
        self.method_source_ = None
        if callable(prediction_method):
            try:
                self.method_source_ = inspect.getsource(prediction_method).strip()
            except (OSError, TypeError):
                pass
        self.n_jobs = n_jobs
        self.parallel_backend = parallel_backend
        self.parallel_config = parallel_config
        if overdue_operator is None:
            overdue_operator = ">"
        self.overdue_operator = validate_overdue_operator(overdue_operator)
        self.del_grey = bool(del_grey)
        from ..utils.overdue import validate_missing_target

        self.handle_missing_target = validate_missing_target(handle_missing_target)
        if self.task_type_ == "regression" and self.handle_missing_target not in ("drop", "raise"):
            raise ValidationError("回归目标的 handle_missing_target 仅支持 drop 或 raise")
        self.init_params_ = {
            "model": model,
            "datasets": datasets,
            "X_train": X_train,
            "y_train": y_train,
            "X_test": X_test,
            "y_test": y_test,
            "X_oot": X_oot,
            "y_oot": y_oot,
            "features": features,
            "target": target,
            "overdue": overdue,
            "dpds": dpds,
            "del_grey": del_grey,
            "handle_missing_target": handle_missing_target,
            "overdue_operator": overdue_operator,
            "prediction_method": prediction_method,
            "prediction_kwargs": prediction_kwargs,
            "n_jobs": n_jobs,
            "parallel_backend": parallel_backend,
            "parallel_config": parallel_config,
            "explain_config": explain_config,
            "score_direction": score_direction,
            "metrics": metrics,
            "sample_weight": sample_weight,
            "show_weighted_metrics": show_weighted_metrics,
            "long_format": self.long_format,
            "binning_reference": binning_reference,
            "rules": self.rules,
            "cache_policy": cache_policy,
        }

        # 在任何预测任务启动前完成公共配置校验；保留调用者传入字典的对象身份。
        validate_parallel_config(parallel_backend, parallel_config)
        resolve_n_jobs(n_jobs, task_count=1)

        self._target_cfg = target

        # 构建数据集
        self._datasets: Dict[str, ReportDataset] = {}
        self._datasets_info: Dict[str, str] = {}  # key -> label

        # 多标签指标名列表（用于多标签报告），按构建顺序从第一个数据集获取
        # 当 overdue/dpds 产生多指标时填充，如 ['dpds_m1>15', 'dpds_m1>7', 'dpds_m1>0', ...]
        self._label_names: List[str] = []
        self._label_aliases = {}
        self._dataset_target_sources = {}

        # 所有缓存仅在完整计算成功后提交。
        self.report_warnings_ = []
        self._metrics_cache: Dict[Optional[str], pd.DataFrame] = {}
        self._label_prediction_cache = {}
        self._summary_cache: Optional[pd.DataFrame] = None
        self._raw_importance_cache: Optional[pd.Series] = None
        self._importance_cache: Optional[pd.DataFrame] = None
        self._features_describe_cache: Optional[pd.DataFrame] = None
        self._corr_cache: Optional[pd.DataFrame] = None
        self._bin_table_cache: Dict[Tuple[Any, ...], pd.DataFrame] = {}
        self._feature_bin_table_cache: Dict[Tuple[Any, ...], pd.DataFrame] = {}
        self._lift_table_cache: Dict[Tuple[Any, ...], pd.DataFrame] = {}
        self._monthly_metrics_cache: Dict[str, pd.DataFrame] = {}
        self._monthly_psi_cache: Dict[str, pd.DataFrame] = {}
        self._features_summary_cache: Optional[pd.DataFrame] = None
        self._model_explanation_cache: Optional[Dict[str, Any]] = None

        # 确定目标列名
        self._target_name = self._resolve_target_name(self._target_cfg)

        # 将各种传入形式统一规整为 {数据集名称: (X, y)}，再基于该结构构建数据集
        normalized = self._normalize_datasets(
            datasets=datasets,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            X_oot=X_oot,
            y_oot=y_oot,
        )
        if len(normalized) > 1 and has_bound_sample_params(self.metrics):
            raise ValueError("多个报告数据集不能共用绑定逐行金融参数的指标；金额加权请使用 sample_weight 列名，或分别创建报告")
        self._init_from_normalized(normalized)

        self.feature_names = self._report_feature_names()
        self._configure_importance_fallback(explain_config)
        for key in self._datasets:
            self._metric_weight(key, weighted=True)
        self._capture_model_context()

    @wraps(__init__)
    def __new__(cls, model=None, *args, **kwargs):
        if getattr(model, "is_graph_model", False):
            from ._regression_model import is_regression
            from .graph_model_report import GraphModelReport, GraphRegressionReport

            if cls in (ModelReport, GraphModelReport):
                return object.__new__(GraphRegressionReport if is_regression(model) else GraphModelReport)
        return object.__new__(cls)

    def _report_feature_names(self):
        """解析当前报告用于变量分析的字段。"""
        # 解析最终使用的特征名列表
        # 优先级：显式传入 features > 模型自带 feature_names_ / feature_names_in_ > 数据集列名
        model_required = _fitted_feature_names(self.model)

        if self._feature_names:
            # 显式传入：按模型实际入模特征过滤（排除 MOB1、放款金额 等非入模字段），保留传入顺序
            names = list(self._feature_names)
            if model_required:
                names = [f for f in names if f in model_required]
            return names
        elif model_required:
            # 未显式传入：直接从模型获取入模特征（顺序以模型为准）
            return list(model_required)
        elif self._datasets:
            first_ds = next(iter(self._datasets.values()))
            return list(first_ds.X.columns)
        else:
            return []

    def _supplementary_chapters(self, training_name, *, include_sample_records=True):
        """返回工作表名称到（目录说明、渲染方法）的映射，各附页在工作簿发布前写入。"""
        if getattr(self, "_evaluation_comparison", None):
            from ._comparison_plots import write_evaluation_chapter

            index = int(training_name.split("-")[0]) + 1
            return {f"{index}-多标签评估": ("同一模型在各数据集、各评估标签的指标与对比曲线", partial(write_evaluation_chapter, self._evaluation_comparison))}
        return {}

    def _invalidate_caches(self) -> None:
        """清除所有依赖数据集的派生结果。"""
        self.report_warnings_ = []
        self.report_skips_ = []
        self._metrics_cache.clear()
        self._label_prediction_cache.clear()
        self._summary_cache = None
        self._raw_importance_cache = None
        self._importance_cache = None
        self._features_describe_cache = None
        self._corr_cache = None
        self._bin_table_cache.clear()
        self._feature_bin_table_cache.clear()
        self._lift_table_cache.clear()
        self._monthly_metrics_cache.clear()
        self._monthly_psi_cache.clear()
        self._features_summary_cache = None
        self._model_explanation_cache = None
        self._reference_binners = {}
        self._reference_locks = {}

    def _report_warning(self, message, *args, json_section=None) -> None:
        """保留现有日志，同时把导出中的降级明确记录为失败章节。"""
        rendered = message % args if args else str(message)
        title = "降级：" + str(message).split("[")[0].strip()
        warning = {"章节": title, "说明": rendered}
        if json_section is not None:
            warning["JSON章节"] = json_section
        if warning not in getattr(self, "report_warnings_", []):
            self.report_warnings_ = [*getattr(self, "report_warnings_", []), warning]
        result = getattr(self, "_execution_result", None)
        if result is not None:
            previous = result.sections.get(title)
            if previous is None or rendered not in previous.reason:
                result.failure(title, rendered)

    def _report_not_applicable(self, title, reason):
        """显式记录算法或配置不提供的可选内容，不把正常能力限制伪装成计算失败。"""
        entry = {"章节": title, "说明": reason}
        if entry not in getattr(self, "report_skips_", []):
            self.report_skips_ = [*getattr(self, "report_skips_", []), entry]
        result = getattr(self, "_execution_result", None)
        if result is not None:
            result.skip(title, reason)

    def _run_cache_transaction(self, function, *args, **kwargs):
        """隔离派生缓存写入；仅在整个公共输出操作成功后提交。"""
        cache_names = (
            "_label_prediction_cache",
            "_metrics_cache",
            "_summary_cache",
            "_raw_importance_cache",
            "_importance_cache",
            "_features_describe_cache",
            "_corr_cache",
            "_bin_table_cache",
            "_feature_bin_table_cache",
            "_lift_table_cache",
            "_monthly_metrics_cache",
            "_monthly_psi_cache",
            "_features_summary_cache",
            "_model_explanation_cache",
            "_reference_binners",
        )
        original = {name: getattr(self, name) for name in cache_names}
        for name, value in original.items():
            # 映射缓存使用独立容器，避免失败尝试污染调用方持有的旧引用。
            setattr(self, name, dict(value) if isinstance(value, dict) else value)
        try:
            return function(*args, **kwargs)
        except Exception:
            for name, value in original.items():
                setattr(self, name, value)
            raise

    def __getstate__(self):
        """把 callable method 转为 cloudpickle 载荷，避免执行源码字符串。"""
        self._assert_model_current()
        state = dict(self.__dict__)
        # SHAP 后端保存了本次解释的预测回调，恢复报告时由配置重建。
        if self._auto_shap:
            state["_model_explanation_cache"] = None
        state.pop("_reference_locks", None)
        state.pop("_operation_lock", None)
        state["_active_operations"] = 0
        state["_metrics_payload"] = cloudpickle.dumps(self.metrics)
        state["metrics"] = []
        state["init_params_"] = {**state.get("init_params_", {}), "metrics": None}
        if callable(self.prediction_method):
            try:
                state["_method_payload"] = cloudpickle.dumps(self.prediction_method)
            except Exception as exc:
                raise SerializationError(f"method callable 无法序列化: {exc}") from exc
            state["prediction_method"] = None
            init_params = dict(state.get("init_params_", {}))
            init_params["prediction_method"] = None
            state["init_params_"] = init_params
        try:
            state["_target_payload"] = cloudpickle.dumps(self._target_cfg)
        except Exception as exc:
            raise SerializationError(f"target 标签定义无法序列化: {exc}") from exc
        state["_target_cfg"] = None
        init_params = dict(state.get("init_params_", {}))
        init_params["target"] = None
        state["init_params_"] = init_params
        return state

    def __setstate__(self, state):
        """从可信制品恢复 callable method。"""
        state = dict(state)
        payload = state.pop("_method_payload", None)
        target_payload = state.pop("_target_payload", None)
        metrics_payload = state.pop("_metrics_payload", None)
        self.__dict__.update(state)
        self.handle_missing_target = state.get("handle_missing_target", "drop")
        self.long_format = state.get("long_format", False)
        self.binning_reference = state.get("binning_reference", "train")
        self.rules = state.get("rules")
        self.show_weighted_metrics = state.get("show_weighted_metrics", False)
        self.cache_policy = state.get("cache_policy", "full")
        self._init_resource_state()
        self._reference_binners = state.get("_reference_binners", {})
        self._reference_locks = {}
        self._label_aliases = state.get("_label_aliases", {})
        self._dataset_target_sources = state.get("_dataset_target_sources", {})
        self.explain_config = normalize_explain_config(state.get("explain_config"))
        self._label_prediction_cache = {}
        # 旧报告可能缓存联合标签的月度结果，恢复后按当前首标签口径重算。
        self._monthly_metrics_cache = {}
        if not hasattr(self, "task_type_"):
            from ._regression_model import is_regression

            if is_regression(self.model):
                raise SerializationError("旧版回归报告使用了二分类口径，请用原始数据重新创建 ModelReport")
            self.task_type_ = "binary"
        self.overdue = state.get("overdue", state.get("init_params_", {}).get("overdue"))
        self.dpds = state.get("dpds", state.get("init_params_", {}).get("dpds"))
        if target_payload is not None:
            self._target_cfg = cloudpickle.loads(target_payload)
            self.init_params_["target"] = self._target_cfg
        # 新增比较符之前的报告按 > 生成标签，恢复时补齐配置以支持继续计算和添加数据集。
        init_params = dict(state.get("init_params_", {}))
        self.overdue_operator = validate_overdue_operator(state.get("overdue_operator", init_params.get("overdue_operator") or ">"))
        init_params["overdue_operator"] = self.overdue_operator
        self.init_params_ = init_params
        if payload is not None:
            try:
                self.prediction_method = cloudpickle.loads(payload)
            except Exception as exc:
                raise SerializationError(f"method callable 无法恢复: {exc}") from exc
            self.init_params_["prediction_method"] = self.prediction_method
        if not hasattr(self, "score_direction"):
            self._init_model_context(None, None, None)
        if metrics_payload is not None:
            self.metrics = cloudpickle.loads(metrics_payload)
            self.init_params_["metrics"] = self.metrics
        if "_auto_shap" not in state:
            self._auto_shap = False
            if not getattr(self, "_data_released", False):
                # 旧重要性表可能缓存为空，或使用了位置映射；只重算相关的字段统计。
                self._raw_importance_cache = self._importance_cache = None
                self._features_describe_cache = self._features_summary_cache = self._corr_cache = None
                self._configure_importance_fallback(self.init_params_.get("explain_config"))
                if self._auto_shap:
                    self._model_explanation_cache = None
        if not hasattr(self, "model_context_") or "最终模型参数" not in self.model_context_:
            self._capture_model_context()
        if state.get("evaluation_protocol_", 0) < 2:
            self._invalidate_caches()
        self.evaluation_protocol_ = 2
        # 数组在序列化后可从视图变成连续内存，重绑布局相关指纹；序列化前已校验模型未变化。
        self._model_stamp_ = _model_stamp(self.model)

    def _call_custom_method(self, X, **input_aliases):
        """按签名同名注入上下文并严格调用 callable 一次。"""
        signature = inspect.signature(self.prediction_method)
        available: Dict[str, Any] = dict(self.init_params_)
        for name, value in vars(self).items():
            available.setdefault(name, value)
        available.update(self.kwargs)
        available.update(self.prediction_kwargs)
        available.update({"self": self, "report": self, "x": X, "X": X})
        available.update(input_aliases)

        args: List[Any] = []
        call_kwargs: Dict[str, Any] = {}
        consumed = set()
        missing = []
        accepts_kwargs = False
        for parameter in signature.parameters.values():
            if parameter.kind == inspect.Parameter.VAR_POSITIONAL:
                continue
            if parameter.kind == inspect.Parameter.VAR_KEYWORD:
                accepts_kwargs = True
                continue
            if parameter.name in available:
                consumed.add(parameter.name)
                if parameter.kind == inspect.Parameter.POSITIONAL_ONLY:
                    args.append(available[parameter.name])
                else:
                    call_kwargs[parameter.name] = available[parameter.name]
            elif parameter.default is inspect.Parameter.empty:
                missing.append(parameter.name)

        if missing:
            raise ValidationError(f"method callable 缺少必填参数 {missing}，可用参数: {sorted(available)}")
        if accepts_kwargs:
            call_kwargs.update({name: value for name, value in available.items() if name not in consumed})
        return self.prediction_method(*args, **call_kwargs)

    def _normalize_method_result(self, result, X: pd.DataFrame, probability: bool) -> np.ndarray:
        """把唯一方法结果规整为与数据集等长的一维有限数组。"""
        return _normalize_prediction(self.model, result, len(X), probability=probability)

    def _calculate_prediction(self, X: pd.DataFrame) -> np.ndarray:
        """调用一次指定 method 并返回唯一数据集结果。"""
        if callable(self.prediction_method):
            return self._normalize_method_result(self._call_custom_method(X), X, probability=False)

        return _invoke_named_prediction(self.model, X, self.prediction_method, self.prediction_kwargs)

    def _dataset_from_prepared(self, prepared) -> ReportDataset:
        """在主进程调用 method，并在成功后构建数据集。"""
        key, label, X, y, y_dict, X_for_pred = prepared
        prediction = self._calculate_prediction(X_for_pred)
        return ReportDataset(
            name=key,
            label=label,
            X=X,
            y=y,
            prediction=prediction,
            y_dict=y_dict,
        )

    def _commit_dataset_specs(self, specs: List[Tuple[Any, ...]]) -> None:
        """并行计算一批数据集，并在全部成功后按输入顺序一次性提交。"""
        total_rows = sum(len(spec[3]) for spec in specs)
        max_columns = max((spec[3].shape[1] for spec in specs), default=1)
        data_bytes = sum(int(spec[3].memory_usage(deep=True).sum()) for spec in specs)
        worker_method = None if callable(self.prediction_method) else self.prediction_method
        tasks = [(*spec, worker_method, self.prediction_kwargs) for spec in specs]
        prepared = _execute_report_predictions(
            tasks,
            n_jobs=self.n_jobs,
            parallel_backend=self.parallel_backend,
            parallel_config=self.parallel_config,
            task_labels=[spec[1] for spec in specs],
            default_backend="loky",
            has_parallel_children=True,
            workload=ParallelWorkload(
                task_count=len(specs),
                rows=total_rows,
                columns=max_columns,
                data_bytes=data_bytes,
                cost_per_item=5.0,
                capability="process_safe",
                has_parallel_children=True,
                operation="模型报告数据集预测",
                # 输入投影、概率临时数组和返回的逐行预测；不包含模型原生内部工作区。
                working_bytes_per_task=max((int(spec[3].memory_usage(deep=True).sum()) + len(spec[3]) * 32 for spec in specs), default=0),
                result_bytes_per_task=max(
                    (int(spec[3].memory_usage(deep=True).sum()) + len(spec[3]) * 16 + sum(np.asarray(values).nbytes for values in (spec[5] or {}).values()) for spec in specs),
                    default=0,
                ),
                output_rows_per_task=max((len(spec[3]) for spec in specs), default=0),
            ),
        )
        results = [self._dataset_from_prepared(item) for item in prepared] if callable(self.prediction_method) else prepared
        self._datasets = {dataset.name: dataset for dataset in results}
        self._datasets_info = {dataset.name: dataset.label for dataset in results}

    def _resolve_target_name(self, target) -> str:
        """解析报告展示名；阈值式标签使用字段@阈值，逾期配置通过独立参数传入。"""
        from ._model_protocol import display_label

        if self._is_overdue_cfg():
            columns, thresholds = self._overdue_dpds()
            if len(columns) == len(thresholds) == 1:
                return f"{columns[0]}@{thresholds[0]}"
        name = target if isinstance(target, str) else (next(iter(target)) if isinstance(target, dict) and target else getattr(target, "name", None) or "target")
        return name if self.task_type_ == "regression" else display_label(name)

    def _binary_report_target(self, X, target):
        """把已指定正类的模型原生标签转为 0/1，同时保留缺失值及灰样本。"""
        model = self._report_model
        positive = getattr(model, "positive_class_", None)
        classes = getattr(model, "classes_", None)
        if positive is None or classes is None or (positive == 1 and set(classes) == {0, 1}):
            return target
        if isinstance(target, str) and target in X:
            target = X[target]
        if not isinstance(target, (pd.Series, list, np.ndarray)) or np.ndim(target) != 1:
            return target
        values = pd.Series(target)
        encoded = values.eq(positive).fillna(False).astype(float)
        encoded = encoded.where(values.isin(classes), -1.0).mask(values.isna())
        return encoded if isinstance(target, pd.Series) else encoded.to_numpy()

    def _build_y(self, X: pd.DataFrame, target_cfg, *, dataset_name=None):
        """在本数据集上解析标签；显式多标签默认使用首标签作单标签视图。"""
        if self.task_type_ == "regression":
            from ._regression_model import target_values

            return target_values(X, target_cfg, self._target_name, self.handle_missing_target), None
        if target_cfg is None and self.overdue is None:
            target_cfg = next((name for name in ("target", "label", "y", "flag", "overdue") if name in X), None)
        if self.overdue is None:
            target_cfg = self._binary_report_target(X, target_cfg)
        frame, targets = bind_targets(
            X,
            target_cfg,
            self.overdue,
            self.dpds,
            self.del_grey,
            self.overdue_operator,
            dataset_name=dataset_name,
            handle_missing_target=self.handle_missing_target,
        )
        from ._model_protocol import display_label

        values = {}
        for definition in targets.labels:
            name = f"{definition.overdue}@{definition.dpd}" if definition.overdue is not None else display_label(definition.name)
            if name in values:
                raise ValidationError(f"标签展示名重复: {name}，请为不同标签指定不同名称")
            values[name] = frame[definition.column]
            self._label_aliases[definition.name] = name
            if definition.overdue is not None:
                self._label_aliases[overdue_label(definition.overdue, definition.dpd, self.overdue_operator, style="plain")] = name
        y_dict = {name: value.to_numpy(dtype=float) for name, value in values.items()}
        if targets.mode == "overdue" and len(targets) > 1:
            indicators = pd.DataFrame(y_dict, index=X.index)
            y = indicators.eq(1).any(axis=1).astype(float).where(indicators.notna().any(axis=1))
        else:
            y = next(iter(values.values())).copy()
        y.name = self._target_name
        return y, y_dict if len(targets) > 1 or targets.explicit_multi else None

    def _normalize_datasets(
        self,
        datasets=None,
        X_train=None,
        y_train=None,
        X_test=None,
        y_test=None,
        X_oot=None,
        y_oot=None,
    ) -> Dict[str, Tuple[Any, Any]]:
        """将各种传入形式统一规整为 ``{数据集名称: (X, y)}`` 的 dict 结构.

        命名规则：

        - datasets 为 dict：直接以 key 作为数据集名称；
          value 支持 ``DataFrame`` （y 为 None，自动构建标签）或 ``(X, y)`` 元组

        - datasets 为 list/tuple：依次命名为 数据集1、数据集2、...、数据集N

        - X_train/X_test/X_oot 参数：依次命名为 训练集、测试集、跨时间验证集；
          y 为 None 时从 X 中通过 target / overdue+dpds 自动构建标签
        """
        normalized: Dict[str, Tuple[Any, Any]] = {}

        if datasets is not None:
            from ..core.models._contracts import evaluation_set_entries

            for name, value in evaluation_set_entries(datasets, parameter="datasets"):
                if isinstance(value, (tuple, list)):
                    if len(value) != 2:
                        raise ValueError(f"报告数据集 {name!r} 必须为 (X, y) 或 DataFrame")
                    normalized[str(name)] = (value[0], value[1])
                else:
                    normalized[str(name)] = (value, None)
            return normalized

        if X_train is not None:
            normalized["训练集"] = (X_train, y_train)
        if X_test is not None:
            normalized["测试集"] = (X_test, y_test)
        if X_oot is not None:
            normalized["跨时间验证集"] = (X_oot, y_oot)
        if not normalized:
            raise ValueError("未提供任何数据集，请通过 datasets 或 X_train/y_train 等参数传入数据")
        return normalized

    def _init_from_normalized(self, normalized: Dict[str, Tuple[Any, Any]]):
        """基于统一的 ``{数据集名称: (X, y)}`` 结构构建各数据集.

        标签解析规则（y 优先，其次 target，最后 overdue+dpds）：

        - y 不为 None（sklearn 风格）：直接使用传入的 y

        - y 为 None（scorecardpipeline 风格）：从 X 中通过 target 列名提取，
          或通过 overdue+dpds 组合构建标签
        """
        specs: List[Tuple[Any, ...]] = []
        candidate_labels: List[str] = []
        for name, (X_raw, y_raw) in normalized.items():
            self._dataset_target_sources[name] = "explicit_y" if y_raw is not None else "overdue" if self._is_overdue_cfg() else "target"
            X_df = _ensure_dataframe(X_raw, features=self._feature_names)
            if y_raw is None:
                y_s, y_dict = self._build_y(X_df, self._target_cfg, dataset_name=name)
                if self.task_type_ != "regression" and not y_dict and y_s.notna().all():
                    y_s = y_s.astype(int)
            else:
                if self.task_type_ == "regression":
                    from ._regression_model import target_values

                    y_s = target_values(X_df, y_raw, self._target_name, self.handle_missing_target)
                else:
                    frame, targets = bind_targets(
                        X_df,
                        target=self._binary_report_target(X_df, np.asarray(y_raw)),
                        del_grey=self.del_grey,
                        handle_missing_target=self.handle_missing_target,
                        dataset_name=name,
                    )
                    y_s = frame[targets.columns[0]].rename(self._target_name)
                y_dict = None
            if y_dict and not candidate_labels:
                candidate_labels = list(y_dict)
            specs.append((self.model, name, name, X_df, y_s, y_dict, self._feature_names))

        self._commit_dataset_specs(specs)
        self._label_names = candidate_labels

    # ---------- 数据集管理 ----------

    def _add_dataset(
        self,
        key: str,
        label: str,
        X: pd.DataFrame,
        y: pd.Series,
        y_dict: Optional[Dict[str, np.ndarray]] = None,
    ):
        spec = (self.model, key, label, X, y, y_dict, self._feature_names)
        worker_method = None if callable(self.prediction_method) else self.prediction_method
        prepared = _execute_report_predictions(
            [(*spec, worker_method, self.prediction_kwargs)],
            n_jobs=self.n_jobs,
            parallel_backend=self.parallel_backend,
            parallel_config=self.parallel_config,
            task_labels=[key],
            default_backend="loky",
            has_parallel_children=True,
            workload=ParallelWorkload(
                task_count=1,
                rows=len(X),
                columns=X.shape[1],
                data_bytes=int(X.memory_usage(deep=True).sum()),
                cost_per_item=5.0,
                capability="process_safe",
                has_parallel_children=True,
                operation="模型报告新增数据集预测",
                working_bytes_per_task=int(X.memory_usage(deep=True).sum()) + len(X) * 32,
                result_bytes_per_task=int(X.memory_usage(deep=True).sum()) + len(X) * 16 + sum(np.asarray(values).nbytes for values in (y_dict or {}).values()),
                output_rows_per_task=len(X),
            ),
        )[0]
        dataset = self._dataset_from_prepared(prepared) if callable(self.prediction_method) else prepared
        # worker 成功后才提交；已有数据集与缓存不会被失败任务破坏。
        self._datasets[key] = dataset
        self._datasets_info[key] = label
        self._invalidate_caches()

    @analysis_inputs("X", roles=())
    @report_model_current
    def add_dataset(self, key: str, label: str, X, y=None, features: Optional[List[str]] = None):
        """添加额外数据集（如 OOT）用于报告.

        :param key: 数据集标识
        :type key: str
        :param label: 数据集标签
        :type label: str
        :param X: DataFrame（含目标列时 y 可为 None，自动构建标签）
        :param y: 默认值为 ``None`` 。标签列，None 时从 X 中通过 target / overdue+dpds 自动构建
        :param features: 默认值为 ``None`` 。特征名列表
        :type features: Optional[List[str]]
        """
        X = _ensure_dataframe(X, features=_normalize_feature_names(features) or self.feature_names)
        source = "explicit_y" if y is not None else "overdue" if self._is_overdue_cfg() else "target"
        # y=None 时从 X 中通过 overdue+dpds 自动构建标签（scorecardpipeline 风格）
        if y is None:
            y, y_dict = self._build_y(X, self._target_cfg, dataset_name=key)
            if self.task_type_ != "regression" and not y_dict and y.notna().all():
                y = y.astype(int)
        else:
            y_dict = None
            if self.task_type_ == "regression":
                from ._regression_model import target_values

                y = target_values(X, y, self._target_name, self.handle_missing_target)
            else:
                frame, targets = bind_targets(
                    X,
                    target=self._binary_report_target(X, np.asarray(y)),
                    del_grey=self.del_grey,
                    handle_missing_target=self.handle_missing_target,
                    dataset_name=key,
                )
                y = frame[targets.columns[0]]
        y = _ensure_series(y, name=self._target_name)
        self._add_dataset(key, label, X, y, y_dict)
        self._dataset_target_sources[key] = source
        if y_dict and not self._label_names:
            self._label_names = list(y_dict)

    def _is_multi_label(self) -> bool:
        """是否多标签模式."""
        return bool(self._label_names)

    def _get_y(self, dataset_key: str, label: Optional[str] = None) -> np.ndarray:
        """获取指定数据集的 y 数组.

        :param dataset_key: 数据集标识
        :param label: 标签名，None 时返回 combined y
        """
        ds = self._datasets[dataset_key]
        if label is not None:
            label = getattr(self, "_label_aliases", {}).get(label, label)
            if label not in self._label_names:
                raise ValueError(f"数据集 '{dataset_key}' 不存在标签 '{label}'")
            if ds.y_dict is None:
                return ds.y.to_numpy()  # 显式提供的外部 y 保持优先。
            if label not in ds.y_dict:
                raise ValueError(f"数据集 '{dataset_key}' 不存在标签 '{label}'")
            return ds.y_dict[label]
        return ds.y.to_numpy()

    def _primary_dataset_view(self, key):
        """默认标签的监督统计视图；标签、评分和辅助字段同步剔灰。"""
        ds = self._datasets[key]
        valid = np.isfinite(np.asarray(ds.y, dtype=float))
        if valid.all() and ds.X.index.is_unique:
            return ds
        return ReportDataset(
            name=ds.name,
            label=ds.label,
            X=ds.X.iloc[valid].reset_index(drop=True),
            y=pd.Series(np.asarray(ds.y)[valid], name=ds.y.name),
            prediction=np.asarray(ds.prediction)[valid],
            y_dict={name: np.asarray(values)[valid] for name, values in ds.y_dict.items()} if ds.y_dict else None,
        )

    def _get_valid_target_arrays(
        self,
        dataset_key: str,
        label: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """返回同步剔除无效目标值后的标签与预测数组."""
        y_arr = np.asarray(self._get_y(dataset_key, label), dtype=float)
        prediction = np.asarray(self._datasets[dataset_key].y_proba)
        valid = self._get_target_valid_mask(dataset_key, label)
        return y_arr[valid], prediction[valid]

    def _get_target_valid_mask(self, dataset_key: str, label: Optional[str] = None) -> np.ndarray:
        """返回指定数据集和标签的有效样本掩码."""
        return np.isfinite(np.asarray(self._get_y(dataset_key, label), dtype=float))

    @property
    def _train_key(self) -> str:
        """训练集对应的内部 key：优先 ``'train'`` ，否则回退到第一个数据集."""
        if "train" in self._datasets:
            return "train"
        return next(iter(self._datasets))

    @property
    def _test_key(self) -> Optional[str]:
        """测试集对应的内部 key：优先 ``'test'`` ，否则回退到第二个数据集（不存在时为 None）."""
        if "test" in self._datasets:
            return "test"
        keys = [k for k in self._datasets if k != self._train_key]
        return keys[0] if keys else None

    def _resolve_dataset_key(self, dataset: str) -> str:
        """解析数据集标识，支持 ``'train'`` / ``'test'`` 在缺省时回退到第一 / 第二个数据集."""
        if dataset in self._datasets:
            return dataset
        if dataset == "train":
            return self._train_key
        if dataset == "test":
            test_key = self._test_key
            if test_key is not None:
                return test_key
        raise KeyError(f"数据集 '{dataset}' 不存在，可用数据集: {list(self._datasets)}")

    def _is_overdue_cfg(self) -> bool:
        """是否为独立 overdue+dpds 模式。"""
        return self.overdue is not None

    def _overdue_dpds(self):
        """读取独立逾期参数，不解释 target 字典。"""
        columns = [self.overdue] if isinstance(self.overdue, str) else list(self.overdue or [])
        return columns, normalize_dpd_values(self.dpds) if self.dpds is not None else []

    def _overdue_label_map(self, separator: str = "@") -> Dict[str, str]:
        """返回内部标签到报告展示标签的映射。"""
        if not self._is_overdue_cfg():
            return {name: name for name in self._label_names}
        overdue_cols, dpds_vals = self._overdue_dpds()
        display = [f"{col}@{dpd}" for col in overdue_cols for dpd in dpds_vals]
        return dict(zip(self._label_names, display))

    def _normalize_overdue_bin_columns(self, table: pd.DataFrame) -> pd.DataFrame:
        """将 ``feature_bin_stats`` 的原生逾期标签统一为报告标签。"""
        if not isinstance(table.columns, pd.MultiIndex):
            return table
        overdue_cols, dpds_vals = self._overdue_dpds()
        native_labels = [overdue_label(col, dpd, self.overdue_operator) for col in overdue_cols for dpd in dpds_vals]
        rename_map = dict(zip(native_labels, self._label_names))
        renamed = table.copy()
        renamed.columns = pd.MultiIndex.from_tuples(
            [(rename_map.get(col[0], col[0]), *col[1:]) for col in table.columns],
            names=table.columns.names,
        )
        return renamed

    # ---------- 1. 模型性能指标 ----------

    @report_model_current
    def get_metrics(self, label: Optional[str] = None) -> pd.DataFrame:
        """按模型任务输出核心指标；分类为 KS/AUC/PSI，回归为 MSE/RMSE/MAE/R² 与均值基准。

        :param label: 默认值为 ``None`` 。多标签模式下指定标签名，None 时使用 combined y
        :type label: Optional[str]

        **参考样例**

        >>> effects = report.get_metrics()
        >>> numeric_auc = effects.set_index('统计项').loc['AUC']
        """
        if label in self._metrics_cache:
            return self._metrics_cache[label].copy()
        self._require_report_data()

        if self.task_type_ == "regression":
            from ._regression_model import metric_table

            if label is not None:
                raise ValidationError("回归报告只支持单个连续目标")
            result = self._append_weighted_metrics(metric_table(self))
            self._metrics_cache[label] = result.copy()
            return result

        # 数据集按传入顺序展示（dict 的 key / list 顺序 / 训练集→测试集→跨时间验证集）
        ds_keys = list(self._datasets)
        labels_map = {k: self._datasets[k].label for k in ds_keys}
        tasks = [(*self._get_valid_target_arrays(key, label), self.score_direction, self._metric_weight(key, label)) for key in ds_keys]
        metric_values = parallel_execute(
            _binary_metric_worker,
            tasks,
            n_jobs=self.n_jobs,
            parallel_backend=self.parallel_backend,
            parallel_config=self.parallel_config,
            task_labels=[f"指标:{label or 'combined'}:{key}" for key in ds_keys],
            default_backend="threading",
            workload=ParallelWorkload(
                task_count=len(tasks),
                rows=max((len(task[0]) for task in tasks), default=0),
                columns=1,
                data_bytes=sum(np.asarray(task[1]).nbytes for task in tasks),
                cost_per_item=4.0,
                capability="thread_safe",
                releases_gil=True,
                operation="模型报告二分类指标",
                working_bytes_per_task=max((len(task[0]) * 64 for task in tasks), default=0),
                result_bytes_per_task=32,
                output_rows_per_task=1,
            ),
        )

        rows = [
            {"统计项": "KS", **{labels_map[k]: values[0] for k, values in zip(ds_keys, metric_values)}},
            {"统计项": "AUC", **{labels_map[k]: values[1] for k, values in zip(ds_keys, metric_values)}},
            {"统计项": "样本数", **{labels_map[k]: values[2] for k, values in zip(ds_keys, metric_values)}},
            {"统计项": "坏样本率", **{labels_map[k]: values[3] for k, values in zip(ds_keys, metric_values)}},
        ]

        # 多标签的单独标签视图保持原布局，不附加 PSI 行。
        if not (self._is_multi_label() and label) and len(ds_keys) >= 2:
            base_key = ds_keys[0]
            psi_tasks = [(self._datasets[base_key].score, self._datasets[key].score) for key in ds_keys[1:]]
            psi_values = parallel_execute(
                _psi_metric_worker,
                psi_tasks,
                n_jobs=self.n_jobs,
                parallel_backend=self.parallel_backend,
                parallel_config=self.parallel_config,
                task_labels=[f"PSI:{base_key}:{key}" for key in ds_keys[1:]],
                default_backend="threading",
                workload=ParallelWorkload(
                    task_count=len(psi_tasks),
                    rows=max((len(task[0]) + len(task[1]) for task in psi_tasks), default=0),
                    columns=1,
                    data_bytes=sum(np.asarray(task[0]).nbytes + np.asarray(task[1]).nbytes for task in psi_tasks),
                    cost_per_item=3.0,
                    capability="thread_safe",
                    releases_gil=True,
                    operation="模型报告评分PSI",
                    working_bytes_per_task=max(((len(task[0]) + len(task[1])) * 64 for task in psi_tasks), default=0),
                    result_bytes_per_task=8,
                    output_rows_per_task=1,
                ),
            )
            psi_row: Dict[str, Any] = {"统计项": "PSI", labels_map[base_key]: "\\"}
            psi_row.update({labels_map[key]: value for key, value in zip(ds_keys[1:], psi_values)})
            rows.append(psi_row)

        by_name = {row["统计项"]: row for row in rows}
        by_name.update({row["统计项"]: row for row in self._extra_metric_rows(label)})
        result = self._append_weighted_metrics(pd.DataFrame(by_name.values()), label)
        self._metrics_cache[label] = result.copy()
        return result

    # ---------- 2. 评分分箱效果表 ----------

    def _bin_table_with_available_target(self, data, parameters, y_dict):
        """单类标签复用同一数据集中可拟合标签的公共分箱，仍按自身标签统计。"""
        from .feature_analyzer import feature_bin_stats

        parameters = {**self.kwargs.get("binning_constraints", {}), **parameters}
        targets = parameters["target"]
        if parameters.get("binner") is None and y_dict and not any(values.dropna().nunique() >= 2 for values in targets.y_map(data).values()):
            available = {name: values for name, values in y_dict.items() if pd.Series(values).dropna().nunique() >= 2}
            if available:
                fitting = dict(parameters, target=available, del_grey=True, return_binner=True)
                _, binners = feature_bin_stats(data, **fitting)
                parameters = dict(parameters, binner=binners)
        return feature_bin_stats(data, **parameters)

    @report_inputs
    @report_model_current
    def get_bin_table(
        self,
        dataset: str = "train",
        method: str = "quantile",
        max_n_bins: int = 10,
        amount: Optional[str] = None,
        margins: bool = True,
        label: Optional[str] = None,
        labels: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """返回评分分箱表，并缓存同一报告调用中的确定性结果。

        :param dataset: 已登记的数据集名称；``'train'``/``'test'`` 在无同名键时分别解析到第一/第二个数据集。 默认 ``'train'``。
        :param method: 分类分箱方法；回归目前仅支持 ``'quantile'``，训练集切点复用于其他数据集。 默认 ``'quantile'``。
        :param max_n_bins: 最大分箱数，正整数。 默认 ``10``。
        :param amount: 金额列名；分类数据中存在时追加金额指标，回归分箱仍使用件数口径。 默认 ``None``。
        :param margins: 是否追加合计行。 默认 ``True``。
        :param label: 指定单个分类目标名称；None 使用默认标签，回归不接受指定标签。
        :param labels: 多个分类目标名，优先于 label，按 long_format 指定的布局展示；回归不支持多标签。 默认 ``None``。
        :return: 评分或连续预测值的分箱统计 DataFrame，分类结果在同次报告中缓存。
        """
        if self.task_type_ == "regression":
            from ._regression_model import bin_table

            return bin_table(self, dataset, method, max_n_bins, margins, amount=amount, label=label, labels=labels)
        cache_key = (dataset, method, max_n_bins, amount, margins, label, tuple(labels or ()))
        if self.long_format and labels is not None:
            cache_key += ("long",)
        cached = self._bin_table_cache.get(cache_key)
        if cached is not None:
            return cached.copy()
        result = self._compute_bin_table(
            dataset=dataset,
            method=method,
            max_n_bins=max_n_bins,
            amount=amount,
            margins=margins,
            label=label,
            labels=labels,
        )
        self._bin_table_cache[cache_key] = result.copy()
        return result

    def _compute_bin_table(
        self,
        dataset: str = "train",
        method: str = "quantile",
        max_n_bins: int = 10,
        amount: Optional[str] = None,
        margins: bool = True,
        label: Optional[str] = None,
        labels: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """使用 feature_bin_stats 生成评分分箱效果表。

        :param label: 多标签模式下指定单个标签名
        :param labels: 多标签合并模式，传入标签名列表，按 long_format 选择宽表或长表
        """

        dataset = self._resolve_dataset_key(dataset)
        ds = self._datasets[dataset]
        score_col = "__score__"
        from ._binning_reference import reference_binner

        df = ds.X[[amount]].copy() if amount is not None else pd.DataFrame(index=ds.X.index)
        amount_column = amount
        if amount == score_col:
            amount_column = "__report_amount__"
            df = df.rename(columns={amount: amount_column})
        df[score_col] = ds.score

        score_return_cols = [
            "样本总数",
            "好样本数",
            "坏样本数",
            "样本占比",
            "好样本占比",
            "坏样本占比",
            "坏样本率",
            "LIFT值",
            "累积LIFT值",
            "坏账改善",
            "累积坏账改善",
            "分档KS值",
        ]

        chosen = labels if labels is not None else [label]
        explicit = {name: self._get_y(dataset, name) for name in chosen} if labels is not None else self._get_y(dataset, label)
        df, targets = bind_targets(df, target=explicit, del_grey=True)
        targets = replace(targets, del_grey=self.del_grey, handle_missing_target=self.handle_missing_target)

        kw = dict(
            feature=score_col,
            target=targets,
            method=method,
            desc="模型评分",
            max_n_bins=max_n_bins,
            missing_separate=True,
            long_format=self.long_format and labels is not None,
            margins=margins,
            return_cols=score_return_cols,
            binner=reference_binner(self, score_col, method, max_n_bins, label, labels, is_score=True),
            n_jobs=self.n_jobs,
            parallel_backend=self.parallel_backend,
            parallel_config=self.parallel_config,
        )
        if amount is not None:
            kw["amount"] = amount_column

        table = self._bin_table_with_available_target(df, kw, ds.y_dict)
        if isinstance(table, tuple):
            table = table[0]
        return _drop_bin_meta_cols(table)

    # ---------- 3. 特征重要性 ----------

    def _report_shap_output(self):
        from ._model_protocol import is_score_transformer

        if self.task_type_ == "regression":
            return "prediction"
        if self.prediction_method in ("predict_proba", "predict_prob"):
            return "probability"
        if self.prediction_method == "predict_score" or (self.prediction_method in ("predict", "transform") and is_score_transformer(self.model)):
            return "score"
        if self.prediction_method == "decision_function":
            return "raw"
        return "prediction"

    def _configure_importance_fallback(self, requested):
        """只确定是否启用全局解释，首次读取重要性时才计算 SHAP。"""
        requested = requested or {}
        self._auto_shap = False
        if "enabled" in requested or not self.feature_names or not self._supports_tabular_shap:
            return
        if self._get_raw_feature_importance().notna().all():
            return
        self._auto_shap = True
        self.explain_config.update(
            enabled=True,
            scope="importance",
            model_output=requested.get("model_output", self._report_shap_output()),
            max_samples=requested.get("max_samples", 32),
            max_background=requested.get("max_background", 16),
        )
        if self.task_type_ == "regression" and self.explain_config["model_output"] != "prediction":
            raise ValidationError("回归 SHAP 使用 model_output='prediction'")

    def _native_importance_vectors(self, candidate, fields, names):
        """依次尝试模型的原生接口，只返回按报告字段对齐的绝对值。"""
        for attribute in ("get_feature_importances", "feature_importances_", "coef_"):
            try:
                values = getattr(candidate, attribute, None)
                if attribute == "get_feature_importances" and callable(values):
                    values = values()
                if values is None:
                    continue
                if isinstance(values, dict):
                    values = pd.Series(values)
                if attribute == "coef_":
                    if hasattr(values, "toarray"):
                        values = values.toarray()
                    values = np.abs(np.asarray(values, dtype=float))
                    if values.ndim > 1:
                        values = values.mean(axis=0)
                if isinstance(values, pd.Series) and not isinstance(values.index, pd.RangeIndex):
                    series = pd.to_numeric(values, errors="coerce")
                else:
                    array = pd.to_numeric(np.asarray(values).reshape(-1), errors="coerce")
                    if len(array) != len(fields):
                        continue
                    series = pd.Series(array, index=fields)
                if names and set(series.index) == set(names):
                    series = series.rename(index=names)
                if series.index.is_unique:
                    yield series.reindex(self.feature_names).astype(float).abs().replace([np.inf, -np.inf], np.nan)
            except (AttributeError, NotImplementedError):
                continue
            except Exception as exc:
                self._report_warning("读取模型重要性失败 [模型=%s, 接口=%s]: %s", type(candidate).__name__, attribute, exc, json_section="特征重要性")

    def _get_raw_feature_importance(self) -> pd.Series:
        """按模型能力提取原始绝对重要性，并与最终入模字段对齐。"""
        if self._raw_importance_cache is not None:
            return self._raw_importance_cache.copy()

        from ..core.models.classical.sklearn_models import SklearnRiskModel

        pending = [(self.model, _fitted_feature_names(self.model) or self.feature_names, {})]
        resolved = pd.Series(index=self.feature_names, dtype=float, name="原生特征重要性")
        seen = set()
        while pending:
            candidate, fields, names = pending.pop(0)
            if candidate is None or id(candidate) in seen:
                continue
            seen.add(id(candidate))
            fields = _fitted_feature_names(candidate) or fields
            pending.extend((getattr(candidate, name, None), fields, names) for name in ("model_", "_model", "model", "lr_model_", "lr_model", "base_model"))
            steps = getattr(candidate, "steps", None)
            if isinstance(steps, (tuple, list)) and steps and isinstance(steps[-1], (tuple, list)) and len(steps[-1]) == 2:
                output_fields = fields
                if len(steps) > 1:
                    try:
                        output_fields = list(candidate[:-1].get_feature_names_out(fields))
                    except (AttributeError, NotImplementedError, TypeError, ValueError):
                        output_fields = []  # 未知预处理映射下，估计器系数不能按位置当作原始字段的重要性。
                pending.append((steps[-1][1], output_fields, _numeric_pipeline_names(steps, fields)))
            if getattr(candidate, "_supports_native_feature_importance", None) is False:
                continue
            if isinstance(candidate, SklearnRiskModel) and not any(hasattr(candidate._model, attr) for attr in ("feature_importances_", "coef_")):
                continue  # 如 RBF SVM，原生没有逐字段重要性。
            for aligned in self._native_importance_vectors(candidate, fields, names):
                if aligned.notna().all():
                    resolved = aligned.rename("原生特征重要性")
                    self._raw_importance_cache = resolved.copy()
                    return resolved
                if aligned.count() > resolved.count():
                    resolved = aligned.rename("原生特征重要性")
        if not resolved.notna().any():
            self._report_not_applicable("原生特征重要性", "当前模型没有可对齐的原生逐字段重要性")
        self._raw_importance_cache = resolved.copy()
        return resolved

    def _feature_importance_values(self, *, compute_shap=True):
        """返回可对齐的原生重要性，或同一输出尺度上的平均绝对 SHAP 值。"""
        native = self._get_raw_feature_importance()
        if native.notna().all() or not self.explain_config["enabled"]:
            return native
        explanation = self._model_explanation_cache
        if not explanation and compute_shap:
            explanation = self.get_model_explanation()
        if explanation and "全局解释" in explanation:
            return explanation["全局解释"].set_index("特征")["平均绝对SHAP值"].reindex(native.index)
        return native

    def _ranked_features(self):
        """其他章节可复用已取得的重要性排序，独立统计无需触发 SHAP。"""
        if self._importance_cache is not None and len(self._importance_cache) == len(self.feature_names):
            return self._importance_cache.index.tolist()
        values = self._feature_importance_values(compute_shap=False)
        return values.sort_values(ascending=False, kind="stable").index.tolist()

    def _get_model_input_table(self, feature_map: Optional[Dict[str, str]] = None, *, compute_shap=True) -> pd.DataFrame:
        """构造入参字段、重要性占比及累计贡献表。"""
        importance = self._feature_importance_values(compute_shap=compute_shap)
        table = pd.DataFrame(
            {
                "入参字段": self.feature_names,
                "特征重要性": importance.reindex(self.feature_names).to_numpy(dtype=float),
            }
        )
        if table["特征重要性"].notna().any():
            table = table.sort_values("特征重要性", ascending=False, kind="mergesort").reset_index(drop=True)
            total_importance = float(table["特征重要性"].sum())
            if total_importance > 0:
                table["特征重要性%"] = table["特征重要性"] / total_importance
                table["累积特征重要性%"] = table["特征重要性%"].cumsum()
            else:
                table["特征重要性%"] = np.nan
                table["累积特征重要性%"] = np.nan
        else:
            table["特征重要性%"] = np.nan
            table["累积特征重要性%"] = np.nan

        table.insert(0, "序号", np.arange(1, len(table) + 1))
        if feature_map:
            table.insert(2, "字段名称", table["入参字段"].map(feature_map).fillna(""))
        if importance.name == "平均绝对SHAP值":
            table["重要性来源"] = importance.name
        return table

    @staticmethod
    def _validate_feature_contribution_label_limit(value: Optional[int]) -> Optional[int]:
        """校验贡献图显示标签的最大特征数。"""
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError("feature_contribution_label_max_features 必须是非负整数或 None")
        return int(value)

    def _save_feature_contribution(self, table, path, label_max_features):
        """用入模特征表的同一排序和分母导出贡献占比柱及累积曲线。"""
        from ..core.viz.utils import save_figure

        figure = self._create_feature_contribution_figure(table.dropna(subset=["特征重要性%"]), label_max_features)
        try:
            save_figure(figure, path)
        finally:
            _safe_close_plot_result(figure)

    def _create_feature_contribution_figure(
        self,
        table: pd.DataFrame,
        label_max_features: Optional[int] = 10,
    ):
        """绘制序号维度的单字段贡献柱和累计贡献折线。"""
        from matplotlib.ticker import PercentFormatter

        from ..core.viz.utils import (
            BAD_RATE_COLOR,
            DEFAULT_COLORS,
            _create_subplots,
            _layout_top_center_legend,
            setup_axis_style,
        )

        figure, primary = _create_subplots(figsize=(10, 5))
        secondary = primary.twinx()
        axis_theme = DEFAULT_COLORS[0]
        sequence = table["序号"].to_numpy(dtype=int)
        importance_ratio = table["特征重要性%"].to_numpy(dtype=float)
        cumulative_ratio = table["累积特征重要性%"].to_numpy(dtype=float)
        label_max_features = self._validate_feature_contribution_label_limit(label_max_features)
        show_labels = label_max_features is None or len(table) <= label_max_features

        secondary.bar(
            sequence,
            importance_ratio,
            width=0.66,
            color=axis_theme,
            edgecolor="white",
            linewidth=0.8,
            alpha=0.92,
            hatch="/",
            label="特征重要性%",
        )
        # 超过横轴标签容量后保留全部累计值，仅连接折线，避免密集圆点遮挡走势。
        show_markers = len(sequence) <= 20
        primary.plot(
            sequence,
            cumulative_ratio,
            color=BAD_RATE_COLOR,
            linestyle=(0, (4, 3)) if show_markers else "-",
            marker="o" if show_markers else "None",
            markerfacecolor="white",
            markeredgecolor=BAD_RATE_COLOR,
            markeredgewidth=1.0,
            markersize=3.5,
            linewidth=2.1,
            clip_on=False,
            label="累积特征重要性%",
        )
        primary.set(
            xlabel="序号",
            ylabel="累积特征重要性%",
            xticks=sequence[np.linspace(0, len(sequence) - 1, min(len(sequence), 20), dtype=int)],
            ylim=(0, 1),
        )
        secondary.set_ylabel("特征重要性%")
        # 宽表的单项占比通常远小于累计值。右轴按 5 个百分点向上取整并留出柱顶空间。
        peak = importance_ratio.max(initial=0)
        bar_limit = np.ceil(peak * 1.2 * 20) / 20 if 0 < peak < 0.25 and not show_labels else 1
        secondary.set_ylim(0, bar_limit)
        primary.set_zorder(secondary.get_zorder() + 1)
        primary.patch.set_visible(False)
        primary.yaxis.set_major_formatter(PercentFormatter(1, decimals=0, is_latex=True))
        secondary.yaxis.set_major_formatter(PercentFormatter(1, decimals=0, is_latex=True))
        if show_labels:
            for item, ratio in zip(sequence, cumulative_ratio):
                label_y = ratio - 0.035 if ratio >= 0.95 else ratio + 0.025
                primary.text(
                    item,
                    label_y,
                    f"{ratio:.2%}",
                    ha="center",
                    va="top" if ratio >= 0.95 else "bottom",
                    color=BAD_RATE_COLOR,
                    fontsize=10,
                    fontweight="semibold",
                    bbox={
                        "boxstyle": "round,pad=0.18",
                        "facecolor": "white",
                        "edgecolor": BAD_RATE_COLOR,
                        "linewidth": 0.6,
                        "alpha": 0.92,
                    },
                )
            for item, ratio in zip(sequence[1:], importance_ratio[1:]):
                secondary.text(
                    item,
                    ratio + 0.018,
                    f"{ratio:.2%}",
                    ha="center",
                    va="bottom",
                    color=axis_theme,
                    fontsize=10,
                    fontweight="semibold",
                    bbox={
                        "boxstyle": "round,pad=0.18",
                        "facecolor": "white",
                        "edgecolor": axis_theme,
                        "linewidth": 0.6,
                        "alpha": 0.92,
                    },
                )
        setup_axis_style(primary, [axis_theme], hide_top_right=False)
        setup_axis_style(secondary, [axis_theme], hide_top_right=False)
        primary.spines["top"].set_visible(False)
        secondary.spines["top"].set_visible(False)
        primary.tick_params(axis="both", colors=axis_theme)
        secondary.tick_params(axis="both", colors=axis_theme)
        primary.grid(False)
        secondary.grid(False)
        title_artist = figure.suptitle("入模特征贡献", fontsize=14, fontweight="bold")
        handles1, labels1 = primary.get_legend_handles_labels()
        handles2, labels2 = secondary.get_legend_handles_labels()
        legend = figure.legend(
            handles2 + handles1,
            labels2 + labels1,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.90),
            ncol=2,
            frameon=False,
        )
        figure.tight_layout()
        _layout_top_center_legend(
            figure,
            legend,
            title=title_artist,
            axes=[primary, secondary],
        )
        return figure

    def _feature_metrics(self, features):
        """逐字段统计只由本标签的样本与字段决定，不包含模型贡献值。"""
        train_ds = self._primary_dataset_view(self._train_key)
        test_key = self._test_key
        y_arr = train_ds.y.to_numpy()
        metric_tasks = []
        for feat in features:
            train_values = train_ds.X[feat] if feat in train_ds.X.columns else pd.Series(dtype=float)
            test_values = self._datasets[test_key].X[feat] if test_key is not None and feat in self._datasets[test_key].X.columns else None
            metric_tasks.append((y_arr, train_values, test_values, self.kwargs.get("feature_psi_params", {})))
        metric_values = parallel_execute(
            _feature_metric_worker,
            metric_tasks,
            n_jobs=self.n_jobs,
            parallel_backend=self.parallel_backend,
            parallel_config=self.parallel_config,
            task_labels=[f"特征指标:{feat}" for feat in features],
            default_backend="threading",
            workload=ParallelWorkload(
                task_count=len(metric_tasks),
                rows=len(train_ds.X),
                columns=len(metric_tasks),
                data_bytes=int(train_ds.X.memory_usage(deep=True).sum()),
                cost_per_item=6.0,
                capability="thread_safe",
                releases_gil=True,
                operation="模型报告字段IV KS PSI",
                working_bytes_per_task=max(
                    (int(task[1].memory_usage(deep=True)) * 2 + (len(task[0]) + (len(task[2]) if task[2] is not None else 0)) * 64 for task in metric_tasks),
                    default=0,
                ),
                result_bytes_per_task=24,
                output_rows_per_task=1,
            ),
        )
        return pd.DataFrame(metric_values, columns=["IV", "KS", "PSI"], index=features)

    @report_model_current
    def get_feature_importance(self, top_n: Optional[int] = None) -> pd.DataFrame:
        """返回模型特征重要性及适用的统计指标。

        :param top_n: 保留重要性最高的前 N 个特征；None 返回全部。 默认 ``None``。
        :return: 以特征名为索引的表；分类包括特征重要性、IV、KS、PSI，回归仅包含特征重要性。缺少原生重要性时按平均绝对 SHAP 值归一化。
        """
        if self.task_type_ == "regression":
            importances = self._feature_importance_values().dropna()
            total = importances.abs().sum()
            values = importances.abs() / total if total else importances
            table = values.rename("特征重要性").sort_values(ascending=False, kind="stable").to_frame()
            table.attrs["重要性来源"] = importances.name
            return table if top_n is None else table.head(top_n)
        if self._importance_cache is None:
            importances = self._feature_importance_values().dropna()
            if importances.empty:
                self._importance_cache = pd.DataFrame(columns=["特征重要性", "IV", "KS", "PSI"])
            else:
                importances = importances.reindex([f for f in importances.index if f in self.feature_names])
                total = importances.abs().sum()
                importance_df = pd.DataFrame(index=importances.index)
                importance_df["特征重要性"] = importances.abs().values / total if total else importances.values

                shared = getattr(self, "_comparison_features", None)
                metrics = shared.get("metrics") if shared is not None else None
                if metrics is None or not importance_df.index.isin(metrics.index).all():
                    metrics = self._feature_metrics(importance_df.index)
                    if shared is not None:
                        shared["metrics"] = metrics
                importance_df = importance_df.join(metrics, how="left")
                importance_df.attrs["重要性来源"] = importances.name
                self._importance_cache = importance_df.sort_values("特征重要性", ascending=False, kind="stable")

        df = self._importance_cache.copy()
        if top_n is not None:
            df = df.head(top_n)
        return df

    @property
    def _report_model(self):
        """元信息读取最终估计器，预测始终经过完整 Pipeline。"""
        model = self.model
        from ._model_protocol import final_estimator

        model = final_estimator(model)
        return getattr(model, "report_estimator_", model)

    def _is_scorecard_model(self) -> bool:
        """按评分卡能力识别 hscredit、toad 与 scorecardpipeline 对象。"""
        model_name = type(self._report_model).__name__.lower()
        has_points = callable(getattr(self._report_model, "scorecard_points", None))
        has_rules = isinstance(getattr(self._report_model, "rules", None), dict) or isinstance(getattr(self._report_model, "rules_", None), dict)
        has_export = callable(getattr(self._report_model, "export", None))
        probability_card = hasattr(self._report_model, "transformer_") and callable(getattr(self._report_model, "score_formula", None))
        return "scorecard" in model_name and (has_points or (has_rules and has_export) or probability_card)

    def _scorecard_lr_model(self):
        """解析三类评分卡实际持有的逻辑回归模型。"""
        for attribute in ("lr_model_", "lr_model", "pretrain_lr", "model_", "model"):
            candidate = getattr(self._report_model, attribute, None)
            if candidate is not None and candidate is not self._report_model:
                from ._model_protocol import final_estimator

                return final_estimator(candidate)
        return None

    @staticmethod
    def _mapping_table(mapping: Dict[str, Any], key_name: str = "配置项", value_name: str = "配置值") -> pd.DataFrame:
        """把有序配置映射转为 Excel 友好的两列表。"""
        return pd.DataFrame([{key_name: key, value_name: value} for key, value in mapping.items()])

    def _get_score_conversion_sections(self) -> Optional[Dict[str, pd.DataFrame]]:
        """返回普通模型已拟合概率评分转换器的选型、参数与公式。"""
        from ._model_protocol import is_score_transformer

        direct = is_score_transformer(self.model) and self.prediction_method in ("transform", "predict")
        if (self.prediction_method != "predict_score" and not direct) or self._is_scorecard_model():
            return None

        owner = getattr(self._report_model, "scorecard_", None)
        if owner is None and hasattr(self._report_model, "transformer_"):
            owner = self._report_model
        converter = self._report_model if direct else getattr(self._report_model, "score_transformer_", None)
        if converter is None and owner is not None:
            converter = getattr(owner, "transformer_", None)
        if converter is None:
            return None

        actual_converter = getattr(converter, "transformer_", converter)
        is_fitted = any(bool(getattr(candidate, "_is_fitted", False)) for candidate in (owner, converter, actual_converter) if candidate is not None)
        if not is_fitted:
            return None

        selection = {
            "报告推理方法": self.prediction_method if isinstance(self.prediction_method, str) else "自定义函数",
            "转换入口": type(converter).__name__,
            "转换方法": getattr(converter, "method", getattr(owner, "method", None)),
            "实际转换器": type(actual_converter).__name__,
        }

        params: Dict[str, Any] = {}
        if owner is not None and callable(getattr(owner, "get_params_info", None)):
            try:
                params.update(owner.get_params_info())
            except Exception:
                pass
        for name in (
            "method",
            "direction_",
            "direction",
            "lower",
            "upper",
            "decimal",
            "clip",
            "base_odds",
            "base_score",
            "pdo",
            "rate",
            "A_",
            "B_",
            "n_quantiles",
            "lmbda_",
            "shift",
            "z_min_",
            "z_max_",
        ):
            for candidate in (converter, actual_converter):
                if hasattr(candidate, name):
                    params.setdefault(name, getattr(candidate, name))
                    break

        formula: Dict[str, Any] = {}
        for candidate in (owner, converter, actual_converter):
            if candidate is None or not callable(getattr(candidate, "score_formula", None)):
                continue
            try:
                parameters = inspect.signature(candidate.score_formula).parameters
                result = candidate.score_formula(decimal=15) if "decimal" in parameters else candidate.score_formula()
                formula = result if isinstance(result, dict) else {"公式": str(result)}
                break
            except Exception:
                continue

        if formula:
            formula.setdefault("输入概率", "P 为原始模型预测的坏样本概率（类别1）")
            if direct and self.prediction_method == "transform":
                formula["推理输出"] = "直接使用 transform 输出；不额外执行 predict 的截断和四舍五入"
            elif (direct and self.prediction_method == "predict") or self.prediction_method == "predict_score":
                formula["推理输出"] = "按转换器 clip/lower/upper 配置截断，再按 decimal 四舍五入"
            else:
                formula["推理输出"] = "使用指定推理方法的返回值"

        return {
            "selection": self._mapping_table(selection),
            "params": self._mapping_table(params),
            "formula": self._mapping_table(formula, key_name="公式项", value_name="公式内容"),
            "knots": self._score_conversion_knots(actual_converter),
        }

    @staticmethod
    def _score_conversion_knots(converter):
        converter = getattr(converter, "transformer_", converter)
        values = getattr(converter, "quantile_values_", None)
        if values is None:
            return pd.DataFrame()
        return pd.DataFrame({"分位点序号": np.arange(len(values)), "分位点概率": np.asarray(values)})

    def _save_scorecard_weights(self, model, path):
        """未计算推断统计时只画实际系数，不用零误差线代替未知的置信区间。"""
        from ..core.viz import plot_weights
        from ..core.viz.utils import _create_subplots, save_figure

        if getattr(model, "statistics_status_", {}).get("状态") not in {"未执行", "不适用", "超出预算"}:
            _safe_close_plot_result(plot_weights(model, save=path))
            return
        table = self._lr_coefficient_table(model, np.asarray(model.coef_))
        values = table["系数"].to_numpy(dtype=float)
        figure, axes = _create_subplots(figsize=(12, 6))
        try:
            positions = np.arange(1, len(values) + 1)
            axes.axhline(0, color="#7c8796", linewidth=0.8)
            axes.vlines(positions, 0, values, linewidth=1.2)
            axes.scatter(positions, values, s=10)
            axes.set_xlabel("系数序号（与下表顺序一致）")
            axes.set_ylabel("系数")
            axes.set_title("逻辑回归拟合系数（未计算置信区间）")
            save_figure(figure, path)
        finally:
            _safe_close_plot_result(figure)

    def _scorecard_lr_summary(self) -> pd.DataFrame:
        """优先读取 LR summary，不支持时按系数构造统一表。"""
        lr_model = self._scorecard_lr_model()
        if lr_model is None:
            return pd.DataFrame()
        statistics = getattr(lr_model, "statistics_status_", {})
        summary_unavailable = statistics.get("状态") in {"未执行", "不适用", "超出预算"}
        if summary_unavailable:
            self._report_not_applicable("评分卡LR统计诊断", f"{statistics}；保留真实模型系数")
        if not summary_unavailable and callable(getattr(lr_model, "summary", None)):
            try:
                summary = lr_model.summary()
                if isinstance(summary, pd.DataFrame):
                    return summary.rename_axis("变量").reset_index() if not isinstance(summary.index, pd.RangeIndex) else summary
                tables = getattr(summary, "tables", None)
                if tables and len(tables) > 1 and hasattr(tables[1], "data"):
                    rows = tables[1].data
                    return pd.DataFrame(rows[1:], columns=rows[0])
                self._report_warning("评分卡逻辑回归统计摘要格式无效 [模型=%s]", type(lr_model).__name__)
            except Exception as exc:
                self._report_warning("读取评分卡逻辑回归统计摘要失败 [模型=%s]: %s", type(lr_model).__name__, exc)

        try:
            coefficients = np.asarray(lr_model.coef_, dtype=float)
        except AttributeError as exc:
            if not callable(getattr(lr_model, "summary", None)):
                self._report_not_applicable("评分卡逻辑回归系数", "基础模型不提供线性系数或统计摘要")
            else:
                self._report_warning("读取评分卡逻辑回归系数失败 [模型=%s]: %s", type(lr_model).__name__, exc)
            return pd.DataFrame()
        except Exception as exc:
            self._report_warning("读取评分卡逻辑回归系数失败 [模型=%s]: %s", type(lr_model).__name__, exc)
            return pd.DataFrame()
        return self._lr_coefficient_table(lr_model, coefficients)

    def _lr_coefficient_table(self, model, coefficients):
        """缺少推断统计时保留模型各组实际系数和对应截距。"""
        coefficients = np.atleast_2d(coefficients)
        features = getattr(model, "feature_names_in_", None)
        if features is None:
            features = self.feature_names
        if len(features) != coefficients.shape[1]:
            features = [f"特征{i + 1}" for i in range(coefficients.shape[1])]
        intercepts = np.ravel(getattr(model, "intercept_", []))
        classes = getattr(model, "classes_", np.arange(len(coefficients)))
        tables = []
        for index, values in enumerate(coefficients):
            names = list(features)
            if getattr(model, "fit_intercept", True) and index < len(intercepts):
                names.insert(0, "截距")
                values = np.r_[intercepts[index], values]
            table = pd.DataFrame({"变量": names, "系数": values})
            if len(coefficients) > 1:
                table.insert(0, "类别", classes[index])
            tables.append(table)
        return pd.concat(tables, ignore_index=True)

    def _direct_lr_summary(self, feature_map: Optional[Dict[str, str]] = None) -> pd.DataFrame:
        """读取直接传入的 LR 统计摘要，并补充字段含义。"""
        if self._is_scorecard_model():
            return pd.DataFrame()

        class_names = {base.__name__.lower().replace("_", "") for base in type(self._report_model).__mro__}
        if not any("logisticregression" in name or name == "lr" for name in class_names):
            return pd.DataFrame()

        statistics = getattr(self._report_model, "statistics_status_", {})
        model = self._report_model
        reason = statistics.get("原因", "")
        if statistics.get("状态") in {"未执行", "不适用", "超出预算", "失败"} or not callable(getattr(model, "summary", None)):
            if not reason:
                reason = "训练时关闭了系数统计（statistics_level='none'）。" if statistics.get("级别") == "none" else "估计器仅提供拟合系数。"
            self._report_not_applicable("逻辑回归统计诊断", reason)
            table = self._lr_coefficient_table(model, model.coef_)
        else:
            try:
                summary = model.summary()
            except Exception as exc:
                self._report_warning("读取逻辑回归统计摘要失败 [模型=%s]: %s", type(model).__name__, exc)
                if not hasattr(model, "coef_"):
                    return pd.DataFrame()
                reason = "无法读取训练统计摘要，列出模型保存的拟合系数。"
                summary = self._lr_coefficient_table(model, model.coef_)
            if not isinstance(summary, pd.DataFrame):
                self._report_warning("逻辑回归 summary() 未返回 DataFrame [模型=%s]", type(model).__name__)
                return pd.DataFrame()
            table = summary.copy()
        feature_column = next(
            (column for column in ("入参字段", "Features", "变量", "feature", "特征") if column in table.columns),
            None,
        )
        if feature_column is None and not isinstance(table.index, pd.RangeIndex):
            table = table.rename_axis("入参字段").reset_index()
            feature_column = "入参字段"
        if feature_map and feature_column is not None:
            table.insert(
                table.columns.get_loc(feature_column) + 1,
                "字段名称",
                table[feature_column].map(feature_map).fillna(""),
            )
        if statistics.get("级别") == "coef" and "VIF" in table and table["VIF"].isna().all():
            table = table.drop(columns="VIF")
            reason = f"{reason}。训练时仅计算系数统计，未计算 VIF。".lstrip("。")
        table.attrs["统计说明"] = reason
        return table

    def _scorecard_scale_table(self) -> pd.DataFrame:
        """统一评分卡基础刻度参数。"""
        if callable(getattr(self._report_model, "scorecard_scale", None)):
            try:
                scale = self._report_model.scorecard_scale()
                if isinstance(scale, pd.DataFrame):
                    return scale
            except Exception:
                pass
        if callable(getattr(self._report_model, "get_params_info", None)):
            params = self._report_model.get_params_info()
            if isinstance(params, dict):
                return pd.DataFrame([{"刻度项": key, "刻度值": value, "备注": ""} for key, value in params.items()])
        rows = []
        descriptions = {
            "base_odds": "基础 Odds",
            "base_score": "基础 Odds 对应分数",
            "rate": "Odds 倍率",
            "pdo": "Odds 增长 rate 倍时的分数变化",
            "factor": "评分转换系数",
            "offset": "评分转换截距",
        }
        for name, description in descriptions.items():
            if hasattr(self._report_model, name):
                rows.append({"刻度项": name, "刻度值": getattr(self._report_model, name), "备注": description})
        return pd.DataFrame(rows)

    def _scorecard_formula_table(self) -> pd.DataFrame:
        """统一评分卡概率转评分公式。"""
        if callable(getattr(self._report_model, "score_formula", None)):
            try:
                method = self._report_model.score_formula
                formula = method(decimal=15) if "decimal" in inspect.signature(method).parameters else method()
                if isinstance(formula, dict):
                    return self._mapping_table(formula, key_name="公式项", value_name="公式内容")
                return self._mapping_table({"公式": str(formula)}, key_name="公式项", value_name="公式内容")
            except Exception:
                pass
        factor = getattr(self._report_model, "factor", getattr(self._report_model, "B_", None))
        offset = getattr(self._report_model, "offset", getattr(self._report_model, "A_", None))
        if factor is None or offset is None:
            return pd.DataFrame()
        formula = {
            "公式": f"Score = {float(offset):.4f} - {float(factor):.4f} × ln(P / (1 - P))",
            "offset": float(offset),
            "factor": float(factor),
        }
        return self._mapping_table(formula, key_name="公式项", value_name="公式内容")

    def _scorecard_points_table(self, feature_map: Optional[Dict[str, str]] = None) -> pd.DataFrame:
        """统一评分卡分箱分值表。"""
        if callable(getattr(self._report_model, "scorecard_points", None)):
            try:
                points = self._report_model.scorecard_points(feature_map=feature_map)
            except TypeError:
                points = self._report_model.scorecard_points()
            except Exception:
                points = None
            if isinstance(points, pd.DataFrame):
                return points

        if callable(getattr(self._report_model, "export", None)):
            try:
                points = self._report_model.export(to_frame=True)
                if isinstance(points, pd.DataFrame):
                    points = points.rename(columns={"name": "变量名称", "value": "变量分箱", "score": "对应分数"})
                    if feature_map:
                        points.insert(
                            points.columns.get_loc("变量名称") + 1,
                            "变量含义",
                            points["变量名称"].map(feature_map).fillna(""),
                        )
                    return points
            except Exception:
                pass
        return pd.DataFrame()

    def _scorecard_odds_reference_table(self) -> pd.DataFrame:
        """统一评分、Odds 与理论逾期率参考表。"""
        try:
            reference = getattr(self._report_model, "score_odds_reference")
        except Exception:
            reference = None
        if isinstance(reference, pd.DataFrame):
            return reference

        factor = getattr(self._report_model, "factor", getattr(self._report_model, "B_", None))
        offset = getattr(self._report_model, "offset", getattr(self._report_model, "A_", None))
        base_score = getattr(self._report_model, "base_score", None)
        pdo = getattr(self._report_model, "pdo", None)
        if factor is None or offset is None or base_score is None or pdo is None:
            return pd.DataFrame()
        scores = np.arange(float(base_score) + 5 * float(pdo), float(base_score) - 5 * float(pdo) - 1, -float(pdo))
        odds = np.exp((float(offset) - scores) / float(factor))
        bad_rate = odds / (1 + odds)
        return pd.DataFrame(
            {
                "评分": scores,
                "理论Odds(坏好比)": odds,
                "理论逾期率": bad_rate,
            }
        )

    def _scorecard_bad_rate_table(self, max_n_bins):
        """按数据集和有效标签汇总评分卡实际分数对应的观察坏率。"""
        from ._model_protocol import final_estimator

        card = self._report_model
        tabulate = getattr(card, "score_to_bad_rate_table", None)
        if not callable(tabulate):
            return pd.DataFrame()
        tables = []
        for key, ds in self._datasets.items():
            estimator = self.model
            if self.prediction_method == "predict_score" or (self.prediction_method == "predict" and final_estimator(self.model) is card):
                scores = ds.prediction
            else:
                inputs = _model_input_frame(estimator, ds.X, self._feature_names)
                while getattr(estimator, "steps", None):
                    if len(estimator.steps) > 1:
                        inputs = estimator[:-1].transform(inputs)
                    estimator = estimator.steps[-1][1]
                kwargs = {k: v for k, v in self.prediction_kwargs.items() if k == "input_type"}
                score_method = getattr(estimator, "predict_score", None) or card.predict
                scores = score_method(inputs, **kwargs)
            for label in self._label_names or [None]:
                valid = self._get_target_valid_mask(key, label)
                if not valid.any():
                    continue
                import inspect

                options = {"numeric": True} if "numeric" in inspect.signature(tabulate).parameters else {}
                observed = self._get_y(key, label)[valid]
                if hasattr(card, "positive_class_") and hasattr(card, "classes_"):
                    negative = next(value for value in card.classes_ if value != card.positive_class_)
                    observed = np.where(observed == 1, card.positive_class_, negative)
                table = tabulate(scores=np.asarray(scores)[valid], y=observed, max_n_bins=max_n_bins, **options)
                if not options:
                    # 兼容其他评分卡返回的百分比展示字符串。
                    table["坏样本率"] = table["坏样本数"] / table["样本数"].replace(0, np.nan)
                    table["KS"] = pd.to_numeric(table["KS"])
                table.insert(0, "数据集", ds.label)
                if label is not None:
                    table.insert(1, "逾期标签", label)
                tables.append(table)
        return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()

    def _score_psi_matrix(self) -> pd.DataFrame:
        """计算全部数据集两两评分 PSI。"""
        if len(self._datasets) < 2:
            return pd.DataFrame()
        from ..core.metrics import psi

        keys = list(self._datasets)
        labels = [self._datasets[key].label for key in keys]
        matrix = pd.DataFrame(np.nan, index=labels, columns=labels)
        for row_index, left_key in enumerate(keys):
            for column_index, right_key in enumerate(keys):
                if row_index == column_index:
                    matrix.iloc[row_index, column_index] = 0.0
                else:
                    try:
                        matrix.iloc[row_index, column_index] = psi(
                            self._datasets[left_key].score,
                            self._datasets[right_key].score,
                        )
                    except Exception as exc:
                        self._report_warning("评分PSI计算失败 [基准=%s, 对比=%s]: %s", left_key, right_key, exc)
        matrix.index.name = "基准数据集"
        return matrix

    # ---------- 4. 特征描述 ----------

    @report_model_current
    def get_features_describe(self) -> pd.DataFrame:
        """入模变量重要性及描述性统计."""
        if self._features_describe_cache is not None:
            return self._features_describe_cache.copy()

        importance = self.get_feature_importance()
        features = importance.index.tolist()
        train_ds = self._datasets[self._train_key]
        train_X = train_ds.X[features] if features else train_ds.X[self.feature_names]
        desc_stats = train_X.describe(percentiles=[0.01, 0.1, 0.5, 0.75, 0.9, 0.99], include="all").T
        desc_stats = desc_stats.rename(
            columns={
                "count": "样本数",
                "mean": "平均值",
                "std": "标准差",
                "min": "最小值",
                "max": "最大值",
                "top": "众数",
                "freq": "众数样本数",
                "1%": "1%",
                "10%": "10%",
                "50%": "50%",
                "75%": "75%",
                "90%": "90%",
                "99%": "99%",
            }
        )
        desc_stats["缺失率"] = train_X.isnull().mean()
        desc_stats["字段类型"] = train_X.dtypes.astype(str)
        desc_stats["枚举数"] = train_X.nunique()

        keep_cols = [
            "字段类型",
            "缺失率",
            "枚举数",
            "众数",
            "众数样本数",
            "平均值",
            "标准差",
            "最小值",
            "1%",
            "10%",
            "50%",
            "75%",
            "90%",
            "99%",
            "最大值",
        ]
        keep_cols = [c for c in keep_cols if c in desc_stats.columns]
        result = importance.join(desc_stats[keep_cols], how="right")
        result = result.drop(columns=["样本数"], errors="ignore")
        self._features_describe_cache = result
        return self._features_describe_cache.copy()

    # ---------- 5. 特征相关性 ----------

    @report_model_current
    def get_features_corr(self) -> pd.DataFrame:
        features = self._ranked_features()
        if self._corr_cache is not None:
            columns = [name for name in features if name in self._corr_cache.columns]
            return self._corr_cache.loc[columns, columns].copy()
        numeric = self._datasets[self._train_key].X[features].select_dtypes(include=[np.number, "bool"])
        result = numeric.corr()
        if result.empty:
            self._report_not_applicable("数值特征相关性", "当前输入没有数值字段，类别字段保留描述和分箱统计")
        self._corr_cache = result.copy()
        return result

    # ---------- 6. 特征分箱分析 ----------

    @report_inputs
    @report_model_current
    def get_feature_bin_table(
        self,
        feature: str,
        dataset: str = "train",
        max_n_bins: int = 10,
        method: str = "quantile",
        margins: bool = True,
        amount: Optional[str] = None,
        label: Optional[str] = None,
        labels: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """返回特征分箱表，并缓存同一报告调用中的确定性结果。

        :param feature: 要分析的输入特征名；分类优先复用模型已有分箱器。
        :param dataset: 已登记的数据集名称；``'train'``/``'test'`` 在无同名键时分别解析到第一/第二个数据集。 默认 ``'train'``。
        :param method: 分类分箱方法；回归目前仅支持 ``'quantile'``，训练集切点复用于其他数据集。 默认 ``'quantile'``。
        :param max_n_bins: 最大分箱数，正整数。 默认 ``10``。
        :param amount: 金额列名；分类数据中存在时追加金额指标，回归分箱仍使用件数口径。 默认 ``None``。
        :param margins: 是否追加合计行。 默认 ``True``。
        :param label: 指定单个分类目标名称；None 使用默认标签，回归不接受指定标签。
        :param labels: 多个分类目标名，优先于 label，按 long_format 指定的布局展示；回归不支持多标签。 默认 ``None``。
        :return: 特征分箱统计 DataFrame，分类多标签可按列或按行输出。
        """
        if self.task_type_ == "regression":
            from ._regression_model import bin_table

            return bin_table(self, dataset, method, max_n_bins, margins, feature, amount, label, labels)
        cache_key = (feature, dataset, max_n_bins, method, margins, amount, label, tuple(labels or ()))
        if self.long_format and labels is not None:
            cache_key += ("long",)
        cached = self._feature_bin_table_cache.get(cache_key)
        if cached is not None:
            return cached.copy()
        result = self._compute_feature_bin_table(
            feature=feature,
            dataset=dataset,
            max_n_bins=max_n_bins,
            method=method,
            margins=margins,
            amount=amount,
            label=label,
            labels=labels,
        )
        self._feature_bin_table_cache[cache_key] = result.copy()
        return result

    def _compute_feature_bin_table(
        self,
        feature: str,
        dataset: str = "train",
        max_n_bins: int = 10,
        method: str = "quantile",
        margins: bool = True,
        amount: Optional[str] = None,
        label: Optional[str] = None,
        labels: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """单特征分箱效果表，优先使用模型 binner。

        :param label: 多标签模式下指定单个标签名
        :param labels: 多标签合并模式，传入标签名列表，按 long_format 选择宽表或长表
        """

        dataset = self._resolve_dataset_key(dataset)
        ds = self._datasets[dataset]
        df = ds.X[list(dict.fromkeys([feature] + ([amount] if amount is not None else [])))].copy()
        binner = getattr(self.model, "binner", None)
        from ._binning_reference import reference_binner

        binner = reference_binner(self, feature, method, max_n_bins, label, labels, supplied=binner)

        chosen = labels if labels is not None else [label]
        explicit = {name: self._get_y(dataset, name) for name in chosen} if labels is not None else self._get_y(dataset, label)
        df, targets = bind_targets(df, target=explicit, del_grey=True)
        targets = replace(targets, del_grey=self.del_grey, handle_missing_target=self.handle_missing_target)

        kw = dict(
            feature=feature,
            target=targets,
            method=method,
            max_n_bins=max_n_bins,
            margins=margins,
            long_format=self.long_format and labels is not None,
            missing_separate=True,
            n_jobs=self.n_jobs,
            parallel_backend=self.parallel_backend,
            parallel_config=self.parallel_config,
        )
        if binner is not None:
            kw["binner"] = binner

        if amount is not None:
            kw["amount"] = amount

        table = self._bin_table_with_available_target(df, kw, ds.y_dict)
        if isinstance(table, tuple):
            table = table[0]
        return _drop_bin_meta_cols(table)

    # ---------- 8. 图表导出 ----------

    @report_model_current
    def _get_top_n_lift_table(
        self,
        percentiles: Tuple[float, ...] = (0.01, 0.03, 0.05, 0.10),
        amount: Optional[str] = None,
        label: Optional[str] = None,
        labels: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        cache_key = (tuple(percentiles), amount, label, tuple(labels or ()))
        cached = self._lift_table_cache.get(cache_key)
        if cached is not None:
            return cached.copy()
        result = self._compute_top_n_lift_table(
            percentiles=percentiles,
            amount=amount,
            label=label,
            labels=labels,
        )
        self._lift_table_cache[cache_key] = result.copy()
        return result

    def _compute_top_n_lift_table(
        self,
        percentiles: Tuple[float, ...] = (0.01, 0.03, 0.05, 0.10),
        amount: Optional[str] = None,
        label: Optional[str] = None,
        labels: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """构建 TOP n% 尾部区分能力表。

        :param percentiles: TOP n% 的百分位列表
        :param amount: 金额字段名（可选），指定时输出金额口径
        :param label: 单标签模式下指定标签名，None 时使用 combined y
        :param labels: 多标签合并模式，返回 MultiIndex 列合并表
        """
        # 多标签合并模式：labels 列表优先，返回 MultiIndex 列结构
        if labels and self._is_multi_label():
            return self._get_top_n_lift_table_multi(
                percentiles=percentiles,
                amount=amount,
                labels=labels,
            )

        rows: List[Dict[str, Any]] = []
        for ds_key, ds in self._datasets.items():
            tag = ds.label
            valid = self._get_target_valid_mask(ds_key, label)
            y_arr, prediction = self._get_valid_target_arrays(ds_key, label)
            n = len(y_arr)

            from ..core.models.losses.business_metrics import _selection_fraction, _bounded_parameter

            fractions = {
                pct: (
                    _selection_fraction(
                        self._risk_values(prediction),
                        _bounded_parameter(pct, "头部人数占比", 0, 1, include_lower=False),
                        higher=True,
                    )
                    if n
                    else np.asarray([])
                )
                for pct in percentiles
            }
            if amount:
                if amount not in ds.X:
                    raise ValueError(f"数据集 {tag} 缺少金额字段 {amount}")
                weights = validate_amounts(ds.X[amount].to_numpy()[valid], n)
            else:
                weights = self._metric_weight(ds_key, label)
                weights = np.ones(n) if weights is None else weights
            total_weight = weights.sum()
            bad_weight = np.dot(y_arr, weights)
            overall_bad_rate = float(bad_weight / total_weight) if total_weight else np.nan

            bad_rates: Dict[str, float] = {}
            lifts: Dict[str, float] = {}
            improvements: Dict[str, float] = {}

            for pct in percentiles:
                selected = fractions[pct] * weights
                top_bad_rate = float(np.dot(y_arr, selected) / selected.sum()) if selected.sum() else np.nan
                lift = top_bad_rate / overall_bad_rate if overall_bad_rate > 0 else np.nan
                _, improvement, _ = rejection_statistics(total_weight, bad_weight, selected.sum(), np.dot(y_arr, selected))
                key = f"TOP {int(pct * 100)}%"
                bad_rates[key] = top_bad_rate
                lifts[key] = lift
                improvements[key] = float(improvement)

            bad_rates["TOTAL"] = overall_bad_rate
            lifts["TOTAL"] = 1.0 if overall_bad_rate > 0 else np.nan
            improvements["TOTAL"] = 0.0

            rows.append({"数据集": tag, "统计项": "坏样本率", **bad_rates})
            rows.append({"数据集": tag, "统计项": "LIFT值", **lifts})
            rows.append({"数据集": tag, "统计项": "坏账改善", **improvements})

        return pd.DataFrame(rows)

    def _get_top_n_lift_table_multi(
        self,
        percentiles: Tuple[float, ...] = (0.01, 0.03, 0.05, 0.10),
        amount: Optional[str] = None,
        labels: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """多标签合并模式的 LIFT 表。

        单标签使用普通列。多标签宽表以标签分组，长表用逾期标签列标识每组统计项。
        """
        if labels is None:
            labels = self._label_names

        per_label: Dict[str, pd.DataFrame] = {}
        for lbl in labels:
            sub = self._get_top_n_lift_table(
                percentiles=percentiles,
                amount=amount,
                label=lbl,
            )
            per_label[lbl] = sub.set_index(["数据集", "统计项"])

        if self.long_format:
            return pd.concat(per_label, names=["逾期标签"]).reset_index()
        if len(per_label) == 1:
            return next(iter(per_label.values())).reset_index()
        return pd.concat(per_label, axis=1, names=["统计指标", "尾部分档"])

    def _get_features_summary(self) -> pd.DataFrame:
        """使用 pd.DataFrame.summary() 获取入模变量综合统计."""
        if self._features_summary_cache is not None:
            return self._features_summary_cache.copy()
        importance = self.get_feature_importance()
        features = importance.index.tolist() if not importance.empty else self.feature_names
        shared = getattr(self, "_comparison_features", None)
        if shared is not None and "summary" in shared:
            summary = shared["summary"]
            if set(summary.index) == set(features):
                self._features_summary_cache = summary.loc[features].copy()
                return self._features_summary_cache.copy()

        target_col = "__report_target__"
        while target_col in features:
            target_col = "_" + target_col
        train_ds = self._primary_dataset_view(self._train_key)
        train_df = train_ds.X[features].copy()
        train_df[target_col] = train_ds.y.values

        test_df = None
        test_key = self._test_key
        if test_key is not None:
            test_ds = self._primary_dataset_view(test_key)
            test_df = test_ds.X[features].copy()
            test_df[target_col] = test_ds.y.values

        try:
            summary_result = train_df.summary(
                features=features,
                y=target_col,
                val_df=test_df,
                n_jobs=self.n_jobs,
                parallel_backend=self.parallel_backend,
                parallel_config=self.parallel_config,
            )
            self._features_summary_cache = summary_result.copy()
            if shared is not None and summary_result.index.is_unique:
                shared["summary"] = self._features_summary_cache
            return summary_result
        except Exception as exc:
            self._report_warning("变量综合统计失败，已回退描述统计: %s", exc)
            result = self.get_features_describe()
            self._features_summary_cache = result.copy()
            return result

    # 分月评分分布分位数（与特征效率分析保持一致的分位数口径）
    _SCORE_DIST_QUANTILES = [0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99]

    def _get_monthly_metrics(self, date: str) -> pd.DataFrame:
        cached = self._monthly_metrics_cache.get(date)
        if cached is not None:
            return cached.copy()
        result = self._compute_monthly_metrics(date)
        self._monthly_metrics_cache[date] = result.copy()
        return result

    def _compute_monthly_metrics(self, date: str) -> pd.DataFrame:
        """按首标签有效样本分月计算 KS/AUC 及评分分布，权重同步筛选。"""
        from ..core.metrics import ks, auc

        q_cols = [f"{int(round(q * 100))}%" for q in self._SCORE_DIST_QUANTILES]

        rows: List[Dict[str, Any]] = []
        label = self._label_names[0] if self._label_names else None
        for ds_key in self._datasets:
            ds = self._datasets[ds_key]
            if date not in ds.X.columns:
                continue
            valid = self._get_target_valid_mask(ds_key, label)
            y, prediction = self._get_valid_target_arrays(ds_key, label)
            weights = self._metric_weight(ds_key, label)
            dates = pd.to_datetime(ds.X.loc[valid, date])
            months = dates.dt.to_period("M")
            for month in sorted(months.dropna().unique()):
                mask = (months == month).to_numpy()
                y_m = y[mask]
                proba_m = prediction[mask]
                score_m = proba_m
                month_weights = None if weights is None else weights[mask]
                if len(y_m) == 0:
                    continue
                try:
                    row: Dict[str, Any] = {
                        "数据集": ds.label,
                        "月份": str(month),
                        "样本数": len(y_m),
                        "坏样本率": float(np.average(y_m, weights=month_weights)),
                        "KS": _safe_binary_metric(ks, y_m, proba_m, sample_weight=month_weights),
                        "AUC": _safe_binary_metric(auc, y_m, proba_m, score_direction=self.score_direction, sample_weight=month_weights),
                        "均值": float(np.nanmean(score_m)),
                        "标准差": float(np.nanstd(score_m)),
                        "最小值": float(np.nanmin(score_m)),
                        "最大值": float(np.nanmax(score_m)),
                    }
                    q_values = np.nanpercentile(score_m, [q * 100 for q in self._SCORE_DIST_QUANTILES])
                    for q_col, q_val in zip(q_cols, q_values):
                        row[q_col] = float(q_val)
                    rows.append(row)
                except Exception as exc:
                    self._report_warning("生成 %s %s 的分月模型效果失败: %s", ds.label, month, exc)
        return pd.DataFrame(rows) if rows else pd.DataFrame()

    def _get_monthly_psi_matrix(self, date: str) -> pd.DataFrame:
        cached = self._monthly_psi_cache.get(date)
        if cached is not None:
            return cached.copy()
        result = self._compute_monthly_psi_matrix(date)
        self._monthly_psi_cache[date] = result.copy()
        return result

    def _compute_monthly_psi_matrix(self, date: str) -> pd.DataFrame:
        """分月 PSI 交叉矩阵."""
        from ..core.metrics import psi

        month_scores: Dict[str, np.ndarray] = {}
        for ds in self._datasets.values():
            if date not in ds.X.columns:
                continue
            dates = pd.to_datetime(ds.X[date])
            months = dates.dt.to_period("M")
            for month in sorted(months.unique()):
                mask = months == month
                key = str(month)
                if key in month_scores:
                    month_scores[key] = np.concatenate([month_scores[key], ds.score[mask.values]])
                else:
                    month_scores[key] = ds.score[mask.values]

        if len(month_scores) < 2:
            return pd.DataFrame()

        labels = sorted(month_scores.keys())
        matrix = pd.DataFrame(np.nan, index=labels, columns=labels)
        for i, m1 in enumerate(labels):
            for j, m2 in enumerate(labels):
                try:
                    matrix.loc[m1, m2] = psi(month_scores[m1], month_scores[m2])
                except Exception as exc:
                    self._report_warning("分月PSI计算失败 [基准=%s, 对比=%s]: %s", m1, m2, exc)
        return matrix

    # ---------- 8. 图表导出 ----------

    def _export_plots_serial(
        self,
        output_dir: Path,
        max_n_bins: int = 10,
        method: str = "quantile",
        amount: Optional[str] = None,
        show_lift: bool = True,
        feature_contribution_label_max_features: Optional[int] = 10,
    ) -> Tuple[Dict[str, List[str]], Dict[str, pd.DataFrame]]:
        """串行导出全部图表，作为线程实现的结果与性能参考."""
        from ..core.viz import ks_plot, bin_plot, corr_plot, psi_plot, lift_plot, hist_plot

        plot_datasets = {key: self._primary_dataset_view(key) for key in self._datasets}
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        paths: Dict[str, List[str]] = {}
        tables: Dict[str, pd.DataFrame] = {}

        # --- 模型级图表（用于模型性能 Sheet） ---
        for ds_key, ds in plot_datasets.items():
            tag = ds.label
            model_figs: List[str] = []

            p = str(output_dir / f"bin_{_plot_filename_part(ds_key)}.png")
            try:
                bt = self.get_bin_table(ds_key, method=method, max_n_bins=max_n_bins, margins=True)
                bd = bt.iloc[:-1].reset_index(drop=True) if len(bt) > 1 else bt
                bin_plot(bd, desc="模型评分", ending=f" {tag}", save=p, figsize=(12, 7))
                _safe_close_figs()
                model_figs.append(p)
            except Exception as exc:
                self._report_warning("生成模型评分分箱图失败 [数据集=%s, 文件=%s]: %s", tag, p, exc)

            if pd.Series(ds.y).nunique() == 2:
                p = str(output_dir / f"ks_{_plot_filename_part(ds_key)}.png")
                try:
                    ks_plot(
                        ds.score,
                        ds.y,
                        title=f"{tag} KS曲线",
                        save=p,
                        figsize=(12, 7),
                        score_direction=self.score_direction,
                        sample_weight=self._metric_weight(ds_key),
                    )
                    _safe_close_figs()
                    model_figs.append(p)
                except Exception as exc:
                    self._report_warning("生成模型 KS 图失败 [数据集=%s, 文件=%s]: %s", tag, p, exc)

                if show_lift:
                    p = str(output_dir / f"lift_{_plot_filename_part(ds_key)}.png")
                    try:
                        lift_plot(
                            ds.y,
                            self._risk_values(ds.y_proba),
                            n_bins=min(20, len(ds.y)),
                            title=f"{tag} LIFT曲线",
                            save=p,
                            figsize=(12, 7),
                            sample_weight=self._metric_weight(ds_key),
                            **self.kwargs.get("binning_constraints", {}),
                        )
                        _safe_close_figs()
                        model_figs.append(p)
                    except Exception as exc:
                        self._report_warning("生成模型 LIFT 图失败 [数据集=%s, 文件=%s]: %s", tag, p, exc)

            else:
                self._report_not_applicable("模型 KS/LIFT 图", f"{tag} 的默认图表标签不足两个类别")

            p = str(output_dir / f"hist_{_plot_filename_part(ds_key)}.png")
            try:
                hist_plot(ds.score, y_true=ds.y, title=f"{tag} 评分分布", save=p, figsize=(12, 7))
                _safe_close_figs()
                model_figs.append(p)
            except Exception as exc:
                self._report_warning("生成模型评分分布图失败 [数据集=%s, 文件=%s]: %s", tag, p, exc)

            if model_figs:
                paths[f"model_{ds_key}"] = model_figs

        contribution_table = self._get_model_input_table(compute_shap=False)
        if contribution_table["特征重要性%"].notna().any() and not self.explain_config["enabled"]:
            p = str(output_dir / "feature_contribution.png")
            try:
                self._save_feature_contribution(contribution_table, p, feature_contribution_label_max_features)
                paths["feature_contribution"] = [p]
            except Exception as exc:
                self._report_warning("生成入模特征贡献图失败 [文件=%s]: %s", p, exc)

        # --- 特征相关性图 ---
        top_features = self._ranked_features()
        correlation_features = self.get_features_corr().columns.tolist()
        if len(correlation_features) >= 2:
            p = str(output_dir / "feature_corr.png")
            try:
                corr_plot(self.get_features_corr(), precomputed=True, annot=False, save=p)
                _safe_close_figs()
                paths["feature_corr"] = [p]
            except Exception as exc:
                self._report_warning("生成特征相关性图失败 [数据集=训练集, 文件=%s]: %s", p, exc)

        # --- 逐特征图表（分箱图、分布图、PSI图） ---
        ds_keys = list(plot_datasets.keys())
        for feat in top_features or self.feature_names:
            # 分箱图：按 train/test 顺序分组
            bin_figs: List[str] = []
            for ds_key, ds in plot_datasets.items():
                p = str(output_dir / f"bin_{_plot_filename_part(feat)}_{_plot_filename_part(ds_key)}.png")
                try:
                    ft = self.get_feature_bin_table(feat, ds_key, max_n_bins=max_n_bins, method=method, margins=True)
                    fd = ft.iloc[:-1].reset_index(drop=True) if len(ft) > 1 else ft
                    bin_plot(fd, desc=feat, ending=f" {ds.label}", save=p, figsize=(12, 7))
                    _safe_close_figs()
                    bin_figs.append(p)
                except Exception as exc:
                    self._report_warning(
                        "生成特征分箱图失败 [特征=%s, 数据集=%s, 文件=%s]: %s",
                        feat,
                        ds.label,
                        p,
                        exc,
                    )
            if bin_figs:
                paths[f"feat_bin_{feat}"] = bin_figs

            # 特征KS分布图（替换直方图，显示特征对好坏样本的区分能力）
            # 处理缺失值和类别特征
            ks_figs: List[str] = []
            for ds_key, ds in plot_datasets.items():
                p = str(output_dir / f"ks_{_plot_filename_part(feat)}_{_plot_filename_part(ds_key)}.png")
                try:
                    col_raw = ds.X[feat]
                    col = col_raw.dropna()
                    # 检查是否为类别特征或低基数的数值特征
                    is_categorical = col.dtype == "object" or isinstance(col.dtype, (pd.StringDtype, pd.CategoricalDtype)) or (col.dtype in ["int64", "float64"] and col.nunique() <= 10)
                    if is_categorical:
                        # 类别特征跳过KS图
                        continue
                    y_f = ds.y.loc[col.index]
                    # 确保标签是二分类
                    if y_f.nunique() < 2:
                        continue
                    ks_plot(col, y_f, title=f"{ds.label} {feat}", save=p, figsize=(12, 7))
                    _safe_close_figs()
                    ks_figs.append(p)
                except Exception as exc:
                    self._report_warning(
                        "生成特征 KS 图失败 [特征=%s, 数据集=%s, 文件=%s]: %s",
                        feat,
                        ds.label,
                        p,
                        exc,
                    )
            if ks_figs:
                paths[f"feat_hist_{feat}"] = ks_figs

            # PSI 图（训练集 vs 第一个非训练集），传入 y 以便图与表均包含坏样本率信息
            if len(ds_keys) >= 2:
                p = str(output_dir / f"psi_{_plot_filename_part(feat)}.png")
                try:
                    train_ds = plot_datasets[ds_keys[0]]
                    test_ds = plot_datasets[ds_keys[1]]
                    train_vals, test_vals, psi_y = _feature_psi_inputs(train_ds, test_ds, feat)
                    psi_result = psi_plot(
                        train_vals,
                        test_vals,
                        y=psi_y,
                        desc=feat,
                        max_len=35,
                        **self.kwargs.get("binning_constraints", {}),
                        save=p,
                        result=True,
                        plot=True,
                        figsize=(15, 8),
                    )
                    _safe_close_figs()
                    paths[f"feat_psi_{feat}"] = [p]
                    if isinstance(psi_result, pd.DataFrame):
                        tables[f"feat_psi_{feat}"] = psi_result
                except Exception as exc:
                    self._report_warning("生成特征 PSI 图表失败 [特征=%s, 文件=%s]: %s", feat, p, exc)

        # --- 评分卡专属图表 ---
        if self._is_scorecard_model():
            lr_model = self._scorecard_lr_model()
            if lr_model is not None:
                p = str(output_dir / "plot_weights.png")
                try:
                    self._save_scorecard_weights(lr_model, p)
                    paths["model_weights"] = [p]
                except Exception as exc:
                    self._report_warning("生成评分卡权重图失败 [文件=%s]: %s", p, exc)

            if len(ds_keys) >= 2:
                p = str(output_dir / "score_psi.png")
                try:
                    train_ds = plot_datasets[ds_keys[0]]
                    test_ds = plot_datasets[ds_keys[1]]
                    score_train = pd.Series(train_ds.score)
                    score_test = pd.Series(test_ds.score)
                    train_mask = score_train.notna()
                    test_mask = score_test.notna()
                    score_train = score_train[train_mask]
                    score_test = score_test[test_mask]
                    score_y = np.concatenate(
                        [
                            train_ds.y.to_numpy()[train_mask.to_numpy()],
                            test_ds.y.to_numpy()[test_mask.to_numpy()],
                        ]
                    )
                    score_psi_df = psi_plot(
                        score_train,
                        score_test,
                        y=score_y,
                        desc="模型评分",
                        save=p,
                        result=True,
                        plot=True,
                        figsize=(15, 8),
                    )
                    _safe_close_figs()
                    paths["score_psi"] = [p]
                    if isinstance(score_psi_df, pd.DataFrame):
                        tables["score_psi"] = score_psi_df
                except Exception as exc:
                    self._report_warning("生成模型评分 PSI 图表失败 [文件=%s]: %s", p, exc)

        return paths, tables

    def _export_plots(
        self,
        output_dir: Path,
        max_n_bins: int = 10,
        method: str = "quantile",
        amount: Optional[str] = None,
        show_lift: bool = True,
        feature_contribution_label_max_features: Optional[int] = 10,
        feature_map: Optional[Dict[str, str]] = None,
    ) -> Tuple[Dict[str, List[str]], Dict[str, pd.DataFrame]]:
        """使用线程并行导出全部图表，并按原报告顺序汇总结果."""
        from ..core.viz import bin_plot, corr_plot, hist_plot, ks_plot, lift_plot, psi_plot

        plot_datasets = {key: self._primary_dataset_view(key) for key in self._datasets}
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        plot_groups = []
        task_labels = []

        def add_plot_group(label: str, group) -> None:
            plot_groups.append(group)
            task_labels.append(label)

        for ds_key, ds in plot_datasets.items():

            def render_model_group(ds_key=ds_key, ds=ds):
                group_paths: Dict[str, List[str]] = {}
                model_figs: List[str] = []
                tag = ds.label

                path = str(output_dir / f"bin_{_plot_filename_part(ds_key)}.png")
                try:
                    table = self.get_bin_table(ds_key, method=method, max_n_bins=max_n_bins, margins=True)
                    plot_data = table.iloc[:-1].reset_index(drop=True) if len(table) > 1 else table
                    figure = bin_plot(
                        plot_data,
                        desc="模型评分",
                        ending=f" {tag}",
                        save=path,
                        figsize=(12, 7),
                    )
                    _safe_close_plot_result(figure)
                    model_figs.append(path)
                except Exception as exc:
                    self._report_warning("生成模型评分分箱图失败 [数据集=%s, 文件=%s]: %s", tag, path, exc)

                if pd.Series(ds.y).nunique() == 2:
                    path = str(output_dir / f"ks_{_plot_filename_part(ds_key)}.png")
                    try:
                        figure = ks_plot(
                            ds.score,
                            ds.y,
                            title=f"{tag} KS曲线",
                            save=path,
                            figsize=(12, 7),
                            score_direction=self.score_direction,
                            sample_weight=self._metric_weight(ds_key),
                        )
                        _safe_close_plot_result(figure)
                        model_figs.append(path)
                    except Exception as exc:
                        self._report_warning("生成模型 KS 图失败 [数据集=%s, 文件=%s]: %s", tag, path, exc)

                    if show_lift:
                        path = str(output_dir / f"lift_{_plot_filename_part(ds_key)}.png")
                        try:
                            figure = lift_plot(
                                ds.y,
                                self._risk_values(ds.y_proba),
                                n_bins=min(20, len(ds.y)),
                                title=f"{tag} LIFT曲线",
                                sample_weight=self._metric_weight(ds_key),
                                save=path,
                                figsize=(12, 7),
                                **self.kwargs.get("binning_constraints", {}),
                            )
                            _safe_close_plot_result(figure)
                            model_figs.append(path)
                        except Exception as exc:
                            self._report_warning("生成模型 LIFT 图失败 [数据集=%s, 文件=%s]: %s", tag, path, exc)

                else:
                    self._report_not_applicable("模型 KS/LIFT 图", f"{tag} 的默认图表标签不足两个类别")

                path = str(output_dir / f"hist_{_plot_filename_part(ds_key)}.png")
                try:
                    figure = hist_plot(
                        ds.score,
                        y_true=ds.y,
                        title=f"{tag} 评分分布",
                        save=path,
                        figsize=(12, 7),
                    )
                    _safe_close_plot_result(figure)
                    model_figs.append(path)
                except Exception as exc:
                    self._report_warning("生成模型评分分布图失败 [数据集=%s, 文件=%s]: %s", tag, path, exc)

                if model_figs:
                    group_paths[f"model_{ds_key}"] = model_figs
                return group_paths, {}

            add_plot_group(f"模型图表:{ds.label}", render_model_group)

        contribution_table = self._get_model_input_table(compute_shap=False)
        if contribution_table["特征重要性%"].notna().any() and not self.explain_config["enabled"]:

            def render_contribution_group():
                group_paths: Dict[str, List[str]] = {}
                path = str(output_dir / "feature_contribution.png")
                try:
                    self._save_feature_contribution(contribution_table, path, feature_contribution_label_max_features)
                    group_paths["feature_contribution"] = [path]
                except Exception as exc:
                    self._report_warning("生成入模特征贡献图失败 [文件=%s]: %s", path, exc)
                return group_paths, {}

            add_plot_group("入模特征贡献图", render_contribution_group)

        top_features = self._ranked_features()
        correlation_features = self.get_features_corr().columns.tolist()
        if len(correlation_features) >= 2:

            def render_corr_group():
                group_paths: Dict[str, List[str]] = {}
                path = str(output_dir / "feature_corr.png")
                try:
                    figure = corr_plot(self.get_features_corr(), precomputed=True, annot=False, save=path)
                    _safe_close_plot_result(figure)
                    group_paths["feature_corr"] = [path]
                except Exception as exc:
                    self._report_warning("生成特征相关性图失败 [数据集=训练集, 文件=%s]: %s", path, exc)
                return group_paths, {}

            add_plot_group("特征相关性图", render_corr_group)

        ds_keys = list(plot_datasets.keys())
        shared = getattr(self, "_comparison_features", None)
        cached_plots = shared.get("plots") if shared is not None else None
        feature_names = top_features or self.feature_names
        render_batch = getattr(self, "_render_feature_batch", None)

        def feature_inputs(feature):
            columns = {}
            for ds_key, ds in plot_datasets.items():
                table = self.get_feature_bin_table(feature, ds_key, max_n_bins=max_n_bins, method=method, margins=True)
                columns[ds_key] = SimpleNamespace(X={feature: ds.X[feature]}, y=ds.y, label=ds.label, table=table, display_name=(feature_map or {}).get(feature, feature))
            return feature, columns, output_dir, self.kwargs.get("binning_constraints", {})

        def collect(result):
            files, frames, failures = result
            for message, args in failures:
                self._report_warning(message, *args)
            return files, frames

        if cached_plots is None and render_batch is None:
            for feature in feature_names:
                add_plot_group(f"特征图表:{feature}", lambda feature=feature: collect(_render_feature_plots(feature_inputs(feature))))

        if self._is_scorecard_model():

            def render_scorecard_group():
                group_paths: Dict[str, List[str]] = {}
                group_tables: Dict[str, pd.DataFrame] = {}
                lr_model = self._scorecard_lr_model()
                if lr_model is not None:
                    path = str(output_dir / "plot_weights.png")
                    try:
                        self._save_scorecard_weights(lr_model, path)
                        group_paths["model_weights"] = [path]
                    except Exception as exc:
                        self._report_warning("生成评分卡权重图失败 [文件=%s]: %s", path, exc)

                if len(ds_keys) >= 2:
                    path = str(output_dir / "score_psi.png")
                    try:
                        train_ds = plot_datasets[ds_keys[0]]
                        test_ds = plot_datasets[ds_keys[1]]
                        score_train = pd.Series(train_ds.score)
                        score_test = pd.Series(test_ds.score)
                        train_mask = score_train.notna()
                        test_mask = score_test.notna()
                        score_train = score_train[train_mask]
                        score_test = score_test[test_mask]
                        score_target = np.concatenate(
                            [
                                train_ds.y.to_numpy()[train_mask.to_numpy()],
                                test_ds.y.to_numpy()[test_mask.to_numpy()],
                            ]
                        )
                        score_psi = psi_plot(
                            score_train,
                            score_test,
                            y=score_target,
                            desc="模型评分",
                            save=path,
                            result=True,
                            plot=True,
                            figsize=(15, 8),
                        )
                        group_paths["score_psi"] = [path]
                        if isinstance(score_psi, pd.DataFrame):
                            group_tables["score_psi"] = score_psi
                    except Exception as exc:
                        self._report_warning("生成模型评分 PSI 图表失败 [文件=%s]: %s", path, exc)

                return group_paths, group_tables

            add_plot_group("评分卡图表", render_scorecard_group)

        rendered_groups = parallel_execute(
            _execute_plot_group,
            plot_groups,
            n_jobs=self.n_jobs,
            parallel_backend="threading",
            parallel_config={"batch_size": 1},
            task_labels=task_labels,
            default_backend="threading",
            preserve_exceptions=True,
        )

        paths: Dict[str, List[str]] = {}
        tables: Dict[str, pd.DataFrame] = {}
        for group_paths, group_tables in rendered_groups:
            paths.update(group_paths)
            tables.update(group_tables)
        if cached_plots is not None:
            paths.update(cached_plots[0])
            tables.update(cached_plots[1])
        else:
            if render_batch is not None:
                for result in render_batch(map(feature_inputs, feature_names), len(feature_names)):
                    files, frames = collect(result)
                    paths.update(files)
                    tables.update(frames)
            if shared is not None and not getattr(self, "report_warnings_", None):
                shared["plots"] = ({k: v for k, v in paths.items() if k.startswith("feat_")}, {k: v for k, v in tables.items() if k.startswith("feat_")})
        return paths, tables

    # ---------- 9. 模型摘要 ----------

    # 模型摘要默认展示的指标（每个指标横向展开到各数据集）
    _SUMMARY_METRICS = ["KS", "AUC", "样本数", "坏样本率"]

    @report_model_current
    def summary(self) -> pd.DataFrame:
        """模型核心指标摘要表（多层列：统计指标 × 数据集；行：逾期指标）.

        参考  :mod:`hscredit.report.rule_strategy`  中拒绝规则策略表的展示方式：
        列为「统计指标 × 数据集」两层表头，便于同一指标在各数据集上横向对比；
        行为不同逾期指标。 ``overdue`` + ``dpds`` 多标签模式下每个逾期标签独占一行，
        单标签模式下仅一行（行名为目标列名）。

        :return: 行索引为 ``逾期指标`` 、列为 ``(统计指标, 数据集)`` 两层表头的 DataFrame

        **参考样例**

        >>> report = ModelReport(model, datasets={'train': tr, 'test': te},
        ...                           overdue=['MOB1'], dpds=[7, 3, 0])
        >>> report.summary()  # 行: MOB1@7 / MOB1@3 / MOB1@0；列: (KS, 训练集) ...
        """
        if self._summary_cache is not None:
            return self._summary_cache.copy()

        # 数据集按传入顺序展示（dict 的 key / list 顺序 / 训练集→测试集→跨时间验证集）
        ds_keys = list(self._datasets)
        ds_labels = [self._datasets[k].label for k in ds_keys]

        if self._is_multi_label():
            targets = list(self._label_names)
            display_map = self._overdue_label_map(separator="@") if self._is_overdue_cfg() else {}
            index_labels = [display_map.get(t, t) for t in targets]
        else:
            targets = [None]
            index_labels = [self._target_name or "target"]

        rows: List[Dict[tuple, Any]] = []
        for target_name in targets:
            metrics = self.get_metrics(target_name).set_index("统计项")
            row: Dict[tuple, Any] = {}
            for ds_label in ds_labels:
                for metric_name in self._SUMMARY_METRICS:
                    row[(metric_name, ds_label)] = metrics.at[metric_name, ds_label]
                    if self.show_weighted_metrics and metric_name not in ("样本数", "坏样本率"):
                        row[(metric_name, f"{ds_label}（加权）")] = metrics.at[metric_name, f"{ds_label}（加权）"]
            rows.append(row)

        columns = pd.MultiIndex.from_tuples(
            [(metric, column) for metric in self._SUMMARY_METRICS for ds_label in ds_labels for column in ([ds_label, f"{ds_label}（加权）"] if self.show_weighted_metrics and metric not in ("样本数", "坏样本率") else [ds_label])],
            names=["统计指标", "数据集"],
        )
        index = pd.Index(index_labels, name="目标变量" if self.task_type_ == "regression" else "逾期指标")
        result = pd.DataFrame(rows, index=index, columns=columns)
        self._summary_cache = result.copy()
        return result

    # ---------- 10. 控制台输出 ----------

    def print_report(self, max_n_bins: int = 10, *, show_importance: bool = True, **kwargs) -> None:
        """在控制台打印模型快速评估报告。

        :param max_n_bins: 各数据集评分或预测分箱表的最大箱数。 默认 ``10``。
        :param show_importance: 是否计算并打印前十项特征重要性。
        :param kwargs: 兼容保留参数，当前实现不使用。
        :return: None；向标准输出打印性能、前十项重要性及分箱表。
        """
        is_multi = self._is_multi_label()
        labels_arg = self._label_names if is_multi else None

        print("=" * 72)
        print("模型评估快速报告")
        print("=" * 72)
        print("\n【模型性能指标】")
        if is_multi:
            # 多标签模式：逐逾期标签展示「统计指标 × 数据集」摘要表
            print(self.summary().to_string())
        else:
            print(self.get_metrics().to_string(index=False))

        if show_importance:
            importance = self.get_feature_importance(top_n=10)
            if not importance.empty:
                print("\n【Top 10 特征重要性】")
                print(importance.to_string())

        for ds_key, ds in self._datasets.items():
            print(f"\n【{ds.label}{'预测' if self.task_type_ == 'regression' else '评分'}分箱效果】")
            print(self.get_bin_table(ds_key, max_n_bins=max_n_bins, labels=labels_arg).to_string(index=False))
        print("\n" + "=" * 72)

    # ---------- 11. to_excel ----------

    def _precompute_excel_tables(
        self,
        *,
        max_n_bins: int,
        method: str,
        amount: Optional[str],
        date: Optional[str],
        show_importance: bool,
    ) -> None:
        """在创建绘图与工作簿对象前完成报告核心数据计算。"""
        self.summary()
        if self._is_multi_label():
            for label in self._label_names:
                self.get_metrics(label)
        else:
            self.get_metrics()
        if show_importance:
            self.get_features_describe()
        self.get_features_corr()

        labels_arg = self._label_names if self._is_multi_label() else None
        for dataset, ds in self._datasets.items():
            try:
                self.get_bin_table(
                    dataset,
                    method=method,
                    max_n_bins=max_n_bins,
                    margins=True,
                    labels=labels_arg,
                )
            except Exception as exc:
                raise RuntimeError(f"生成评分分箱失败 [数据集={ds.label}]") from exc
            if amount:
                try:
                    self.get_bin_table(
                        dataset,
                        method=method,
                        max_n_bins=max_n_bins,
                        amount=amount,
                        margins=True,
                        labels=labels_arg,
                    )
                except Exception as exc:
                    raise RuntimeError(f"生成金额口径评分分箱失败 [数据集={ds.label}, 金额字段={amount}]") from exc
        self._get_top_n_lift_table(labels=labels_arg)
        if amount:
            self._get_top_n_lift_table(amount=amount, labels=labels_arg)
        if date:
            self._get_monthly_metrics(date)
            self._get_monthly_psi_matrix(date)

        features = self._ranked_features()
        notify = getattr(self, "_feature_progress", None)
        for number, feature in enumerate(features, 1):
            if notify is not None and (number == 1 or number % 25 == 0 or number == len(features)):
                notify("特征分箱", number, len(features))
            for dataset, ds in self._datasets.items():
                try:
                    self.get_feature_bin_table(
                        feature,
                        dataset,
                        max_n_bins=max_n_bins,
                        method=method,
                        margins=True,
                        labels=labels_arg,
                    )
                except Exception as exc:
                    raise RuntimeError(f"生成特征有效性分箱失败 [特征={feature}, 数据集={ds.label}]") from exc
                if amount:
                    try:
                        self.get_feature_bin_table(
                            feature,
                            dataset,
                            max_n_bins=max_n_bins,
                            method=method,
                            margins=True,
                            amount=amount,
                            labels=labels_arg,
                        )
                    except Exception as exc:
                        raise RuntimeError(f"生成金额口径特征分箱失败 [特征={feature}, 数据集={ds.label}, 金额字段={amount}]") from exc

    @report_model_current
    def get_model_explanation(self) -> Dict[str, Any]:
        """返回按配置生成的解释，自动回退时仅计算全局特征重要性。"""
        if not self.explain_config["enabled"]:
            raise ValidationError("模型解释未启用，请设置 explain_config={'enabled': True}")
        if self._model_explanation_cache:
            return self._model_explanation_cache
        config = dict(self.explain_config)
        train = _model_input_frame(self.model, self._datasets[self._train_key].X, self.feature_names)
        features = list(train.columns)
        if config["dataset"] is not None:
            if config["data"] is not None:
                raise ValidationError("解释数据请在 dataset 和 data 中选择一种")
            selected_key = self._resolve_dataset_key(config["dataset"])
            config["data"] = self._datasets[selected_key].X[features]
        elif config["data"] is None:
            config["data"] = train
        elif isinstance(config["data"], pd.DataFrame):
            config["data"] = config["data"][features]
        if config["background_data"] is None:
            config["background_data"] = train
        elif isinstance(config["background_data"], pd.DataFrame):
            config["background_data"] = config["background_data"][features]
        if config["stability_mode"] == "refit":
            config["X_train"] = train if config["X_train"] is None else config["X_train"]
            config["y_train"] = self._datasets[self._train_key].y if config["y_train"] is None else config["y_train"]
            config["X_validation"] = config["data"] if config["X_validation"] is None else config["X_validation"]
        report_predict = None
        if self._auto_shap:
            if config["max_evals"] is None:
                config["max_evals"] = 2 * len(features) + 1
            if config["model_output"] == self._report_shap_output() and config["algorithm"] in ("auto", "permutation", "kernel"):
                if config["algorithm"] == "auto":
                    config["algorithm"] = "permutation"
                report_predict = self._calculate_prediction
        explanation = build_model_explanation(self.model, config, report_predict=report_predict, native_importance=self._get_raw_feature_importance())
        if "元信息" in explanation:
            explanation["元信息"]["解释数据集"] = self.explain_config["dataset"] or ("显式 data" if self.explain_config["data"] is not None else self._datasets[self._train_key].label)
        self._model_explanation_cache = explanation
        return explanation

    @report_model_current
    def get_shap_importance(self):
        """返回 SHAP 全局重要性及可用的原生重要性，两者分别保留尺度。

        缺少原生重要性时自动启用，也可用 explain_config={'enabled': True, 'scope': 'importance', 'dataset': '验证集'} 显式启用。
        排名依据平均绝对 SHAP 值；平均 SHAP 值保留正负方向，不是性能置换重要性。

        :return: 包含特征、平均绝对SHAP值、占比及平均SHAP值的 DataFrame。
        """
        from ._shap_importance_report import importance_table

        return importance_table(self)

    @report_model_current
    @report_inputs
    def to_excel(
        self,
        filepath: str,
        *,
        sheet="1-基本信息",
        max_n_bins: int = 10,
        method: str = "quantile",
        amount: Optional[str] = None,
        date: Optional[str] = None,
        freq: Optional[str] = None,
        group: Optional[str] = None,
        with_plots: bool = True,
        model_name: Optional[str] = None,
        project_desc: Optional[str] = None,
        feature_map: Optional[Dict[str, str]] = None,
        feature_info: Optional[pd.DataFrame] = None,
        show_lift: bool = True,
        show_importance: bool = True,
        feature_contribution_label_max_features: Optional[int] = 10,
        data_source: Optional[str] = None,
        loc_cols: Optional[Union[str, List[str]]] = None,
        mode: Optional[str] = None,
        return_result: bool = False,
        transactional: bool = False,
        include_sample_records: bool = True,
        training_sheet_index: Optional[int] = None,
    ) -> Union[str, ReportResult]:
        """事务性生成 Excel；失败时恢复派生缓存。

        默认按best_effort静默保留成功章节，仍返回原路径；strict拒绝缺失必需章节。
        return_result=True 返回 ReportResult，并在失败时保留结构化诊断。
        transactional=True 使用不可变版本目录＋完成清单统一发布Excel和图片，
        默认按strict检查；返回实际版本文件路径，不覆盖原filepath或旧版本。
        include_sample_records=False 不导出生产订单样例及逐行模型分数，章节标记为不适用；
        此开关不替代显式模型解释配置中对个体解释的选择。

        **参数补充**

        :param filepath: 输出 .xlsx 路径或 hscredit ExcelWriter；writer 仅写入，不保存或关闭。事务模式仅支持文件路径。
        :param sheet: 基本信息页名称或 openpyxl Worksheet，默认“1-基本信息”。
        :type filepath: str
        :param max_n_bins: 报告分箱数量，默认10；使用 hscredit 分箱器，不改变模型参数或预测。
        :type max_n_bins: int
        :param method: 报告分箱方法，默认 quantile；不是模型预测方法，预测方法在构造报告时配置。
        :type method: str
        :param amount: 默认值为 ``None`` 。金额字段名，启用金额口径分析；不等同于报告指标 sample_weight，若需金额加权指标须另行指定
        :type amount: Optional[str]
        :param date: 默认值为 ``None`` 。日期字段名，用于分月/分期分析；该列可保留在报告 DataFrame 中而不作为模型特征
        :type date: Optional[str]
        :param freq: 默认值为 ``None`` 。日期汇总频率，如 D、W、M、Q；None 根据日期跨度推断
        :type freq: Optional[str]
        :param group: 默认值为 ``None`` 。可选分组字段，用于分组样本量和坏样本率分析
        :type group: Optional[str]
        :param with_plots: 是否生成并插入图表，默认 True；False 只输出数据表，图形章节记为不适用。
        :type with_plots: bool
        :param model_name: 默认值为 ``None`` 。报告中展示的模型名称，None 使用模型类名
        :type model_name: Optional[str]
        :param project_desc: 默认值为 ``None`` 。项目说明文本，写入基本信息页，不参与训练
        :type project_desc: Optional[str]
        :param feature_map: 默认值为 ``None`` 。{字段名: 业务含义}，用于报告展示，不重命名模型真实输入字段
        :type feature_map: Optional[Dict[str, str]]
        :param feature_info: 默认值为 ``None`` 。可选特征部署信息 DataFrame，如变量来源与加工说明
        :type feature_info: Optional[pd.DataFrame]
        :param show_lift: 是否展示 LIFT 曲线，默认 True；与 with_plots 配合。
        :type show_lift: bool
        :param show_importance: 是否展示特征重要性，默认 True；算法无对应能力时在报告状态中说明。
        :type show_importance: bool
        :param feature_contribution_label_max_features: 贡献图最多标注的特征数，默认10；None 全部标注，0不标注。
        :type feature_contribution_label_max_features: Optional[int]
        :param data_source: 默认值为 ``None`` 。数据来源说明文本，用于报告基本信息
        :type data_source: Optional[str]
        :param loc_cols: 默认值为 ``None`` 。订单等定位字段名或列表，仅在输出逐行生产测试用例时使用
        :type loc_cols: Optional[Union[str, List[str]]]
        :param mode: strict 在必需章节失败时抛出 ReportGenerationError；best_effort 保留成功章节并记录失败。默认 best_effort；事务模式默认 strict。
        :type mode: Optional[str]
        :param return_result: 默认 False；to_excel 返回文件路径，auto_model_report 返回 ModelReport。True 改为返回 ReportResult，可检查 complete、status_table() 和 artifacts。
        :type return_result: bool
        :param transactional: 默认 False；True 将 Excel 与图片发布到独立版本目录，返回实际版本文件路径，不覆盖旧版本。
        :type transactional: bool
        :param include_sample_records: 是否输出少量部署测试用例。图分类报告在提供类别概率时一并输出难样本，每个分区的漏判、误报各最多 5 个。
        :type include_sample_records: bool
        :param training_sheet_index: 训练过程页编号；None 按启用章节自动选择 7 或 8，可指定未占用编号。

        **参考样例**

        >>> status = report.to_excel('output/模型报告.xlsx', mode='strict', return_result=True,
        ...                          with_plots=False, include_sample_records=False)
        >>> assert status.complete
        >>> files = status.artifacts
        """
        from ._training_process_report import process_sheet_name

        training_name = process_sheet_name(self, training_sheet_index)
        if not isinstance(include_sample_records, (bool, np.bool_)):
            raise ValueError("include_sample_records 必须为布尔值")
        if transactional:
            if not isinstance(filepath, (str, Path)) or not isinstance(sheet, str):
                raise ValueError("transactional=True 需要文件路径和工作表名称，不能传入 writer 或 Worksheet")
            options = dict(locals())
            for key in ("self", "filepath", "transactional", "process_sheet_name", "training_name"):
                options.pop(key)
            return self._to_excel_transactional(filepath, options)
        from .result import ReportGenerationError, ReportResult
        from tempfile import TemporaryDirectory
        from ._parameters import resolve_report_output, preserve_report_images, save_report_workbook

        requested_sheet = sheet if isinstance(sheet, str) else getattr(sheet, "title", None)
        supplements = self._supplementary_chapters(training_name, include_sample_records=include_sample_records)
        reserved_sheets = {"目录", "2-模型性能", "3-入模变量分析", "4-稳定性分析", "5-模型参数", "6-模型部署需求", "7-模型解释", training_name, *supplements}
        if requested_sheet in reserved_sheets:
            raise ValueError("sheet 与模型报告的其他章节重名，请为基本信息页使用不同名称")
        writer, worksheet, destination, owned = resolve_report_output(filepath, sheet, default="1-基本信息")
        temporary = TemporaryDirectory(prefix="hscredit-model-") if destination is None else None
        render_path = str(Path(temporary.name) / "模型.xlsx") if temporary is not None else destination

        result = ReportResult(mode=mode or "best_effort", metadata={"报告类型": "模型报告"})
        previous = getattr(self, "_execution_result", None)
        self._execution_result = result
        for warning in getattr(self, "report_warnings_", []):
            result.failure(warning["章节"], warning["说明"])
        for skipped in getattr(self, "report_skips_", []):
            result.skip(skipped["章节"], skipped["说明"])
        if result is not None:
            result.metadata["包含订单样例明细"] = bool(include_sample_records)
            result.plan("核心数据计算")
            result.current_section = "核心数据计算"
            result.plan("图形生成")
            if not with_plots:
                result.skip("图形生成", "with_plots=False")
            result.plan("生产订单测试用例")
            if not include_sample_records:
                result.skip("生产订单测试用例", "include_sample_records=False，未导出逐行订单及模型分数")

        def render_and_publish():
            self._to_excel_impl(
                render_path,
                _writer=writer,
                _sheet=worksheet,
                max_n_bins=max_n_bins,
                method=method,
                amount=amount,
                date=date,
                freq=freq,
                group=group,
                with_plots=with_plots,
                model_name=model_name,
                project_desc=project_desc,
                feature_map=feature_map,
                feature_info=feature_info,
                show_lift=show_lift,
                show_importance=show_importance,
                feature_contribution_label_max_features=feature_contribution_label_max_features,
                data_source=data_source,
                loc_cols=loc_cols,
                include_sample_records=include_sample_records,
                training_sheet_index=training_sheet_index,
            )
            for title, (_, render) in supplements.items():
                from ._model_layout import fit_report_titles

                result.current_section = f"工作表：{title}"
                result.plan(result.current_section)
                section = writer.get_sheet_by_name(title)
                render(writer, section, destination, with_plots, include_sample_records, loc_cols, result)
                fit_report_titles(section)
                result.success(f"工作表：{title}")
                result.ensure_publishable()
            contents_sheet = writer.workbook["目录"]
            if writer.workbook.index(contents_sheet) > writer.workbook.index(worksheet):
                writer.move_sheet(contents_sheet, index=writer.workbook.index(worksheet))
            if destination is not None:
                save_report_workbook(writer, destination, close=owned)
                result.artifacts.append({"类型": "Excel", "路径": destination, "完整": result.complete})
            else:
                result.metadata["写入工作簿"] = True
            return destination if destination is not None else writer

        try:
            path = self._run_cache_transaction(render_and_publish)
            return result if return_result else path
        except Exception as exc:
            if result is not None:
                result.failure(getattr(result, "current_section", "报告执行或发布"), f"{type(exc).__name__}: {exc}")
                if result.mode == "strict":
                    raise ReportGenerationError(f"模型报告未完成: {exc}", result) from exc
                if return_result:
                    return result
            raise
        finally:
            if temporary is not None:
                try:
                    preserve_report_images(writer)
                finally:
                    temporary.cleanup()
            if owned:
                writer.workbook.close()
            if result is not None:
                self.last_report_result_ = result
            self._execution_result = previous

    def _to_excel_transactional(self, filepath, options):
        """复用Skills层已验证的整批发布协议，不逐个覆盖正式图片。"""
        from ..utils.artifacts import ArtifactTransaction
        from .result import ReportGenerationError, ReportResult

        destination = Path(filepath).resolve()
        if destination.suffix.lower() != ".xlsx":
            raise ValueError("事务模型报告路径必须使用 .xlsx 后缀")
        options = dict(options)
        return_result = options.pop("return_result")
        mode = options.pop("mode") or "strict"
        result = ReportResult(mode=mode, metadata={"报告类型": "模型报告", "事务发布": True})

        def publish_bundle():
            nonlocal result
            with ArtifactTransaction({"directory": str(destination.parent), "name": destination.stem, "overwrite": True}) as transaction:
                staged = transaction.stage_path(destination.name)
                result = self.to_excel(str(staged), mode=mode, return_result=True, **options)
                if not staged.is_file():
                    raise ReportGenerationError("模型报告计算失败，未生成可发布工作簿", result)
                # 内层记录的只是暂存文件，不应暴露为已发布制品。
                result.artifacts = []
                workbook = transaction.publish(staged, destination.name, artifact_type="excel")
                assets = sorted(path for path in transaction.staging_dir.rglob("*") if path.is_file() and path != staged)
                for asset in assets:
                    transaction.publish(
                        asset,
                        str(asset.relative_to(transaction.staging_dir)),
                        artifact_type="image" if asset.suffix.lower() in {".png", ".jpg", ".jpeg", ".svg"} else "file",
                    )
                status_file = transaction.write_json(
                    "report-status.json",
                    {
                        "报告完整": result.complete,
                        "运行口径": result.metadata,
                        "章节": result.status_table().to_dict(orient="records"),
                    },
                )
                transaction.publish(status_file, "report-status.json", artifact_type="json")
            # 只有成功退出事务（完成清单已原子发布）才公布正式路径。
            result.metadata.update({"事务发布": True, "完成清单": str(transaction.manifest_path), "版本目录": str(transaction.run_dir)})
            result.artifacts = [{"类型": item["type"], "路径": item["path"], "完整": result.complete} for item in transaction.artifacts]
            self.last_report_result_ = result
            return result if return_result else workbook["path"]

        try:
            return self._run_cache_transaction(publish_bundle)
        except Exception as exc:
            if isinstance(exc, ReportGenerationError):
                result = exc.result
            result.artifacts = []
            result.failure("整批产物发布", f"{type(exc).__name__}: {exc}")
            self.last_report_result_ = result
            if return_result and mode == "best_effort":
                return result
            raise ReportGenerationError(f"模型报告整批发布失败: {exc}", result) from exc

    def _to_excel_impl(
        self,
        filepath: str,
        *,
        _writer=None,
        _sheet=None,
        max_n_bins: int = 10,
        method: str = "quantile",
        amount: Optional[str] = None,
        date: Optional[str] = None,
        freq: Optional[str] = None,
        group: Optional[str] = None,
        with_plots: bool = True,
        model_name: Optional[str] = None,
        project_desc: Optional[str] = None,
        feature_map: Optional[Dict[str, str]] = None,
        feature_info: Optional[pd.DataFrame] = None,
        show_lift: bool = True,
        show_importance: bool = True,
        feature_contribution_label_max_features: Optional[int] = 10,
        data_source: Optional[str] = None,
        loc_cols: Optional[Union[str, List[str]]] = None,
        include_sample_records: bool = True,
        training_sheet_index: Optional[int] = None,
    ) -> str:
        """生成多 Sheet 结构的 Excel 模型报告.

        Sheet 结构：

        - 目录

        - 1-基本信息（项目目标、样本统计、分月/分组分布）

        - 2-模型性能（指标、TOP n%、PSI矩阵、分箱效果）

        - 3-入模变量分析（重要性、相关性、逐特征分箱/KS/PSI）

        :param show_lift: 是否生成并插入 LIFT 曲线；LIFT 数值表始终保留
        :param show_importance: 是否显示入模变量重要性及分布汇总章节
        :param feature_contribution_label_max_features: 贡献图显示数据标签的最大特征数；默认 10，
            ``None`` 始终显示，0 始终隐藏

        :param loc_cols: 定位字段（订单号等），支持 str 或 List[str]，仅用于生产订单测试用例
        :param include_sample_records: 是否导出生产订单样例；False保留不适用说明，不写逐行数据
        """
        from ._training_process_report import process_sheet_name

        training_name = process_sheet_name(self, training_sheet_index)
        if self.task_type_ == "regression":
            from ._regression_model import export_excel

            options = dict(locals())
            options.pop("self")
            options.pop("filepath")
            return export_excel(self, filepath, options)
        from ..excel import ExcelWriter, dataframe2excel as _dataframe2excel

        def dataframe2excel(*args, **kwargs):
            """模型报告由大量小表组成，统一使用保样式快速写入。"""
            data = args[0] if args else kwargs.get("data")
            if isinstance(data, pd.DataFrame) and data.empty:
                for option in ("percent_cols", "custom_cols", "condition_cols", "color_cols", "centered_bar_cols"):
                    kwargs[option] = None
            worksheet = kwargs.get("sheet_name")
            worksheet_title = getattr(worksheet, "title", worksheet if isinstance(worksheet, str) else None)
            if worksheet_title == "2-模型性能":
                kwargs.setdefault("auto_width", True)
            # 展示精度留给单元格格式，保留用于复核和二次计算的实际数值。
            kwargs.setdefault("decimal", None)
            kwargs["speed"] = "fast"
            return _dataframe2excel(*args, **kwargs)

        self._precompute_excel_tables(
            max_n_bins=max_n_bins,
            method=method,
            amount=amount,
            date=date,
            show_importance=show_importance,
        )
        execution_result = getattr(self, "_execution_result", None)
        if execution_result is not None:
            execution_result.success("核心数据计算")
            for column, label in ((date, "日期字段"), (group, "分组字段"), (amount, "金额字段")):
                if column is not None:
                    missing = [ds.label for ds in self._datasets.values() if column not in ds.X.columns]
                    if missing:
                        execution_result.failure(label, f"请求字段 {column} 在以下数据集中缺失: {missing}")
        feature_contribution_label_max_features = self._validate_feature_contribution_label_limit(feature_contribution_label_max_features)
        model_name = model_name or self.model.__class__.__name__

        plot_paths: Dict[str, List[str]] = {}
        image_rows = []
        psi_tables: Dict[str, pd.DataFrame] = {}
        if with_plots:
            if execution_result is not None:
                execution_result.current_section = "图形生成"
            plot_dir = Path(filepath).parent / f"{Path(filepath).stem}_assets"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                plot_paths, psi_tables = self._export_plots(
                    plot_dir,
                    feature_map=feature_map,
                    max_n_bins=max_n_bins,
                    method=method,
                    amount=amount,
                    show_lift=show_lift,
                    feature_contribution_label_max_features=feature_contribution_label_max_features,
                )
            if execution_result is not None:
                missing_plots = [ds.label for key, ds in self._datasets.items() if not plot_paths.get(f"model_{key}")]
                if missing_plots:
                    execution_result.failure("图形生成", f"以下数据集未生成模型图: {missing_plots}")
                else:
                    execution_result.success("图形生成")

        if execution_result is not None:
            execution_result.current_section = "工作簿渲染"
        notify = getattr(self, "_feature_progress", None)
        if notify is not None:
            notify("写入工作簿")
        writer = _writer if _writer is not None else ExcelWriter()
        basic_sheet = _sheet if _sheet is not None else writer.get_sheet_by_name("1-基本信息")
        from ._excel_layout import adjust_report_title_merges as _adjust_report_title_merges

        def _insert_required_hyperlink(worksheet, cell, hyperlink: str, purpose: str) -> None:
            """插入报告导航链接；失败时保留明确上下文并终止不完整报告。"""
            try:
                writer.insert_hyperlink2sheet(worksheet, cell, hyperlink=hyperlink)
            except Exception as exc:
                coordinate = writer.get_cell_space(cell)
                raise RuntimeError(f"生成{purpose}失败 [工作表={worksheet.title}, 单元格={coordinate}, 目标={hyperlink}]") from exc

        # ============================================================
        # 目录 Sheet
        # ============================================================
        contents = pd.DataFrame(
            [
                {"序号": 1, "内容": basic_sheet.title, "备注": "项目目标、样本选取、样本坏率分布"},
                {"序号": 2, "内容": "2-模型性能", "备注": "模型效果、区分度、稳定性等内容"},
                {"序号": 3, "内容": "3-入模变量分析", "备注": "模型变量有效性及不同数据集分箱情况"},
                {"序号": 4, "内容": "4-稳定性分析", "备注": "评分分布、PSI、CSI等稳定性分析"},
                {"序号": 5, "内容": "5-模型参数", "备注": "模型选型、参数及评分卡配置"},
                {"序号": 6, "内容": "6-模型部署需求", "备注": "入模变量信息及测试用例"},
            ]
        )
        if self.explain_config["enabled"] and self.explain_config["scope"] == "full":
            contents.loc[len(contents)] = {
                "序号": 7,
                "内容": "7-模型解释",
                "备注": "SHAP贡献、解释稳定性、代表样本及原因码",
            }
        contents.loc[len(contents)] = {
            "序号": int(training_name.split("-")[0]),
            "内容": training_name,
            "备注": "预测口径、训练记录、曲线、参数搜索及最终重训",
        }
        from ._model_layout import write_model_contents

        for title, (description, _) in self._supplementary_chapters(training_name, include_sample_records=include_sample_records).items():
            contents.loc[len(contents)] = {"序号": int(title.split("-")[0]), "内容": title, "备注": description}
        write_model_contents(writer, contents, model_name)

        # ============================================================
        # 1-基本信息 Sheet
        # ============================================================
        ws = writer.get_sheet_by_name(basic_sheet.title)
        end_row, _ = writer.insert_value2sheet(ws, (2, 2), value="一、基本信息", style="header_middle")
        _insert_required_hyperlink(ws, (2, 2), hyperlink="#'目录'!B2", purpose="返回目录链接")

        # 1.1 项目目标
        end_row, _ = writer.insert_value2sheet(ws, (end_row + 2, 2), value="1、项目目标", style="header_middle", align={"horizontal": "left"})
        desc_text = project_desc or f"使用 {model_name} 模型进行信用风险评估"
        end_row, _ = writer.insert_value2sheet(
            ws,
            (end_row, 2),
            value=desc_text,
            style="middle",
            align={"horizontal": "left"},
        )

        # 1.2 数据样本描述
        end_row, _ = writer.insert_value2sheet(ws, (end_row + 2, 2), value="2、数据样本描述", style="header_middle", align={"horizontal": "left"})

        label_text = self._target_name or "TARGET"

        # ---- Step 2: 合并所有数据集，计算整体各逾期标签的逾期数据 ----
        # 如果有日期字段，先提取全局日期范围
        global_date_prefix = ""
        if date:
            all_dates = []
            for ds in self._datasets.values():
                if ds is not None and date in ds.X.columns:
                    all_dates.append(pd.to_datetime(ds.X[date]))
            if all_dates:
                all_dates_combined = pd.concat(all_dates, ignore_index=True).dropna()
                if not all_dates_combined.empty:
                    global_date_prefix = f"{all_dates_combined.min().strftime('%Y-%m-%d')} ~ " f"{all_dates_combined.max().strftime('%Y-%m-%d')}  "
        sample_interval = global_date_prefix if global_date_prefix else ""

        is_multi = self._is_multi_label()
        ds_keys_list = list(self._datasets.keys())
        dataset_labels = [self._datasets[k].label for k in ds_keys_list]

        # ---- Step 2: 整体样本描述（多标签时逐标签展示坏样本率） ----
        target_specific_totals = any(np.isnan(np.asarray(values, dtype=float)).any() for ds in self._datasets.values() for values in (ds.y_dict or {"target": ds.y}).values())
        overall_n = sum(len(self._datasets[k].y) for k in ds_keys_list)
        if target_specific_totals and not is_multi:
            overall_n = sum(int(np.isfinite(np.asarray(self._datasets[k].y, dtype=float)).sum()) for k in ds_keys_list)
        if overall_n > 0:
            if is_multi:
                display_labels = self._overdue_label_map(separator="@")
                label_parts = []
                for lbl in self._label_names:
                    all_y = np.concatenate([self._get_y(k, lbl) for k in ds_keys_list])
                    valid_y = all_y[np.isfinite(all_y)]
                    bad_rate = round(float(valid_y.mean()) * 100, 2) if len(valid_y) else 0.0
                    if target_specific_totals:
                        label_parts.append(f"{display_labels.get(lbl, lbl)}: 样本数 {len(valid_y)}, 坏样本率 {bad_rate}%")
                    else:
                        label_parts.append(f"{display_labels.get(lbl, lbl)}: {bad_rate}%")
                overall_desc = ", ".join(label_parts)
                if not target_specific_totals:
                    overall_desc = f"样本数: {overall_n}, " + overall_desc
            else:
                overall_bad = int(sum(int(self._datasets[k].y.sum()) for k in ds_keys_list))
                overall_bad_rate = overall_bad / overall_n * 100
                overall_desc = f"样本数: {overall_n}, " f"{label_text}: {round(overall_bad_rate, 2)}%"
        else:
            overall_desc = ""

        # ---- Step 3: 固定描述行 ----
        data_source_str = data_source if data_source else ""
        fixed_rows: List[Dict[str, Any]] = [
            {"统计项": "样本区间", "统计内容": sample_interval or ""},
            {"统计项": "整体样本", "统计内容": overall_desc},
            {"统计项": "模型名称", "统计内容": model_name or ""},
            {"统计项": "取样逻辑", "统计内容": project_desc or ""},
            {"统计项": "数据源", "统计内容": data_source_str},
        ]
        # ---- Step 4: 各数据集描述行（与整体样本同一张表，多标签逐标签展示坏样本率） ----
        ds_rows: List[Dict[str, Any]] = []
        for ds_key, ds_label in zip(ds_keys_list, dataset_labels):
            n_samples = len(self._datasets[ds_key].y)
            if target_specific_totals and not is_multi:
                n_samples = int(np.isfinite(np.asarray(self._datasets[ds_key].y, dtype=float)).sum())
            if is_multi:
                display_labels = self._overdue_label_map(separator="@")
                label_parts = []
                for lbl in self._label_names:
                    y_values = np.asarray(self._get_y(ds_key, lbl), dtype=float)
                    valid_y = y_values[np.isfinite(y_values)]
                    bad_rate = round(float(valid_y.mean()) * 100, 2) if len(valid_y) else 0.0
                    if target_specific_totals:
                        label_parts.append(f"{display_labels.get(lbl, lbl)}: 样本数 {len(valid_y)}, 坏样本率 {bad_rate}%")
                    else:
                        label_parts.append(f"{display_labels.get(lbl, lbl)}: {bad_rate}%")
                content = ", ".join(label_parts)
                if not target_specific_totals:
                    content = f"样本数: {n_samples}, " + content
            else:
                bad_rate = round(float(self._datasets[ds_key].y.mean()) * 100, 2)
                content = f"样本数: {n_samples}, {label_text}: {bad_rate}%"
            ds_rows.append({"统计项": ds_label, "统计内容": content})

        from ._model_protocol import label_configuration_table

        desc_df = pd.DataFrame(fixed_rows + ds_rows).rename(columns={"统计项": "配置项", "统计内容": "配置值"})
        desc_df = pd.concat([desc_df, label_configuration_table(self)], ignore_index=True)
        end_row, _ = dataframe2excel(
            desc_df,
            writer,
            sheet_name=ws,
            start_row=end_row + 1,
            left_cols=["配置项", "配置值"],
        )

        # 1.3 数据样本统计
        end_row, _ = writer.insert_value2sheet(ws, (end_row + 2, 2), value="3、数据样本统计", style="header_middle", align={"horizontal": "left"})
        ds_keys_list = list(self._datasets.keys())
        dataset_labels = [self._datasets[k].label for k in ds_keys_list]

        y_maps = [({label: self._get_y(ds_key, label) for label in self._label_names} if is_multi else {label_text: self._get_y(ds_key)}) for ds_key in ds_keys_list]
        stat_df, stat_pct_cols = build_sample_stats_table(
            dataset_labels,
            y_maps,
            self._label_names if is_multi else [label_text],
            display_labels=self._overdue_label_map(separator="@") if is_multi else None,
            flat_total_col="样本数",
            n_jobs=self.n_jobs,
            parallel_backend=self.parallel_backend,
            parallel_config=self.parallel_config,
            target_specific_totals=target_specific_totals,
        )
        if is_multi:
            stat_start_row = end_row + 1
            end_row, _ = dataframe2excel(
                stat_df,
                writer,
                sheet_name=ws,
                start_row=stat_start_row,
                index=True,
                percent_cols=stat_pct_cols,
            )
        else:
            end_row, _ = dataframe2excel(stat_df, writer, sheet_name=ws, start_row=end_row + 1, percent_cols=stat_pct_cols)

        # 1.4 样本分布情况
        freq_label_map = {"D": "日", "W": "周", "M": "月", "Q": "季度", "Y": "年", "ME": "月", "QE": "季度", "YE": "年"}
        if date or group:
            end_row, _ = writer.insert_value2sheet(ws, (end_row + 2, 2), value="4、样本分布情况", style="header_middle", align={"horizontal": "left"})

            def _write_distribution(group_of_ds, title: str):
                """构建并写入一张「数据集 × 数据分组」的分布表（数据集逐段堆叠）。

                :param group_of_ds: 函数 (ds_key, ds) -> 分组值序列(与 ds.y 等长) 或 None
                """
                distribution_dataset_labels: List[str] = []
                distribution_y_maps: List[Dict[str, Any]] = []
                group_values: List[Any] = []
                for ds_key, ds_label in zip(ds_keys_list, dataset_labels):
                    ds = self._datasets[ds_key]
                    gvals = group_of_ds(ds_key, ds)
                    if gvals is None:
                        continue
                    distribution_dataset_labels.append(ds_label)
                    group_values.append(gvals)
                    distribution_y_maps.append({label: self._get_y(ds_key, label) for label in self._label_names} if is_multi else {label_text: self._get_y(ds_key)})
                if not distribution_y_maps:
                    return
                dist_df, pct = build_group_distribution_table(
                    distribution_dataset_labels,
                    distribution_y_maps,
                    group_values,
                    self._label_names if is_multi else [label_text],
                    display_labels=self._overdue_label_map(separator="@") if is_multi else None,
                    n_jobs=self.n_jobs,
                    parallel_backend=self.parallel_backend,
                    parallel_config=self.parallel_config,
                    target_specific_totals=target_specific_totals,
                )
                # 分组值逐行保留，尤其不能将不同数据集交界处的同月值合并。
                if not isinstance(dist_df.columns, pd.MultiIndex):
                    dist_df = dist_df.reset_index()
                result = dataframe2excel(
                    dist_df,
                    writer,
                    sheet_name=ws,
                    title=title,
                    start_row=end_row + 1,
                    index=False,
                    merge=True,
                    merge_column=["数据集"],
                    percent_cols=pct,
                )
                return result

            # 时间分布
            if date:
                try:
                    resolved_freq = normalize_freq(freq or "M")
                except ValueError as exc:
                    self._report_warning("日期频率 %s 无效，回退为月频: %s", freq, exc)
                    resolved_freq = "M"
                period_col_name = freq_label_map.get(frequency_name(resolved_freq).split("-")[0], frequency_name(resolved_freq))

                def _period_of(ds_key, ds, _freq=resolved_freq):
                    if date not in ds.X.columns:
                        return None
                    dates = pd.to_datetime(ds.X[date])
                    return date_groups(dates, _freq).to_numpy()

                ret = _write_distribution(_period_of, title=f"{period_col_name}度分布")
                if ret is not None:
                    end_row, _ = ret

            # 分组分布
            if group:

                def _group_of(ds_key, ds):
                    if group not in ds.X.columns:
                        return None
                    return ds.X[group].values

                ret = _write_distribution(_group_of, title=f"{group}分布")
                if ret is not None:
                    end_row, _ = ret

        # ============================================================
        # 2-模型性能 Sheet
        # ============================================================
        ws = writer.get_sheet_by_name("2-模型性能")
        end_row, _ = writer.insert_value2sheet(ws, (2, 2), value="二、模型性能评估", style="header_middle")
        _insert_required_hyperlink(ws, (2, 2), hyperlink="#'目录'!B2", purpose="返回目录链接")

        section_idx = 1

        # 2.1 性能指标
        end_row, _ = writer.insert_value2sheet(
            ws,
            (end_row + 2, 2),
            value=f"{section_idx}、{self._performance_title}",
            style="header_middle",
            align={"horizontal": "left"},
        )
        if is_multi:
            metrics = pd.concat([self.get_metrics(label).set_index("统计项") for label in self._label_names], keys=self._label_names, axis=1)
            metrics.columns.names = ["统计项", "统计指标"]
            metrics.index.name = "统计指标"
        else:
            metrics = self.get_metrics().set_index("统计项")
        metrics = metrics.rename(index={"样本数": "样本总数"})
        first_metric_row = end_row + 1 + metrics.columns.nlevels
        end_row, _ = dataframe2excel(
            metrics,
            writer,
            sheet_name=ws,
            start_row=end_row + 1,
            index=True,
            percent_rows=["KS", "AUC", "坏样本率"],
            color_rows=["KS"],
            custom_rows=["样本总数"],
            custom_format="#,##0",
        )
        # 既有四位小数展示由 Excel 格式控制，不把单元格数值截成四位。
        for row in ws.iter_rows(min_row=first_metric_row, max_row=first_metric_row + len(metrics) - 1, min_col=3, max_col=2 + len(metrics.columns)):
            for cell in row:
                if cell.data_type == "n" and cell.number_format == "General":
                    cell.number_format = "0.0000"
        section_idx += 1

        # 2.2 分月模型效果
        if date:
            monthly_metrics = self._get_monthly_metrics(date)
            if not monthly_metrics.empty:
                end_row, _ = writer.insert_value2sheet(
                    ws,
                    (end_row + 2, 2),
                    value=f"{section_idx}、分月模型效果" + (f"（{self._label_names[0]}）" if is_multi else ""),
                    style="header_middle",
                    align={"horizontal": "left"},
                )
                end_row, _ = dataframe2excel(
                    monthly_metrics,
                    writer,
                    sheet_name=ws,
                    start_row=end_row + 1,
                    percent_cols=["坏样本率", "KS", "AUC"],
                    color_cols=["KS"],
                )
                section_idx += 1

        # 2.3 模型尾部区分能力
        end_row, _ = writer.insert_value2sheet(
            ws,
            (end_row + 2, 2),
            value=f"{section_idx}、模型尾部区分能力（TOP n%）",
            style="header_middle",
            align={"horizontal": "left"},
        )
        from openpyxl.utils import get_column_letter

        # 章节标题下留一整行，口径标题、表头和数据从下一行连续写入。
        table_start = end_row + 1
        start_col = 2
        for basis, weight in ([("订单口径", None), ("金额口径", amount)] if amount else [(None, None)]):
            lift_table = self._get_top_n_lift_table(amount=weight, labels=self._label_names if is_multi else None)
            with_index = isinstance(lift_table.columns, pd.MultiIndex)
            header_start = table_start
            if basis:
                width = len(lift_table.columns) + (lift_table.index.nlevels if with_index else 0)
                header_start, _ = writer.insert_value2sheet(
                    ws,
                    (table_start, start_col),
                    value=basis,
                    style="header",
                    end_space=(table_start, start_col + width - 1),
                )
            end_row, next_col = dataframe2excel(
                lift_table,
                writer,
                sheet_name=ws,
                start_row=header_start,
                start_col=start_col,
                index=with_index,
                percent_cols=["TOP 1%", "TOP 3%", "TOP 5%", "TOP 10%", "TOTAL"],
            )
            start_col = next_col + 1
        filter_row = end_row - len(lift_table) - 1
        writer.add_auto_filter(ws, f"B{filter_row}:{get_column_letter(next_col - 1)}{end_row - 1}")
        section_idx += 1

        # 2.4 分月PSI矩阵
        if date:
            psi_matrix = self._get_monthly_psi_matrix(date)
            if not psi_matrix.empty:
                end_row, _ = writer.insert_value2sheet(
                    ws,
                    (end_row + 2, 2),
                    value=f"{section_idx}、分月对比PSI",
                    style="header_middle",
                    align={"horizontal": "left"},
                )
                end_row, _ = dataframe2excel(
                    psi_matrix,
                    writer,
                    sheet_name=ws,
                    start_row=end_row + 1,
                    index=True,
                    percent_cols=list(psi_matrix.columns),
                    decimal=None,
                )
                section_idx += 1

        # 2.5 各数据集评分排序性
        for ds_key, ds in self._datasets.items():
            tag = ds.label
            end_row, _ = writer.insert_value2sheet(
                ws,
                (end_row + 2, 2),
                value=f"{section_idx}、{tag}评分排序性",
                style="header_middle",
                align={"horizontal": "left"},
            )

            figs = plot_paths.get(f"model_{ds_key}", [])

            # 先插入图表（同一行、左右排列，避免 figures 参数导致标题与分箱表之间出现图）
            img_start_row = end_row + 1
            current_col = 2
            max_img_end_row = img_start_row
            row_images = []
            for fig in figs:
                try:
                    img_end_row, _ = writer.insert_pic2sheet(ws, fig, (img_start_row, current_col), figsize=(500, 300))
                    row_images.append(ws._images[-1])
                    current_col = _next_image_col(ws, current_col, 500)
                    max_img_end_row = max(max_img_end_row, img_end_row)
                except Exception as exc:
                    self._report_warning("插入可选图表失败 [工作表=%s, 文件=%s]: %s", ws.title, fig, exc)
            if figs:
                end_row = max_img_end_row
                image_rows.append((ws, row_images))

            if is_multi:
                # 订单与金额分箱并列展示，各自保留请求的标签布局。
                if amount:
                    order_table = self.get_bin_table(
                        ds_key,
                        method=method,
                        max_n_bins=max_n_bins,
                        margins=True,
                        labels=self._label_names,
                    )
                    amount_table = self.get_bin_table(
                        ds_key,
                        method=method,
                        max_n_bins=max_n_bins,
                        amount=amount,
                        margins=True,
                        labels=self._label_names,
                    )
                    # 从 MultiIndex 列中提取百分位列
                    pct_cols = [c for c in order_table.columns if (c[1] if isinstance(c, tuple) else c) in self._PERCENT_COLS]
                    cond_cols = [c for c in order_table.columns if (c[1] if isinstance(c, tuple) else c) in self._CONDITION_COLS]
                    amt_pct = [c for c in amount_table.columns if (c[1] if isinstance(c, tuple) else c) in self._PERCENT_COLS]
                    amt_cond = [c for c in amount_table.columns if (c[1] if isinstance(c, tuple) else c) in self._CONDITION_COLS]
                    order_start_row = end_row + 1
                    order_end_row, order_end_col = dataframe2excel(
                        order_table,
                        writer,
                        sheet_name=ws,
                        title=f"{tag} 订单口径",
                        start_row=order_start_row,
                        start_col=2,
                        percent_cols=pct_cols,
                        **_report_color_styles(cond_cols),
                    )
                    amount_end_row, _ = dataframe2excel(
                        amount_table,
                        writer,
                        sheet_name=ws,
                        title=f"{tag} 金额口径",
                        start_row=order_start_row,
                        start_col=order_end_col + 1,
                        percent_cols=amt_pct,
                        **_report_color_styles(amt_cond),
                    )
                    end_row = max(order_end_row, amount_end_row)
                else:
                    order_table = self.get_bin_table(
                        ds_key,
                        method=method,
                        max_n_bins=max_n_bins,
                        margins=True,
                        labels=self._label_names,
                    )
                    pct_cols = [c for c in order_table.columns if (c[1] if isinstance(c, tuple) else c) in self._PERCENT_COLS]
                    cond_cols = [c for c in order_table.columns if (c[1] if isinstance(c, tuple) else c) in self._CONDITION_COLS]
                    end_row, _ = dataframe2excel(
                        order_table,
                        writer,
                        sheet_name=ws,
                        title=f"{tag} 评分有效性",
                        start_row=end_row + 1,
                        percent_cols=pct_cols,
                        **_report_color_styles(cond_cols),
                    )
            elif amount:
                # 订单口径和金额口径左右并排（参考3-入模变量分析的分箱表布局）
                order_table = self.get_bin_table(ds_key, method=method, max_n_bins=max_n_bins, margins=True)
                order_start_row = end_row + 1
                pct_cols = [c for c in self._PERCENT_COLS if c in order_table.columns]
                cond_cols = [c for c in self._CONDITION_COLS if c in order_table.columns]
                order_end_row, order_end_col = dataframe2excel(
                    order_table,
                    writer,
                    sheet_name=ws,
                    title=f"{tag} 订单口径",
                    start_row=order_start_row,
                    start_col=2,
                    percent_cols=pct_cols,
                    **_report_color_styles(cond_cols),
                )
                try:
                    amount_table = self.get_bin_table(ds_key, method=method, max_n_bins=max_n_bins, amount=amount, margins=True)
                    amt_pct = [c for c in self._PERCENT_COLS if c in amount_table.columns]
                    amt_cond = [c for c in self._CONDITION_COLS if c in amount_table.columns]
                    amount_end_row, _ = dataframe2excel(
                        amount_table,
                        writer,
                        sheet_name=ws,
                        title=f"{tag} 金额口径",
                        start_row=order_start_row,
                        start_col=order_end_col + 1,
                        percent_cols=amt_pct,
                        **_report_color_styles(amt_cond),
                    )
                    end_row = max(order_end_row, amount_end_row)
                except Exception as exc:
                    raise RuntimeError(f"生成金额口径评分分箱失败 [数据集={tag}, 金额字段={amount}]") from exc
            else:
                order_table = self.get_bin_table(ds_key, method=method, max_n_bins=max_n_bins, margins=True)
                pct_cols = [c for c in self._PERCENT_COLS if c in order_table.columns]
                cond_cols = [c for c in self._CONDITION_COLS if c in order_table.columns]
                end_row, _ = dataframe2excel(
                    order_table,
                    writer,
                    sheet_name=ws,
                    title=f"{tag} 评分有效性",
                    start_row=end_row + 1,
                    percent_cols=pct_cols,
                    **_report_color_styles(cond_cols),
                )
            section_idx += 1

        # ============================================================
        # ============================================================
        # 3-入模变量分析 Sheet
        # ============================================================
        ws = writer.get_sheet_by_name("3-入模变量分析")
        end_row, _ = writer.insert_value2sheet(ws, (2, 2), value="三、入模变量分析", style="header_middle")
        _insert_required_hyperlink(ws, (2, 2), hyperlink="#'目录'!B2", purpose="返回目录链接")

        if show_importance and self.explain_config["enabled"]:
            from ._shap_importance_report import write_importance

            shap_heading_row = end_row + 2
            end_row = write_importance(self, writer, ws, shap_heading_row, filepath, with_plots, label_max_features=feature_contribution_label_max_features)
        feature_section = 2 if show_importance and self.explain_config["enabled"] else 1
        feature_name_col: Optional[int] = None
        features_summary_rows: Dict[str, int] = {}
        if show_importance:
            # 3.1 入模变量重要性及分布情况
            end_row, _ = writer.insert_value2sheet(
                ws,
                (end_row + 2, 2),
                value=f"{feature_section}、入模变量重要性及分布情况",
                style="header_middle",
                align={"horizontal": "left"},
            )
            features_summary = self._get_features_summary()
            if "特征名" not in features_summary.columns:
                index_name = features_summary.index.name or "index"
                features_summary = features_summary.reset_index().rename(columns={index_name: "特征名"})
            contribution = self._get_model_input_table().set_index("入参字段")
            if contribution["特征重要性"].notna().any():
                features_summary = features_summary.drop(columns=["特征重要性", "特征重要性%", "累积特征重要性%"], errors="ignore")
                for position, name in enumerate(("特征重要性", "特征重要性%", "累积特征重要性%"), 1):
                    features_summary.insert(position, name, features_summary["特征名"].map(contribution[name]))
            if feature_map:
                features_summary = features_summary.copy(deep=False)
                features_summary.insert(1, "中文名称", features_summary["特征名"].map(feature_map).fillna(""))
            features_summary_start_row = end_row + 1
            end_row, _ = _write_feature_summary(
                features_summary,
                writer,
                ws,
                start_row=features_summary_start_row,
                speed="fast",
                left_cols=[0],
                **_report_color_styles(["特征重要性%", "IV", "KS"]),
            )
            feature_name_col = 2 + features_summary.columns.get_loc("特征名")
            features_summary_rows = {str(feat): features_summary_start_row + features_summary.columns.nlevels + position for position, feat in enumerate(features_summary["特征名"])}
            feature_section += 1

        # 入模变量相关性
        end_row, _ = writer.insert_value2sheet(
            ws,
            (end_row + 2, 2),
            value=f"{feature_section}、入模变量相关性",
            style="header_middle",
            align={"horizontal": "left"},
        )
        corr_df = self.get_features_corr()
        corr_figs = plot_paths.get("feature_corr", [])
        end_row, _ = dataframe2excel(
            corr_df,
            writer,
            sheet_name=ws,
            start_row=end_row + 1,
            percent_cols=corr_df.columns.tolist(),
            index=True,
            figures=corr_figs,
            right_cols=[0],
        )
        feature_section += 1

        # 入模变量有效性分析
        effectiveness_section = feature_section
        end_row, _ = writer.insert_value2sheet(
            ws,
            (end_row + 2, 2),
            value=f"{effectiveness_section}、入模变量有效性分析",
            style="header_middle",
            align={"horizontal": "left"},
        )

        feature_list = self._ranked_features()
        ds_keys_list = list(self._datasets.keys())

        for i, feat in enumerate(feature_list):
            feature_title_row = end_row + 2
            meaning = (feature_map or {}).get(feat)
            display_name = f"{feat}（{meaning}）" if meaning and meaning != feat else feat
            end_row, _ = writer.insert_value2sheet(
                ws,
                (feature_title_row, 2),
                value=f"{effectiveness_section}.{i + 1}、{display_name} 有效性分析",
                style="header_middle",
                align={"horizontal": "left"},
            )

            summary_row = features_summary_rows.get(str(feat))
            if summary_row is not None and feature_name_col is not None:
                _insert_required_hyperlink(
                    ws,
                    (summary_row, feature_name_col),
                    hyperlink=f"#'{ws.title}'!B{feature_title_row}",
                    purpose=f"特征导航链接 [特征={feat}]",
                )
                _insert_required_hyperlink(
                    ws,
                    (feature_title_row, 2),
                    hyperlink=f"#'{ws.title}'!{writer.get_cell_space((summary_row, feature_name_col))}",
                    purpose=f"特征返回链接 [特征={feat}]",
                )

            # 插入图表（同一行、左右排列，避免 figures 参数导致标题与分箱表之间出现图）
            bin_figs = plot_paths.get(f"feat_bin_{feat}", [])
            hist_figs = plot_paths.get(f"feat_hist_{feat}", [])
            all_figs = bin_figs + hist_figs
            img_start_row = end_row + 1
            current_col = 2
            max_img_end_row = img_start_row
            row_images = []
            for fig in all_figs:
                try:
                    img_end_row, _ = writer.insert_pic2sheet(ws, fig, (img_start_row, current_col), figsize=(500, 300))
                    row_images.append(ws._images[-1])
                    current_col = _next_image_col(ws, current_col, 500)
                    max_img_end_row = max(max_img_end_row, img_end_row)
                except Exception as exc:
                    self._report_warning("插入可选图表失败 [工作表=%s, 文件=%s]: %s", ws.title, fig, exc)
            if all_figs:
                end_row = max_img_end_row  # 跳过图片占用的所有行，避免重叠
                image_rows.append((ws, row_images))

            # 每个数据集分别输出；多标签仅改变表头，不改变数据集粒度。
            for ds_key, ds in self._datasets.items():
                try:
                    labels_arg = self._label_names if is_multi else None
                    ft = self.get_feature_bin_table(
                        feat,
                        ds_key,
                        max_n_bins=max_n_bins,
                        method=method,
                        margins=True,
                        labels=labels_arg,
                    )
                    ft_pct = [c for c in ft.columns if c[-1] in self._PERCENT_COLS] if isinstance(ft.columns, pd.MultiIndex) else [c for c in self._PERCENT_COLS if c in ft.columns]
                    ft_cond = [c for c in ft.columns if c[-1] in self._CONDITION_COLS] if isinstance(ft.columns, pd.MultiIndex) else [c for c in self._CONDITION_COLS if c in ft.columns]

                    if amount:
                        table_start = end_row + 1
                        order_end_row, order_end_col = dataframe2excel(
                            ft,
                            writer,
                            sheet_name=ws,
                            title=f"{ds.label} 订单口径",
                            start_row=table_start,
                            start_col=2,
                            percent_cols=ft_pct,
                            **_report_color_styles(ft_cond),
                        )
                        ft_amt = self.get_feature_bin_table(
                            feat,
                            ds_key,
                            max_n_bins=max_n_bins,
                            method=method,
                            margins=True,
                            amount=amount,
                            labels=labels_arg,
                        )
                        amt_pct = [c for c in ft_amt.columns if c[-1] in self._PERCENT_COLS] if isinstance(ft_amt.columns, pd.MultiIndex) else [c for c in self._PERCENT_COLS if c in ft_amt.columns]
                        amt_cond = [c for c in ft_amt.columns if c[-1] in self._CONDITION_COLS] if isinstance(ft_amt.columns, pd.MultiIndex) else [c for c in self._CONDITION_COLS if c in ft_amt.columns]
                        amount_end_row, _ = dataframe2excel(
                            ft_amt,
                            writer,
                            sheet_name=ws,
                            title=f"{ds.label} 金额口径",
                            start_row=table_start,
                            start_col=order_end_col + 1,
                            percent_cols=amt_pct,
                            **_report_color_styles(amt_cond),
                        )
                        end_row = max(order_end_row, amount_end_row)
                    else:
                        end_row, _ = dataframe2excel(
                            ft,
                            writer,
                            sheet_name=ws,
                            title=ds.label,
                            start_row=end_row + 1,
                            percent_cols=ft_pct,
                            **_report_color_styles(ft_cond),
                        )
                except Exception as exc:
                    raise RuntimeError(f"生成特征有效性分箱表失败 [特征={feat}, 数据集={ds.label}]") from exc

            # PSI 图表和数据表
            psi_fig_paths = plot_paths.get(f"feat_psi_{feat}", [])
            psi_df = psi_tables.get(f"feat_psi_{feat}")
            if psi_fig_paths:
                for fig_path in psi_fig_paths:
                    try:
                        end_row, _ = writer.insert_pic2sheet(ws, fig_path, (end_row + 1, 2), figsize=(500, 300))
                    except Exception as exc:
                        self._report_warning(
                            "插入可选图表失败 [工作表=%s, 文件=%s]: %s",
                            ws.title,
                            fig_path,
                            exc,
                        )
            if isinstance(psi_df, pd.DataFrame) and not psi_df.empty:
                psi_percent_cols = [column for column in psi_df.columns if "占比" in str(column) or "样本率" in str(column) or str(column) in {"实际% - 预期%", "分档PSI值", "总体PSI值"}]
                psi_condition_cols = [column for column in psi_df.columns if str(column) in {"实际% - 预期%", "分档PSI值"}]
                end_row, _ = dataframe2excel(
                    psi_df,
                    writer,
                    sheet_name=ws,
                    title="PSI稳定性分析",
                    start_row=end_row + 1,
                    percent_cols=psi_percent_cols,
                    **_report_color_styles(psi_condition_cols),
                )

        # ============================================================
        # 特征分箱和 PSI 表共用列。全部完成后只计算一次宽度，随后按最终列宽定位图片。
        writer.adjust_columns_width(ws, start_col=2, end_col=ws.max_column)

        # 4-稳定性分析 Sheet
        # ============================================================
        ws = writer.get_sheet_by_name("4-稳定性分析")
        end_row, _ = writer.insert_value2sheet(ws, (2, 2), value="四、模型稳定性分析", style="header_middle")
        _insert_required_hyperlink(ws, (2, 2), hyperlink="#'目录'!B2", purpose="返回目录链接")

        stab_section = 1

        # 4.1 评分分布统计
        end_row, _ = writer.insert_value2sheet(
            ws,
            (end_row + 2, 2),
            value=f"{stab_section}、评分分布统计",
            style="header_middle",
            align={"horizontal": "left"},
        )
        score_dist_rows: List[Dict[str, Any]] = []
        for ds_key, ds in self._datasets.items():
            sc = ds.score
            row: Dict[str, Any] = {"数据集": ds.label}
            row["样本数"] = len(sc)
            row["均值"] = float(np.nanmean(sc))
            row["标准差"] = float(np.nanstd(sc))
            row["最小值"] = float(np.nanmin(sc))
            row["25%分位"] = float(np.nanpercentile(sc, 25))
            row["中位数"] = float(np.nanpercentile(sc, 50))
            row["75%分位"] = float(np.nanpercentile(sc, 75))
            row["最大值"] = float(np.nanmax(sc))
            score_dist_rows.append(row)
        score_dist_df = pd.DataFrame(score_dist_rows)
        end_row, _ = dataframe2excel(
            score_dist_df,
            writer,
            sheet_name=ws,
            start_row=end_row + 1,
        )
        stab_section += 1

        # 4.2 评分PSI矩阵（数据集两两对比）
        if len(self._datasets) >= 2:
            from ..core.metrics import psi as _psi

            end_row, _ = writer.insert_value2sheet(
                ws,
                (end_row + 2, 2),
                value=f"{stab_section}、评分PSI对比矩阵",
                style="header_middle",
                align={"horizontal": "left"},
            )
            ds_keys_list = list(self._datasets.keys())
            labels = [self._datasets[k].label for k in ds_keys_list]
            psi_matrix = pd.DataFrame(np.nan, index=labels, columns=labels)
            for i, k1 in enumerate(ds_keys_list):
                for j, k2 in enumerate(ds_keys_list):
                    if i == j:
                        psi_matrix.iloc[i, j] = 0.0
                    else:
                        try:
                            psi_matrix.iloc[i, j] = _psi(self._datasets[k1].score, self._datasets[k2].score)
                        except Exception as exc:
                            self._report_warning(
                                "计算评分 PSI 失败 [基准数据集=%s, 对比数据集=%s]: %s",
                                self._datasets[k1].label,
                                self._datasets[k2].label,
                                exc,
                            )
            end_row, psi_matrix_end_col = dataframe2excel(
                psi_matrix,
                writer,
                sheet_name=ws,
                start_row=end_row + 1,
                index=True,
            )

            # 评分PSI参考阈值说明
            end_row, _ = writer.insert_value2sheet(
                ws,
                (end_row + 1, 2),
                value="PSI参考标准：<0.1 稳定 | 0.1~0.25 略变 | >0.25 不稳定",
                style="middle",
                end_space=(end_row + 1, psi_matrix_end_col - 1),
                align={"horizontal": "left"},
            )
            stab_section += 1

        # 4.3 评分漂移分析（以训练集为基准）
        if len(self._datasets) >= 2:
            base_key = self._train_key
            base_label = self._datasets[base_key].label
            end_row, _ = writer.insert_value2sheet(
                ws,
                (end_row + 2, 2),
                value=f"{stab_section}、评分漂移分析（vs {base_label}）",
                style="header_middle",
                align={"horizontal": "left"},
            )
            drift_rows: List[Dict[str, Any]] = []
            base_scores = self._datasets[base_key].score
            for ds_key, ds in self._datasets.items():
                if ds_key == base_key:
                    continue
                sc = ds.score
                drift = {
                    "数据集": ds.label,
                    "vs": base_label,
                    "均值偏移": float(np.nanmean(sc) - np.nanmean(base_scores)),
                    "均值偏移%": float((np.nanmean(sc) - np.nanmean(base_scores)) / (np.nanstd(base_scores) + 1e-9)),
                    "中位数偏移": float(np.nanmedian(sc) - np.nanmedian(base_scores)),
                    "好样本(评分>600)占比": float((sc > 600).sum() / len(sc)),
                    "坏样本(评分<500)占比": float((sc < 500).sum() / len(sc)),
                }
                drift_rows.append(drift)
            if drift_rows:
                drift_df = pd.DataFrame(drift_rows)
                pct_cols = [c for c in drift_df.columns if "%" in c or "占比" in c]
                end_row, _ = dataframe2excel(
                    drift_df,
                    writer,
                    sheet_name=ws,
                    start_row=end_row + 1,
                    percent_cols=pct_cols,
                )
            stab_section += 1

        # 4.4 逐特征PSI稳定性表
        if len(self._datasets) >= 2:
            from ..core.metrics import psi as _psi_feat

            end_row, _ = writer.insert_value2sheet(
                ws,
                (end_row + 2, 2),
                value=f"{stab_section}、入模特征PSI稳定性",
                style="header_middle",
                align={"horizontal": "left"},
            )
            feat_list = self._ranked_features()
            psi_rows: List[Dict[str, Any]] = []
            base_key = self._train_key
            base_ds = self._datasets[base_key]
            other_ds_keys = [k for k in self._datasets if k != base_key]

            for feat in feat_list:
                row: Dict[str, Any] = {"特征": feat}
                has_psi = False
                for dk in other_ds_keys:
                    if dk in self._datasets and feat in self._datasets[dk].X.columns:
                        try:
                            shared = getattr(self, "_comparison_features", None)
                            cache = shared.setdefault("psi", {}) if shared is not None else {}
                            if (dk, feat) not in cache:
                                cache[dk, feat] = _psi_feat(base_ds.X[feat], self._datasets[dk].X[feat], **self.kwargs.get("feature_psi_params", {}))
                            psi_val = cache[dk, feat]
                            row[f"PSI({self._datasets[dk].label})"] = psi_val
                            has_psi = True
                        except Exception as exc:
                            self._report_warning("特征PSI计算失败 [特征=%s, 数据集=%s]: %s", feat, dk, exc)
                            row[f"PSI({self._datasets[dk].label})"] = np.nan
                if has_psi:
                    psi_rows.append(row)
            if psi_rows:
                psi_feat_df = pd.DataFrame(psi_rows)
                end_row, _ = dataframe2excel(
                    psi_feat_df,
                    writer,
                    sheet_name=ws,
                    start_row=end_row + 1,
                )
            stab_section += 1

        # ============================================================
        # 5-模型参数 Sheet
        # ============================================================
        ws = writer.get_sheet_by_name("5-模型参数")
        end_row, _ = writer.insert_value2sheet(ws, (2, 2), value="五、模型选型及参数", style="header_middle")
        _insert_required_hyperlink(ws, (2, 2), hyperlink="#'目录'!B2", purpose="返回目录链接")

        param_section = 1

        # 5.1 模型选型
        end_row, _ = writer.insert_value2sheet(
            ws,
            (end_row + 2, 2),
            value=f"{param_section}、模型选型",
            style="header_middle",
            align={"horizontal": "left"},
        )
        end_row, _ = writer.insert_value2sheet(ws, (end_row, 2), value=model_name, style="middle", align={"horizontal": "left"})
        param_section += 1

        # 5.2 模型参数
        end_row, _ = writer.insert_value2sheet(
            ws,
            (end_row + 2, 2),
            value=f"{param_section}、模型参数",
            style="header_middle",
            align={"horizontal": "left"},
        )
        from ._model_layout import configuration_table, fit_metadata_sheet

        end_row, _ = dataframe2excel(
            configuration_table(self.model_context_["最终模型参数"]),
            writer,
            sheet_name=ws,
            start_row=end_row + 1,
            index=False,
            left_cols=["配置项", "配置值"],
            decimal=None,
        )
        param_section += 1

        # 5.3 入模特征列表
        end_row, _ = writer.insert_value2sheet(
            ws,
            (end_row + 2, 2),
            value=f"{param_section}、入模特征列表",
            style="header_middle",
            align={"horizontal": "left"},
        )
        features_df = self._get_model_input_table(feature_map, compute_shap=show_importance)
        features_start_row = end_row + 1
        left_columns = [column for column in ("入参字段", "字段名称") if column in features_df.columns]
        features_end_row, features_end_col = dataframe2excel(
            features_df,
            writer,
            sheet_name=ws,
            start_row=features_start_row,
            decimal=None,
            custom_cols=["特征重要性"],
            custom_format="0.0000",
            percent_cols=["特征重要性%", "累积特征重要性%"],
            left_cols=left_columns,
        )
        end_row = features_end_row
        direct_lr_summary = self._direct_lr_summary(feature_map)
        contribution_figures = plot_paths.get("feature_contribution", [])
        if contribution_figures:
            try:
                from PIL import Image

                with Image.open(contribution_figures[0]) as picture:
                    contribution_size = (600, round(600 * picture.height / picture.width))
                if direct_lr_summary.empty:
                    contribution_end_row, _ = writer.insert_pic2sheet(ws, contribution_figures[0], (features_start_row, features_end_col + 1), figsize=contribution_size)
                else:
                    # LR 拟合表紧接特征贡献图，按图片实际占用行高保留间距。
                    contribution_end_row = writer._insert_figure_row(ws, contribution_figures[:1], features_end_row + 1, 2, [contribution_size], padding=0)
                end_row = max(end_row, contribution_end_row)
            except Exception as exc:
                self._report_warning(
                    "插入入模特征贡献图失败 [工作表=%s, 文件=%s]: %s",
                    ws.title,
                    contribution_figures[0],
                    exc,
                )
        elif with_plots and show_importance and self.explain_config["enabled"] and "失败原因" not in self.get_model_explanation():
            link_row = features_end_row + 1
            end_row, _ = writer.insert_value2sheet(ws, (link_row, 2), value="查看特征重要性与 SHAP 图", style="middle")
            _insert_required_hyperlink(ws, (link_row, 2), hyperlink=f"#'3-入模变量分析'!B{shap_heading_row}", purpose="特征重要性与 SHAP 图")
        param_section += 1

        if not direct_lr_summary.empty:
            end_row, _ = writer.insert_value2sheet(
                ws,
                (end_row + 2, 2),
                value=f"{param_section}、逻辑回归拟合结果",
                style="header_middle",
                align={"horizontal": "left"},
            )
            lr_table_row = end_row + 1
            end_row, lr_end_col = dataframe2excel(
                direct_lr_summary,
                writer,
                sheet_name=ws,
                start_row=lr_table_row,
                decimal=None,
                custom_cols=[c for c in ("系数", "Coef.", "Std.Err", "z", "[0.025", "0.975]", "VIF") if c in direct_lr_summary],
                custom_format="0.0000",
                left_cols=[column for column in ("入参字段", "Features", "变量", "feature", "特征", "字段名称") if column in direct_lr_summary.columns],
            )
            if "P>|z|" in direct_lr_summary:
                p_column = 2 + direct_lr_summary.columns.get_loc("P>|z|")
                for line in range(lr_table_row + 1, lr_table_row + 1 + len(direct_lr_summary)):
                    ws.cell(line, p_column).number_format = "0.00E+00"
            if direct_lr_summary.attrs.get("统计说明"):
                note_row = end_row + 1
                end_row, _ = writer.insert_value2sheet(
                    ws,
                    (note_row, 2),
                    value=direct_lr_summary.attrs["统计说明"],
                    style="middle",
                    end_space=(note_row, max(5, lr_end_col - 1)),
                    align={"horizontal": "left"},
                    wrap_text=True,
                    auto_height=True,
                )
            if with_plots and {"Coef.", "Std.Err"} <= set(direct_lr_summary.columns):
                from ..core.viz import plot_weights

                feature_col = next((c for c in ("入参字段", "Features", "变量", "feature", "特征") if c in direct_lr_summary), None)
                weights = direct_lr_summary.set_index(feature_col) if feature_col is not None else direct_lr_summary
                if np.isfinite(weights["Std.Err"]).any():
                    path = plot_dir / "plot_weights.png"
                    try:
                        fig = plot_weights(weights, save=path, figsize=(10, 5))
                        _safe_close_plot_result(fig)
                        end_row = writer._insert_figure_row(ws, [str(path)], end_row + 1, 2, [(680, 340)], padding=0)
                    except Exception as exc:
                        self._report_warning("插入逻辑回归系数区间图失败 [工作表=%s]: %s", ws.title, exc)
            param_section += 1

        score_conversion_sections = self._get_score_conversion_sections()
        if score_conversion_sections is not None:
            for title, key in (
                ("评分转换器选型", "selection"),
                ("评分转换基础参数配置", "params"),
                ("概率转评分公式", "formula"),
                ("评分转换分位点", "knots"),
            ):
                section_table = score_conversion_sections[key]
                if section_table.empty:
                    continue
                end_row, _ = writer.insert_value2sheet(
                    ws,
                    (end_row + 2, 2),
                    value=f"{param_section}、{title}",
                    style="header_middle",
                    align={"horizontal": "left"},
                )
                if not section_table.empty:
                    end_row, _ = dataframe2excel(
                        section_table,
                        writer,
                        sheet_name=ws,
                        start_row=end_row + 1,
                        left_cols=list(section_table.columns),
                        decimal=None,
                    )
                param_section += 1

        # 5.4+ 评分卡专属内容（hscredit / toad / scorecardpipeline）
        if self._is_scorecard_model():
            end_row, _ = writer.insert_value2sheet(
                ws,
                (end_row + 2, 2),
                value=f"{param_section}、逻辑回归拟合结果",
                style="header_middle",
                align={"horizontal": "left"},
            )
            weights_figs = plot_paths.get("model_weights", [])
            if weights_figs:
                for fig_path in weights_figs:
                    try:
                        end_row, _ = writer.insert_pic2sheet(ws, fig_path, (end_row + 1, 2), figsize=(500, 300))
                    except Exception as exc:
                        self._report_warning(
                            "插入可选图表失败 [工作表=%s, 文件=%s]: %s",
                            ws.title,
                            fig_path,
                            exc,
                        )
            lr_summary = self._scorecard_lr_summary()
            if not lr_summary.empty:
                end_row, _ = dataframe2excel(
                    lr_summary,
                    writer,
                    sheet_name=ws,
                    start_row=end_row + 1,
                    title="逻辑回归系数",
                    decimal=None,
                    left_cols=[column for column in ("变量",) if column in lr_summary.columns],
                )
            param_section += 1

            end_row, _ = writer.insert_value2sheet(
                ws,
                (end_row + 2, 2),
                value=f"{param_section}、评分卡基础参数配置",
                style="header_middle",
                align={"horizontal": "left"},
            )
            scale_df = self._scorecard_scale_table()
            if not scale_df.empty:
                end_row, _ = dataframe2excel(
                    scale_df,
                    writer,
                    sheet_name=ws,
                    start_row=end_row + 1,
                    right_cols=["刻度项"],
                    left_cols=["备注"],
                )
            param_section += 1

            end_row, _ = writer.insert_value2sheet(
                ws,
                (end_row + 2, 2),
                value=f"{param_section}、评分卡转换公式",
                style="header_middle",
                align={"horizontal": "left"},
            )
            scorecard_formula = self._scorecard_formula_table()
            if not scorecard_formula.empty:
                end_row, _ = dataframe2excel(
                    scorecard_formula,
                    writer,
                    sheet_name=ws,
                    start_row=end_row + 1,
                    left_cols=list(scorecard_formula.columns),
                )
                knots = self._score_conversion_knots(getattr(self._report_model, "transformer_", None))
                if not knots.empty:
                    end_row, _ = dataframe2excel(
                        knots,
                        writer,
                        sheet_name=ws,
                        start_row=end_row + 2,
                        title="评分转换分位点",
                        index=False,
                        decimal=None,
                    )
            param_section += 1

            sc_points = self._scorecard_points_table(feature_map)
            if not sc_points.empty:
                end_row, _ = writer.insert_value2sheet(
                    ws,
                    (end_row + 2, 2),
                    value=f"{param_section}、评分卡分值表",
                    style="header_middle",
                    align={"horizontal": "left"},
                )
                end_row, _ = dataframe2excel(
                    sc_points,
                    writer,
                    sheet_name=ws,
                    start_row=end_row + 1,
                    right_cols=["对应分数", "变量分箱", "变量名称"],
                )
                param_section += 1
            else:
                self._report_not_applicable("逐变量评分卡分值", "当前概率评分卡不提供逐变量加分表；保留概率转换公式及刻度")

            end_row, _ = writer.insert_value2sheet(
                ws,
                (end_row + 2, 2),
                value=f"{param_section}、评分、ODDS与逾期率参考表",
                style="header_middle",
                align={"horizontal": "left"},
            )
            odds_ref = self._scorecard_odds_reference_table()
            if not odds_ref.empty:
                percent_columns = [column for column in odds_ref.columns if "逾期率" in str(column)]
                end_row, _ = dataframe2excel(
                    odds_ref,
                    writer,
                    sheet_name=ws,
                    start_row=end_row + 1,
                    percent_cols=percent_columns,
                )
            param_section += 1

            bad_rates = self._scorecard_bad_rate_table(max_n_bins)
            if not bad_rates.empty:
                end_row, _ = writer.insert_value2sheet(ws, (end_row + 2, 2), value=f"{param_section}、评分坏率对照表", style="header_middle", align={"horizontal": "left"})
                end_row, _ = dataframe2excel(
                    bad_rates,
                    writer,
                    sheet_name=ws,
                    start_row=end_row,
                    decimal=None,
                    percent_cols=["坏样本率", "累计好样本占比", "累计坏样本占比", "KS"],
                    color_cols=["KS"],
                )
                param_section += 1

            if len(self._datasets) >= 2:
                end_row, _ = writer.insert_value2sheet(
                    ws,
                    (end_row + 2, 2),
                    value=f"{param_section}、评分稳定性分析",
                    style="header_middle",
                    align={"horizontal": "left"},
                )
                score_psi_matrix = self._score_psi_matrix()
                if not score_psi_matrix.empty:
                    end_row, _ = dataframe2excel(
                        score_psi_matrix,
                        writer,
                        sheet_name=ws,
                        start_row=end_row + 1,
                        index=True,
                    )
                score_psi_figs = plot_paths.get("score_psi", [])
                if score_psi_figs:
                    for fig_path in score_psi_figs:
                        try:
                            end_row, _ = writer.insert_pic2sheet(ws, fig_path, (end_row + 1, 2), figsize=(500, 300))
                        except Exception as exc:
                            self._report_warning(
                                "插入可选图表失败 [工作表=%s, 文件=%s]: %s",
                                ws.title,
                                fig_path,
                                exc,
                            )
                score_psi_df = psi_tables.get("score_psi")
                if isinstance(score_psi_df, pd.DataFrame) and not score_psi_df.empty:
                    end_row, _ = dataframe2excel(score_psi_df, writer, sheet_name=ws, start_row=end_row + 1, title="评分PSI")
                param_section += 1

        # ============================================================
        # 6-模型部署需求 Sheet
        # ============================================================
        ws = writer.get_sheet_by_name("6-模型部署需求")
        end_row, _ = writer.insert_value2sheet(ws, (2, 2), value="六、模型部署需求", style="header_middle")
        _insert_required_hyperlink(ws, (2, 2), hyperlink="#'目录'!B2", purpose="返回目录链接")

        # 6.1 入模变量信息
        end_row, _ = writer.insert_value2sheet(ws, (end_row + 2, 2), value="1、入模变量信息", style="header_middle", align={"horizontal": "left"})
        if feature_info is not None and isinstance(feature_info, pd.DataFrame) and not feature_info.empty:
            end_row, _ = dataframe2excel(feature_info, writer, sheet_name=ws, start_row=end_row + 1)
        else:
            fi_rows: List[Dict[str, Any]] = []
            for idx, feat in enumerate(self.feature_names):
                fi_rows.append(
                    {
                        "序号": idx + 1,
                        "特征名称": feat,
                        "特征含义": (feature_map or {}).get(feat, ""),
                        "字段类型": str(self._datasets[self._train_key].X[feat].dtype),
                        "缺失值处理": "默认处理",
                    }
                )
            end_row, _ = dataframe2excel(pd.DataFrame(fi_rows), writer, sheet_name=ws, start_row=end_row + 1)

        # 6.2 生产订单测试用例；关闭时不创建、读取或写入逐行样例表。
        sample_title = "2、生产订单测试用例" if include_sample_records else "2、生产订单测试用例（不适用：已关闭明细输出）"
        end_row, _ = writer.insert_value2sheet(ws, (end_row + 2, 2), value=sample_title, style="header_middle", align={"horizontal": "left"})
        if include_sample_records:
            try:
                train_ds = self._datasets[self._train_key]
                sample_n = min(5, len(train_ds.X))
                sample_X = train_ds.X[self.feature_names].iloc[:sample_n].copy()

                # 支持定位字段（订单号等）显示在最前方
                if loc_cols:
                    if isinstance(loc_cols, str):
                        loc_cols = [loc_cols]
                    loc_cols = [c for c in loc_cols if c in train_ds.X.columns]

                test_cases = sample_X.reset_index(drop=True)
                if loc_cols:
                    from ._model_layout import record_identifier

                    loc_df = train_ds.X[loc_cols].iloc[:sample_n].reset_index(drop=True)
                    for i, col in enumerate(loc_cols):
                        test_cases.insert(i, col, loc_df[col].map(record_identifier))
                test_cases.insert(0, "序号", range(1, sample_n + 1))
                test_cases["模型分数"] = train_ds.score[:sample_n]
                end_row, _ = dataframe2excel(
                    test_cases,
                    writer,
                    sheet_name=ws,
                    start_row=end_row + 1,
                    auto_filter=True,
                )
                if execution_result is not None:
                    execution_result.success("生产订单测试用例")
            except Exception as exc:
                raise RuntimeError("生成生产订单测试用例失败") from exc

        # ============================================================
        # 7-模型解释 Sheet（显式启用）
        # ============================================================
        if self.explain_config["enabled"] and self.explain_config["scope"] == "full":
            explanation = self.get_model_explanation()
            ws = writer.get_sheet_by_name("7-模型解释")
            end_row, _ = writer.insert_value2sheet(ws, (2, 2), value="七、模型解释", style="header_middle")
            _insert_required_hyperlink(ws, (2, 2), hyperlink="#'目录'!B2", purpose="返回目录链接")
            if "失败原因" in explanation:
                if execution_result is not None:
                    execution_result.failure("模型解释", str(explanation["失败原因"]))
            else:
                metadata_table = pd.DataFrame([{"项目": key, "值": str(value)} for key, value in explanation["元信息"].items()])
                end_row, _ = dataframe2excel(metadata_table, writer, sheet_name=ws, start_row=end_row + 2, title="1、解释范围与元信息")
                for title, key in [
                    ("2、全局SHAP重要性", "全局解释"),
                    ("3、SHAP贡献相关性", "相关性"),
                    ("4、特征聚类", "特征聚类"),
                    ("5、主要交互", "交互"),
                    ("6、解释稳定性", "稳定性"),
                    ("7、代表样本", "代表样本"),
                    ("8、业务原因码", "原因码"),
                ]:
                    table = explanation[key]
                    end_row, _ = dataframe2excel(table, writer, sheet_name=ws, start_row=end_row + 2, title=title, index=key == "相关性")
                local_tables = []
                for sample_id, table in explanation["样本解释"].items():
                    local = table.copy()
                    local.insert(0, "代表样本", sample_id)
                    local_tables.append(local)
                if local_tables:
                    end_row, _ = dataframe2excel(
                        pd.concat(local_tables, ignore_index=True),
                        writer,
                        sheet_name=ws,
                        start_row=end_row + 2,
                        title="9、代表样本局部贡献",
                    )
                end_row, _ = writer.insert_value2sheet(
                    ws,
                    (end_row + 2, 2),
                    value="说明：模型贡献不等于因果关系，也不应单独作为审批或授信依据。",
                    style="middle",
                )
                # 重要性与 SHAP 综合图统一放在变量分析页，完整解释页不重复绘制。

        # ============================================================
        # 保存
        # ============================================================
        basic_info_sheet = writer.workbook[basic_sheet.title]
        if basic_info_sheet.max_column >= 4:
            writer.adjust_columns_width(
                basic_info_sheet,
                start_col=4,
                end_col=basic_info_sheet.max_column,
            )
        for sheet_name in [
            "目录",
            basic_sheet.title,
            "2-模型性能",
            # 入模变量页在下方按图片实际位置统一合并，避免提前展开整张稀疏表。
            "4-稳定性分析",
            "5-模型参数",
            "6-模型部署需求",
            "7-模型解释",
        ]:
            if sheet_name in writer.workbook.sheetnames:
                _adjust_report_title_merges(writer.workbook[sheet_name])
        from ._training_process_report import write_process

        write_process(self, writer, filepath, with_plots, training_name)
        for sheet_name in ("5-模型参数", "6-模型部署需求", training_name):
            if sheet_name in writer.workbook:
                label_widths = (28, 32) if sheet_name == "5-模型参数" and not direct_lr_summary.empty else (40, 60)
                fit_metadata_sheet(writer.workbook[sheet_name], writer.style_sheet.column_dimensions["C"].width if writer.style_sheet is not None else 13, label_widths=label_widths)
        from ._model_layout import fit_report_titles

        # 表格全部写入后列宽才稳定，所有数据集和特征的同一组图采用相同排布。
        from openpyxl.utils import get_column_letter
        from openpyxl.utils.cell import coordinate_to_tuple

        for sheet, pictures in image_rows:
            column = 2
            for picture in pictures:
                if isinstance(picture.anchor, str):
                    image_row, _ = coordinate_to_tuple(picture.anchor)
                    picture.anchor = f"{get_column_letter(column)}{image_row}"
                    width = picture.width
                else:
                    picture.anchor._from.col = column - 1
                    width = picture.anchor.ext.cx / 9525
                column = _next_image_col(sheet, column, width)
        report_names = {basic_sheet.title, "目录", "2-模型性能", "3-入模变量分析", "4-稳定性分析", "5-模型参数", "6-模型部署需求", "7-模型解释", training_name}
        for sheet in writer.workbook:
            if sheet.title in report_names - {"目录"}:
                fit_report_titles(sheet)
        if execution_result is not None:
            for sheet_name in writer.workbook.sheetnames:
                if sheet_name in report_names:
                    execution_result.success(f"工作表：{sheet_name}")
            execution_result.ensure_publishable()
        if execution_result is not None:
            execution_result.current_section = "工作簿发布"
        if _writer is None:
            writer.save(filepath)
            return filepath
        return writer

    # ---------- 12. to_dict ----------

    @report_model_current
    def get_evaluation_sample_counts(self) -> pd.DataFrame:
        """列出各数据集和标签用于监督指标的实际分母。图模型按报告已选的监督目标计数。

        **参考样例**

        >>> coverage = report.get_evaluation_sample_counts()
        >>> assert (coverage["报告目标数"] == coverage["有效目标数"] + coverage["排除目标数"]).all()
        """
        rows = []
        for key, dataset in self._datasets.items():
            for label in (None, *self._label_names):
                mask = self._get_target_valid_mask(key, label)
                total, valid = len(mask), int(mask.sum())
                rows.append({"数据集": dataset.label, "标签": self._target_name if label is None else label, "口径": "默认" if label is None else "分标签", "报告目标数": total, "有效目标数": valid, "排除目标数": total - valid})
        return pd.DataFrame(rows)

    @report_model_current
    def to_dict(self) -> Dict[str, Any]:
        """导出数值表和报告状态，记录可选模型解释的成功、失败或未启用原因。"""
        return self._run_cache_transaction(self._to_dict_impl)

    def _to_dict_impl(self) -> Dict[str, Any]:
        labels_arg = self._label_names if self._is_multi_label() else None
        importance = self.get_feature_importance()
        result: Dict[str, Any] = {
            "summary": self.summary().reset_index().to_dict(orient="records"),
            "metrics": self.get_metrics().to_dict(orient="records"),
            "feature_importance": importance.reset_index().to_dict(orient="records"),
            "training_process": {key: table.to_dict(orient="records") for key, table in self.get_training_process().items()},
            "评估样本口径": self.get_evaluation_sample_counts().to_dict(orient="records"),
        }
        for ds_key in self._datasets:
            result[f"bin_table_{ds_key}"] = self.get_bin_table(ds_key, labels=labels_arg).to_dict(orient="records")
        status = ReportResult()
        status.success("核心数据计算")
        explanation = self.get_model_explanation() if self.explain_config["enabled"] else None
        if result["feature_importance"]:
            result["特征重要性来源"] = importance.attrs.get("重要性来源", "原生特征重要性")
            status.success("特征重要性")
        elif explanation is not None and "失败原因" in explanation:
            status.failure("特征重要性", explanation["失败原因"])
        else:
            status.skip("特征重要性", "模型未提供可对齐的特征重要性")
        for warning in getattr(self, "report_warnings_", ()):
            if warning.get("JSON章节"):
                status.failure(warning["JSON章节"], warning["说明"])
        if explanation is not None:
            result["模型解释"] = explanation_to_dict(explanation)
            if "失败原因" in explanation:
                status.failure("模型解释", explanation["失败原因"])
            else:
                status.success("模型解释")
        else:
            status.skip("模型解释", "未启用模型解释")
        result["报告状态"] = {"完整": status.complete, "章节": status.status_table().to_dict(orient="records")}
        from ..utils.json import json_safe

        return json_safe(result)


# ---------------------------------------------------------------------------
# 快捷函数
# ---------------------------------------------------------------------------


def auto_model_report(
    model,
    datasets: Optional[Union[List, Dict]] = None,
    X_train=None,
    y_train=None,
    X_test=None,
    y_test=None,
    X_oot=None,
    y_oot=None,
    features: Optional[List[str]] = None,
    target: Optional[TargetInput] = None,
    overdue: Optional[Union[str, List[str]]] = None,
    dpds: Optional[Union[int, float, List[Union[int, float]]]] = None,
    del_grey: bool = False,
    save=None,
    verbose: bool = True,
    max_n_bins: int = 10,
    method: str = "quantile",
    amount: Optional[str] = None,
    date: Optional[str] = None,
    freq: Optional[str] = None,
    group: Optional[str] = None,
    with_plots: bool = True,
    model_name: Optional[str] = None,
    project_desc: Optional[str] = None,
    feature_map: Optional[Dict[str, str]] = None,
    feature_info: Optional[pd.DataFrame] = None,
    show_lift: bool = True,
    show_importance: bool = True,
    feature_contribution_label_max_features: Optional[int] = 10,
    data_source: Optional[str] = None,
    loc_cols: Optional[Union[str, List[str]]] = None,
    prediction_method: Optional[Union[str, Callable]] = None,
    prediction_kwargs: Optional[Dict[str, Any]] = None,
    n_jobs=-1,
    parallel_backend: Optional[str] = None,
    parallel_config: Optional[Dict[str, Any]] = None,
    *,
    sheet="1-基本信息",
    overdue_operator: Optional[str] = None,
    mode: Optional[str] = None,
    return_result: bool = False,
    transactional: bool = False,
    include_sample_records: bool = True,
    training_sheet_index: Optional[int] = None,
    metrics=None,
    sample_weight=None,
    score_direction=None,
    show_weighted_metrics=False,
    long_format: bool = False,
    binning_reference="train",
    rules=None,
    cache_policy="full",
    handle_missing_target="drop",
    **kwargs,
) -> Union[ModelReport, ReportResult]:
    """一键生成模型报告.

    图分类器使用同一个 ModelReport 的计算与 Excel 模板。datasets 接受同构图、异构图或 (图, y)，
    target_masks 按数据集名称选择监督目标，target_frames 可提供等长的业务字段表。
    report_class 指定标准章节的正类（二分类默认 1，多分类默认 0），图任务附页保留完整类别效果。
    feature_view="embedding" 可按分类头的输入表示分析变量。return_result=True 可读取章节状态及制品。

    >>> graph_report = auto_model_report(graph_model, datasets={'验证': graph},
    ...                                  target_masks={'验证': valid_mask}, verbose=False)
    >>> graph_metrics = graph_report.get_metrics()

    :param binning_constraints: 可通过 kwargs 设置评分和特征分箱的 min_bin_size 和 min_n_bins，
        用于训练基准或各数据集独立拟合。省略时沿用分箱器默认值，不改变固定规则。
    :param feature_psi_params: 可通过 kwargs 传入特征 PSI 参数字典，如
        ``{"min_bin_size": 1}``；同时用于特征重要性表和逐字段稳定性表。
        默认空字典保留 psi 的默认口径，不影响评分 PSI。

    数据集传入支持三种方式，内部统一规整为 ``{数据集名称: (X, y)}`` 结构：

    1. datasets 为 dict：直接以 key 作为数据集名称，
       如 ``{'建模集': df, 'OOT': df}`` ，DataFrame 需包含目标列，或通过 overdue/dpds 自动构建标签

    2. datasets 为 list：依次命名为 数据集1、数据集2、...、数据集N

    3. X_train/X_test/X_oot 参数：依次命名为 训练集、测试集、跨时间验证集

    标签解析遵循 hscredit 统一传参风格：显式传入 y 优先（sklearn 风格）；
    否则通过 target 列名从 X 中提取（scorecardpipeline 风格）；
    target 与 overdue+dpds 两种模式互斥，混用时抛出中文错误。

    overdue/dpds 用法（自动从 X 构建二分类标签）::

        # 单阈值：MOB 任一期间 DPD > 5 则 y=1
        auto_model_report(model, X_train=df, overdue='dpds', dpds=5)

        # 多阈值：MOB1 DPD>15 或 MOB3 DPD>7 任一触发则 y=1
        auto_model_report(
            model,
            X_train=df,
            overdue=['dpds_m1', 'dpds_m3'],
            dpds=[15, 7, 0],
        )

    示例::

        # 方式1: datasets dict（DataFrame 直接传入，X 中含目标列）
        auto_model_report(model, datasets={'train': train_df, 'test': test_df}, save='report.xlsx')

        # 方式1: datasets list（自动命名）
        auto_model_report(model, datasets=[train_df, test_df], save='report.xlsx')

        # 方式1: overdue/dpds 自动构建标签
        auto_model_report(
            model,
            datasets={'train': df},
            overdue='dpds',
            dpds=[15, 7, 0],
            save='report.xlsx',
        )

        # 方式2: 兼容 sklearn API（分离 X/y）
        auto_model_report(
            model,
            X_train=X, y_train=y,
            X_test=X_val, y_test=y_val,
            save='report.xlsx',
        )

    :param model: 训练好的模型（ScoreCard / XGBoost / LightGBM / sklearn 等）
    :param datasets: 默认值为 ``None`` 。数据集字典/列表，字典键直接作为数据集名称（推荐）
    :type datasets: Optional[Union[List, Dict]]
    :param X_train: 默认值为 ``None`` 。训练集特征（命名为 训练集）
    :param y_train: 默认值为 ``None`` 。训练集标签，None 时从 X_train 中自动构建
    :param X_test: 默认值为 ``None`` 。测试集特征（命名为 测试集）
    :param y_test: 默认值为 ``None`` 。测试集标签，None 时从 X_test 中自动构建
    :param X_oot: 默认值为 ``None`` 。跨时间验证集特征（命名为 跨时间验证集）
    :param y_oot: 默认值为 ``None`` 。跨时间验证集标签，None 时从 X_oot 中自动构建
    :param features: 默认值为 ``None`` 。特征名称列表，可选；None 时自动从模型 feature_names_ / feature_names_in_ 获取
    :type features: Optional[List[str]]
    :param target: 默认值为 ``None`` 。支持列名、一维 Series/ndarray/list、callable，
        或 ``{标签名: 标签数据或 callable}``；与 ``overdue+dpds`` 互斥。
        callable 接收当前完整 DataFrame；Series 按索引对齐，数组和列表按行位置对应。
    :type target: Optional[TargetInput]
    :param overdue: 默认值为 ``None`` 。逾期天数字段名或字段名序列；与 ``dpds`` 必须同时传入，
        与 ``target`` 互斥，标签方向由 ``overdue_operator`` 控制。
    :type overdue: Optional[Union[str, List[str]]]
    :param dpds: 默认值为 ``None`` 。逾期阈值标量或非空序列，支持整数或小数；
        必须与 ``overdue`` 同时传入。按 ``overdue × dpds`` 组合生成标签。
    :type dpds: Optional[Union[int, float, List[Union[int, float]]]]
    :param del_grey: 是否逐标签剔除灰客户。``target`` 模式剔除非 0/1 的非缺失值；缺失由 handle_missing_target 独立处理；
        逾期模式下 ``>`` 剔除 ``(0, DPD]``，``>=`` 剔除 ``(0, DPD)``，
        ``<``、``<=`` 不设置灰区。各标签独立计算有效样本分母。
        默认 False；显式标签中非 0/1 值按 0 计算，逾期标签按比较结果计算。
    :type del_grey: bool
    :param save: 默认 None；Excel 文件路径或 hscredit ExcelWriter；传入 writer 时仅写入，不保存或关闭。
    :param sheet: 基本信息页的名称或 openpyxl Worksheet，默认“1-基本信息”；其他章节仍生成独立工作表。
    :param verbose: 默认值为 ``True`` 。是否打印控制台报告
    :type verbose: bool
    :param max_n_bins: 默认值为 ``10`` 。分箱数
    :type max_n_bins: int
    :param method: 默认值为 ``'quantile'`` 。分箱方法
    :type method: str
    :param amount: 默认值为 ``None`` 。金额字段（用于金额口径分析）
    :type amount: Optional[str]
    :param date: 默认值为 ``None`` 。日期字段（用于分月分析）
    :type date: Optional[str]
    :param freq: 日期频率，支持 'D', 'W', 'M', 'Q' 等（默认自动推断）
    :type freq: Optional[str]
    :param group: 默认值为 ``None`` 。分组字段（用于分组坏样本率分析）
    :type group: Optional[str]
    :param with_plots: 默认值为 ``True`` 。是否生成图表
    :type with_plots: bool
    :param model_name: 默认值为 ``None`` 。模型名称
    :type model_name: Optional[str]
    :param project_desc: 默认值为 ``None`` 。项目描述
    :type project_desc: Optional[str]
    :param feature_map: 默认值为 ``None`` 。特征名称到含义的映射
    :type feature_map: Optional[Dict[str, str]]
    :param feature_info: 默认值为 ``None`` 。特征部署信息表
    :type feature_info: Optional[pd.DataFrame]
    :param show_lift: 默认值为 ``True`` 。是否在报告中显示 LIFT 曲线
    :type show_lift: bool
    :param show_importance: 默认值为 ``True`` 。是否在报告中显示特征重要性
    :type show_importance: bool
    :param feature_contribution_label_max_features: 贡献图显示数据标签的最大特征数；默认 10，
        ``None`` 始终显示，0 始终隐藏

    :type feature_contribution_label_max_features: Optional[int]
    :param data_source: 默认值为 ``None`` 。数据源描述
    :type data_source: Optional[str]
    :param loc_cols: 默认值为 ``None`` 。定位字段（订单号等），支持 str 或 List[str]，用于生产测试用例列
    :type loc_cols: Optional[Union[str, List[str]]]
    :param include_sample_records: 是否输出少量部署测试用例，默认 True。图分类报告同时用此参数控制难样本页。
    :type include_sample_records: bool
    :param training_sheet_index: 默认 None 自动连续编号；可显式指定训练过程页的未占用编号。
    :param prediction_method: 数据集唯一推理方法，默认分类模型 predict_proba、纯评分转换器 transform、回归模型 predict；支持显式方法名或 callable
    :type prediction_method: Union[str, Callable]
    :param prediction_kwargs: 默认值为 ``None`` 。推理方法的参数字典；同时支持方法名和 callable
    :type prediction_kwargs: Optional[Dict[str, Any]]
    :param n_jobs: 并行总预算，默认 ``-1`` 自动按物理核与工作量调度； ``1`` 或 ``None`` 为串行，
        正整数为 worker 上限， ``0 < n_jobs < 1`` 为物理核比例（向上取整）。
        不接受布尔值、 ``0`` 或小于 ``-1`` 的值；嵌套任务共享总预算。

    :param parallel_backend: joblib 后端名称，默认 ``None`` 由模块选择；常用 ``"threading"`` 、
        ``"loky"`` 、 ``"multiprocessing"`` ，也可使用已注册后端。
        显式后端必须与 ``parallel_config`` 中的共享内存要求兼容。

    :type parallel_backend: Optional[str]
    :param parallel_config: 默认值为 ``None`` 。并行配置字典或 ``None`` 。支持 ``adaptive`` 、 ``prefer`` 、 ``require`` 、
        ``batch_size`` 、 ``pre_dispatch`` 、 ``max_nbytes`` 、 ``mmap_mode`` 、
        ``temp_folder`` 、 ``timeout`` 、 ``verbose`` 、 ``inner_max_num_threads`` 、
        ``backend_kwargs`` ；并行数和后端应分别通过对应公共参数传入。

    :type parallel_config: Optional[Dict[str, Any]]
    :param kwargs: 透传给 callable 的额外同名参数
    :param mode: strict 在必需章节失败时抛出 ReportGenerationError；best_effort 保留成功章节并记录失败。默认 best_effort；事务模式默认 strict。
    :type mode: Optional[str]
    :param return_result: 默认 False；to_excel 返回文件路径，auto_model_report 返回 ModelReport。True 改为返回 ReportResult，可检查 complete、status_table() 和 artifacts。
    :type return_result: bool
    :param transactional: 默认 False；True 将 Excel 与图片发布到独立版本目录，返回实际版本文件路径，不覆盖旧版本。
    :type transactional: bool
    :param metrics: 默认值为 ``None`` 。统一指标名称、BaseMetric 对象或列表；可传 get_loss(...).metric(kind='business')，与选模和报告复用同一配置
    :param sample_weight: 默认值为 ``None`` 。样本权重，一维、非负、有限且与当前数据等长；None 表示等权。评估权重不自动继承训练权重
    :param score_direction: higher_risk 表示值越大风险越高（概率默认）；higher_safe 表示值越大越安全；auto 仅显式指定时自动判断。
    :return: ModelReport 实例

    :param overdue_operator: 逾期标签比较符，支持 ``>`` 、 ``>=`` 、 ``<`` 、 ``<=`` ，默认 ``>`` 。
        满足比较条件记为坏样本(1)，否则为好样本(0)。
        ``del_grey=True`` 时， ``>`` 剔除 ``(0, dpd]`` ， ``>=`` 剔除 ``(0, dpd)`` ；
        ``<`` 和 ``<=`` 暂无灰客户，保留参数但不剔除样本。

    :type overdue_operator: Optional[str]

    **参考样例**

    >>> report = auto_model_report(model, datasets={'独立测试': (X_test, y_test)},
    ...                           metrics=['auc', 'ks'], verbose=False)
    >>> effects = report.get_metrics()

    :param handle_missing_target: 缺失标签策略，默认 drop 剔除；positive 归为正样本，negative 归为负样本，raise 报错。与 del_grey 独立。

    :param show_weighted_metrics: 是否在实际订单指标右侧并列显示显式 sample_weight 的加权性能，默认 False。
    :param long_format: 多标签评分与特征分箱表是否按标签逐行输出，默认 False 按标签展开列。
    :param binning_reference: 分箱基准：train（默认）复用训练规则，independent 为各数据集独立拟合。
    :param cache_policy: 派生缓存保留策略：full（默认）保留，none 在一次公开操作结束后释放。
    :param rules: 指定分箱规则；列表用于评分，字典按特征名指定，score 或 __score__ 指定评分规则。默认 None。
    """
    from ._parameters import reject_legacy_report_keywords, resolve_report_save
    from openpyxl.worksheet.worksheet import Worksheet

    reject_legacy_report_keywords(kwargs)
    save = resolve_report_save(save)
    if mode is not None and mode not in {"strict", "best_effort"}:
        raise ValueError("报告 mode 必须为 'strict' 或 'best_effort'")
    if overdue_operator is not None:
        validate_overdue_operator(overdue_operator)
    report = ModelReport(
        model=model,
        datasets=datasets,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        X_oot=X_oot,
        y_oot=y_oot,
        features=features,
        target=target,
        overdue=overdue,
        dpds=dpds,
        del_grey=del_grey,
        overdue_operator=overdue_operator,
        prediction_method=prediction_method,
        prediction_kwargs=prediction_kwargs,
        metrics=metrics,
        sample_weight=sample_weight,
        score_direction=score_direction,
        show_weighted_metrics=show_weighted_metrics,
        long_format=long_format,
        binning_reference=binning_reference,
        rules=rules,
        cache_policy=cache_policy,
        n_jobs=n_jobs,
        parallel_backend=parallel_backend,
        parallel_config=parallel_config,
        **kwargs,
        handle_missing_target=handle_missing_target,
    )

    if verbose:
        report.print_report(max_n_bins=max_n_bins, show_importance=show_importance)

    if save is not None or isinstance(sheet, Worksheet):
        execution_result = report.to_excel(
            save,
            sheet=sheet,
            max_n_bins=max_n_bins,
            method=method,
            amount=amount,
            date=date,
            freq=freq,
            group=group,
            with_plots=with_plots,
            model_name=model_name,
            project_desc=project_desc,
            feature_map=feature_map,
            feature_info=feature_info,
            show_lift=show_lift,
            show_importance=show_importance,
            feature_contribution_label_max_features=feature_contribution_label_max_features,
            data_source=data_source,
            loc_cols=loc_cols,
            mode=mode,
            return_result=return_result,
            transactional=transactional,
            include_sample_records=include_sample_records,
            training_sheet_index=training_sheet_index,
        )
        if verbose:
            logger.info(f"\nExcel 报告已保存: {save}" if isinstance(save, str) else "模型报告已写入工作簿")

        if return_result:
            return execution_result
    if return_result:
        from .result import ReportResult

        result = ReportResult(mode=mode or "best_effort", metadata={"报告类型": "模型报告", "未导出": True})
        result.plan("模型摘要")
        result.run("模型摘要", report.summary)
        report.last_report_result_ = result
        return result
    return report


def compare_models(
    models: Dict[str, object],
    X_train,
    y_train,
    X_test=None,
    y_test=None,
    save: Optional[str] = None,
    n_jobs=-1,
    parallel_backend: Optional[str] = None,
    parallel_config: Optional[Dict[str, Any]] = None,
    *,
    sheet="Sheet1",
) -> pd.DataFrame:
    """横向对比多个模型的评估指标.

    对每个模型分别构建  :class:`ModelReport`  并取其  :meth:`~ModelReport.summary` ，
    按输入映射顺序纵向拼接为一张对比表；任一模型失败时立即抛出并保留原始异常链。

    :param models: 模型名称到模型对象的映射，如 ``{'XGB': xgb_model, 'LR': lr_model}``
    :type models: Dict[str, object]
    :param X_train: 训练集特征
    :param y_train: 训练集标签（0/1）
    :param X_test: 默认值为 ``None`` 。测试集特征，可选
    :param y_test: 默认值为 ``None`` 。测试集标签，可选
    :param save: 默认 None；文件路径或 hscredit ExcelWriter。传入 writer 时只写入，不保存或关闭。
    :param sheet: 工作表名称或 openpyxl Worksheet，默认“Sheet1”。
    :type save: Optional[str]
    :param n_jobs: 并行总预算，默认 ``-1`` 自动按物理核与工作量调度； ``1`` 或 ``None`` 为串行，
        正整数为 worker 上限， ``0 < n_jobs < 1`` 为物理核比例（向上取整）。
        不接受布尔值、 ``0`` 或小于 ``-1`` 的值；嵌套任务共享总预算。

    :param parallel_backend: joblib 后端名称，默认 ``None`` 由模块选择；常用 ``"threading"`` 、
        ``"loky"`` 、 ``"multiprocessing"`` ，也可使用已注册后端。
        显式后端必须与 ``parallel_config`` 中的共享内存要求兼容。

    :type parallel_backend: Optional[str]
    :param parallel_config: 默认值为 ``None`` 。并行配置字典或 ``None`` 。支持 ``adaptive`` 、 ``prefer`` 、 ``require`` 、
        ``batch_size`` 、 ``pre_dispatch`` 、 ``max_nbytes`` 、 ``mmap_mode`` 、
        ``temp_folder`` 、 ``timeout`` 、 ``verbose`` 、 ``inner_max_num_threads`` 、
        ``backend_kwargs`` ；并行数和后端应分别通过对应公共参数传入。

    :type parallel_config: Optional[Dict[str, Any]]
    :return: 含 ``模型名称`` 列的指标对比 ``DataFrame``

    **参考样例**

    >>> from hscredit.report import compare_models
    >>> result = compare_models(
    ...     {'XGBoost': xgb_model, '逻辑回归': lr_model},
    ...     X_train, y_train, X_test, y_test,
    ...     save='模型对比.xlsx',
    ... )
    >>> print(result)
    """
    validate_parallel_config(parallel_backend, parallel_config)
    dataset_task_count = 1 + int(X_test is not None)
    plan = _plan_model_comparison_parallel(
        n_jobs,
        model_task_count=len(models),
        dataset_task_count=dataset_task_count,
    )
    tasks = [
        (
            name,
            model,
            X_train,
            y_train,
            X_test,
            y_test,
            plan.child_workers,
            parallel_backend,
            parallel_config,
        )
        for name, model in models.items()
    ]
    computed = _execute_model_comparison_plan(
        _compare_model_worker,
        tasks,
        plan,
        parallel_backend=parallel_backend,
        parallel_config=parallel_config,
        task_labels=list(models),
        default_backend="loky",
    )
    parts: Dict[str, pd.DataFrame] = {name: summary for name, summary in computed}

    # 以「模型名称」作为最外层行索引纵向拼接，保留 summary 的「统计指标 × 数据集」多层列
    result = pd.concat(parts, names=["模型名称"]) if parts else pd.DataFrame()
    if save is not None and not result.empty:
        from ..excel import dataframe2excel
        from ._parameters import resolve_report_output, save_report_workbook

        writer, worksheet, save_path, owned = resolve_report_output(save, sheet, default="Sheet1")
        dataframe2excel(
            result,
            writer,
            sheet_name=worksheet,
            index=True,
            decimal=None,
            percent_cols=_summary_percent_cols(result.columns),
            color_cols=[column for column in result.columns if column[0] == "KS"],
        )
        if save_path is not None:
            save_report_workbook(writer, save_path, close=owned)
    return result


# 向后兼容别名：旧名称 QuickModelReport 等价于 ModelReport
QuickModelReport = ModelReport

__all__ = ["ModelReport", "QuickModelReport", "auto_model_report", "compare_models"]
