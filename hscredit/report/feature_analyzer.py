"""特征分析模块.

提供特征分箱统计分析与自动化特征分析输出功能，支持多逾期标签、
多逾期天数组合分析以及 Excel 报告生成。
"""

from hscredit.utils.dates import date_groups, frequency_name
from hscredit.utils.arguments import analysis_inputs, binning_options

from ..utils.targets import TargetInput, BoundTargets, bind_targets, reject_legacy_target_keywords

import hashlib
import logging
import os
import re
import threading
from copy import deepcopy
from queue import Empty
from typing import Union, List, Dict, Optional, Tuple, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..excel.writer import _report_color_styles

from ..utils.overdue import make_overdue_target, overdue_label, validate_overdue_operator
from ..core.binning import OptimalBinning, OptimalBinning2D
from ..core.binning._categorical import category_group_label
from ..core.binning._contracts import BinningConstraintViolation, MISSING_BIN_LABEL, parse_numerical_user_splits
from ..core.binning.base import BaseBinning
from ..core.eda._feature_summary import (
    _FeatureProgressReporter,
    _QueueProgressReporter,
)
from ..core.viz import bin_plot, bin_trend_plot, corr_plot, distribution_plot, hist_plot, ks_plot
from ..core.viz.utils import _layout_top_center_legend
from ..core.metrics._binning import (
    add_margins,
    composite_binning_quality,
    compute_bin_stats,
    quadratic_curve_coefficient,
)
from ..excel import dataframe2excel
from ..exceptions import ParallelExecutionError
from ..utils import init_setting
from ..utils.parallel import ParallelWorkload, parallel_execute, resolve_n_jobs, validate_parallel_config
from ._sample_stats import build_group_distribution_table, build_sample_stats_table
from ._parameters import resolve_report_output, validate_report_output, preserve_report_images, save_report_workbook
from .rule_strategy import GroupOrder, _resolve_group_labels

logger = logging.getLogger(__name__)


_BINNING_SUMMARY_METRICS = ("分档KS值", "LIFT值", "指标IV值", "坏样本数", "坏样本率")
_NESTED_BINNING_METHODS = frozenset({"genetic", "or_tools", "cp_sat"})


def _validate_report_parallel(n_jobs, parallel_backend, parallel_config) -> None:
    validate_parallel_config(parallel_backend, parallel_config)
    resolve_n_jobs(n_jobs, task_count=1)


def _figure_path(directory, stem):
    """保留可读文件名，隔离路径分隔符、非法字符和截断后的同名字段。"""
    safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", stem)
    # 为扩展名、摘要及 Windows 任务目录留出空间，兼顾按字节限制文件名的系统。
    budget = max(16, min(180, 235 - len(os.path.abspath(directory))))
    short = safe.encode("utf-8")[:budget].decode("utf-8", errors="ignore")
    if short != stem:
        short += "_" + hashlib.sha256(stem.encode("utf-8")).hexdigest()[:16]
    return os.path.join(directory, short + ".png")


def _safe_close_plot_result(result) -> None:
    """关闭当前绘图调用返回的画布，不影响用户已有的 matplotlib 图。"""
    try:
        candidate = result[0] if isinstance(result, tuple) and result else result
        if hasattr(candidate, "figure"):
            candidate = candidate.figure
        if hasattr(candidate, "savefig"):
            plt.close(candidate)
    except Exception:
        pass


def _binning_has_parallel_children(method: Any, params: Optional[Dict[str, Any]] = None) -> bool:
    """判断一次分箱任务是否包含遗传算法或原生求解器子并行。"""
    params = params or {}
    if params.get("rules") is not None or params.get("binner") is not None:
        return False

    def can_spawn(method_name: Any, n_jobs: Any) -> bool:
        if not isinstance(method_name, str):
            return False
        normalized = method_name.strip().lower()
        return normalized in _NESTED_BINNING_METHODS and n_jobs is not None and n_jobs not in (1, 1.0)

    inherited_n_jobs = params.get("n_jobs", -1)
    if can_spawn(method, inherited_n_jobs):
        return True

    prebinning = params.get("prebinning")
    if isinstance(prebinning, str):
        return can_spawn(prebinning, inherited_n_jobs)
    if isinstance(prebinning, dict):
        return can_spawn(
            prebinning.get("method", "cart"),
            prebinning.get("n_jobs", inherited_n_jobs),
        )

    prebinning_name = prebinning.__class__.__name__.lower() if prebinning is not None else ""
    prebinning_method = next(
        (name for name in _NESTED_BINNING_METHODS if name.replace("_", "") in prebinning_name),
        None,
    )
    return can_spawn(prebinning_method, getattr(prebinning, "n_jobs", inherited_n_jobs))


def _feature_report_workload(
    data: pd.DataFrame,
    task_count: int,
    *,
    has_parallel_children: bool,
    operation: str,
    cost_per_item: float = 12.0,
    parameters: Optional[List[Dict[str, Any]]] = None,
    table_copies: int = 1,
    output_rows_per_task: Optional[int] = None,
) -> ParallelWorkload:
    """按真实dtype和配置估计任务空间，不是RSS硬上限。

    工作区计入字段/标签副本及排序、箱号、掩码等线性数组；结果按配置箱数、
    逾期标签和表副本数估计。求解器内部、Python分配器和绘图缓存不在此估计内。
    """
    column_bytes = data.memory_usage(index=False, deep=True)
    largest_column = int(column_bytes.max()) if len(column_bytes) else 0
    estimates = []
    for params in parameters or [{}]:
        overdue = params.get("overdue")
        overdue_count = len(overdue) if isinstance(overdue, (list, tuple)) else int(overdue is not None)
        dpds = params.get("dpds")
        dpd_count = len(dpds) if isinstance(dpds, (list, tuple, np.ndarray)) else 1
        resolved_target = params.get("target")
        target_count = len(resolved_target) if isinstance(resolved_target, (BoundTargets, dict)) else max(1, overdue_count * dpd_count)
        configured = params.get("max_n_bins")
        configured_bins = int(configured) if isinstance(configured, (int, np.integer)) and configured > 0 else 5
        for config_name in ("rules", "user_splits"):
            rules = params.get(config_name)
            collections = rules.values() if isinstance(rules, dict) else [rules]
            configured_bins = max([configured_bins] + [len(values) + 1 for values in collections if isinstance(values, (list, tuple, np.ndarray))])
        fitted = params.get("binner")
        for item in fitted.values() if isinstance(fitted, dict) else [fitted]:
            configured_bins = max([configured_bins] + list(getattr(item, "n_bins_", {}).values()))
        # 三类保留箱与可选合计行，不能只按普通箱数计算返回表。
        rows = min(len(data) + 3, configured_bins + 3) + int(bool(params.get("margins")))
        table_rows = rows * (target_count if params.get("long_format") else 1)
        outputs = table_rows * table_copies
        metric_columns = 22 if params.get("long_format") else 5 + 17 * target_count
        result_bytes = table_copies * (table_rows * (8 * metric_columns + 256) + 2048)
        working = largest_column * (2 + max(1, overdue_count) + int(params.get("amount") is not None)) + len(data) * 64
        estimates.append((working, result_bytes, outputs))
    return ParallelWorkload(
        task_count=task_count,
        rows=len(data),
        columns=max(1, task_count),
        data_bytes=int(data.memory_usage(deep=True).sum()),
        cost_per_item=cost_per_item,
        capability="thread_safe",
        releases_gil=True,
        has_parallel_children=has_parallel_children,
        operation=operation,
        working_bytes_per_task=max(item[0] for item in estimates),
        result_bytes_per_task=max(item[1] for item in estimates),
        output_rows_per_task=(max(item[2] for item in estimates) if output_rows_per_task is None else output_rows_per_task),
    )


def _feature_stats_call(task):
    """执行单个特征分箱任务；保持为模块级函数以兼容 loky。"""
    feature_name, call_kwargs = task
    return feature_name, feature_bin_stats(feature=feature_name, **call_kwargs)


def _feature_summary_call(task):
    """执行单个 ``方法 × 特征`` 汇总计算任务。"""
    feature_name, method, call_kwargs = task
    table = feature_bin_stats(feature=feature_name, method=method, **call_kwargs)
    return feature_name, method, table


def _feature_efficiency_table_call(task):
    """执行效率报告中的单张分箱表计算，不在 worker 中创建图形。"""
    kind, call_kwargs = task
    return kind, feature_bin_stats(**call_kwargs)


def _feature_binning_attempts(params):
    """只放宽当前字段的约束，优先保留原方法、分箱数与单调方向。"""
    yield params, ""
    changes = []
    if params.get("max_bin_size") is not None:
        params = {**params, "max_bin_size": None}
        changes.append("取消每箱样本上限")
        yield params, "，".join(changes)
    if params.get("min_bin_size", 0.01) not in (None, 1):
        params = {**params, "min_bin_size": 1}
        changes.append("每箱最少 1 条")
        yield params, "，".join(changes)
    relaxed = {}
    if params.get("min_n_bins", 2) > 1:
        relaxed["min_n_bins"] = 1
        changes.append("允许单箱")
    if params.get("monotonic"):
        relaxed["monotonic"] = False
        changes.append("取消单调限制")
    if params.get("min_bad_rate"):
        relaxed["min_bad_rate"] = 0
        changes.append("取消最低坏率限制")
    if relaxed:
        yield {**params, **relaxed}, "，".join(changes)

    # 目标坏率档位、固定切点等专属约束仍无解时，不把专属参数带入单箱统计。
    keep = ("special_codes", "missing_separate", "woe_clip", "del_grey", "overdue_operator", "long_format", "round_digits", "n_jobs", "parallel_backend", "parallel_config")
    single = {key: params[key] for key in keep if key in params}
    yield dict(single, method="quantile", min_n_bins=1, max_n_bins=1, min_bin_size=1, constraint_policy="legacy"), "改用单个普通箱"


def _feature_tables_with_fallback(data, feature, target, desc, margins, amount, params):
    """在并行任务内部处理可识别的约束冲突。订单与金额共用最终拟合的分箱器。"""
    if data.empty or not any(data[column].notna().any() for column in target.columns):
        empty = pd.DataFrame([{"指标名称": feature, "指标含义": desc, "分箱标签": "无有效样本", "样本总数": 0}])
        detail = {"特征名": feature, "降级处理": "保留字段，不拟合分箱", "普通箱数": 0, "最小普通箱样本数": 0, "原因": "按当前缺失值和标签口径筛选后无有效样本"}
        return empty, empty.copy() if amount is not None else None, detail

    reason = ""
    for options, action in _feature_binning_attempts(params):
        try:
            sample, fitted = feature_bin_stats(data, feature, target=target, desc=desc, margins=margins, return_binner=True, **options)
        except (BinningConstraintViolation, ParallelExecutionError) as exc:
            cause = exc
            while isinstance(cause, ParallelExecutionError) and cause.__cause__ is not None:
                cause = cause.__cause__
            if not isinstance(cause, BinningConstraintViolation):
                raise
            reason = reason or str(cause)
            continue
        # return_binner 会额外返回内部箱编号，报告保持原有的展示列。
        sample = sample.loc[:, sample.columns.get_level_values(-1) != "分箱"]
        weighted = None
        if amount is not None:
            weighted = feature_bin_stats(data, feature, target=target, desc=desc, margins=margins, amount=amount, **{**options, "binner": fitted})
        binner = fitted[feature]
        violations = binner.constraint_violations_.get(feature)
        if violations and not action:
            action, reason = "按兼容策略保留原生分箱", "，".join(violations)
        detail = None
        if action:
            counts = binner.bin_tables_[feature]
            ordinary = counts.loc[counts["分箱"] >= 0, "样本总数"]
            detail = {"特征名": feature, "降级处理": action, "普通箱数": len(ordinary), "最小普通箱样本数": int(ordinary.min()) if len(ordinary) else 0, "原因": reason}
        return sample, weighted, detail
    raise BinningConstraintViolation(reason)


def _auto_feature_compute_call(task, *, binning_fallback=False):
    """计算自动报告中的单个特征，不创建图形或接触 Excel 对象。"""
    (
        data,
        feature,
        target,
        overdue,
        dpds,
        dropna,
        use_amount,
        amount,
        feature_desc,
        margins,
        bin_params,
    ) = task
    data, target = bind_targets(data, target, overdue, dpds, bin_params.get("del_grey", False), bin_params.get("overdue_operator", ">"))
    overdue, dpds = None, None
    cols_needed = list(dict.fromkeys([feature] + target.columns))
    if use_amount:
        cols_needed = list(dict.fromkeys(cols_needed + [amount]))
    feature_data = data[cols_needed].copy()
    missing_rate = _feature_missing_rate(data, feature, dropna)

    if isinstance(dropna, bool) and dropna is True:
        feature_data = feature_data.dropna(subset=feature).reset_index(drop=True)
    elif not isinstance(dropna, bool) and isinstance(dropna, (float, int, str)):
        feature_data = feature_data[feature_data[feature] != dropna].reset_index(drop=True)

    fallback = None
    if binning_fallback:
        sample_table, amount_table, fallback = _feature_tables_with_fallback(feature_data, feature, target, feature_desc, margins, amount if use_amount else None, bin_params)
    else:
        sample_table = feature_bin_stats(feature_data, feature, overdue=overdue, dpds=dpds, desc=feature_desc, target=target, margins=margins, **bin_params)
        amount_table = None
        if use_amount:
            amount_table = feature_bin_stats(feature_data, feature, overdue=overdue, dpds=dpds, desc=feature_desc, target=target, amount=amount, margins=margins, **bin_params)
    actual_target = target.columns[0]
    return {
        "feature": feature,
        "missing_rate": missing_rate,
        "sample_table": sample_table,
        "amount_table": amount_table,
        "actual_target": actual_target,
        "fallback": fallback,
    }


def _auto_feature_progress_call(task):
    """执行单个自动报告特征任务，并实时上报开始与完成事件."""
    compute_task, reporter, binning_fallback = task
    feature = compute_task[1]
    if reporter is not None:
        reporter.start(feature)
    try:
        if binning_fallback:
            return _auto_feature_compute_call(compute_task, binning_fallback=True)
        return _auto_feature_compute_call(compute_task)
    finally:
        if reporter is not None:
            reporter.complete(feature)


def _monitor_auto_feature_progress(event_queue, reporter, stop_event) -> None:
    """实时消费进程 worker 事件，并允许本地停止信号解除阻塞."""
    while True:
        try:
            action, feature = event_queue.get(timeout=0.2)
        except Empty:
            if stop_event.is_set():
                return
            continue
        except (EOFError, OSError):
            return
        if action == "stop":
            return
        if action == "start":
            reporter.start(feature)
        elif action == "complete":
            reporter.complete(feature)


def _cleanup_auto_feature_progress(reporter, event_queue, monitor, manager, stop_event) -> None:
    """有界关闭进度资源；清理失败不得覆盖报告计算异常."""
    try:
        if event_queue is not None:
            try:
                event_queue.put(("stop", None))
            except Exception as exc:
                logger.warning("发送特征进度停止事件失败: %s", exc)
                if stop_event is not None:
                    stop_event.set()

        if monitor is not None:
            try:
                monitor.join(timeout=2.0)
                if monitor.is_alive():
                    if stop_event is not None:
                        stop_event.set()
                    if manager is not None:
                        try:
                            manager.shutdown()
                        except Exception as exc:
                            logger.warning("关闭特征进度管理器失败: %s", exc)
                        manager = None
                    monitor.join(timeout=2.0)
                    if monitor.is_alive():
                        logger.warning("特征进度监控线程未在限定时间内退出")
            except Exception as exc:
                logger.warning("关闭特征进度监控线程失败: %s", exc)
    finally:
        if stop_event is not None:
            stop_event.set()
        if manager is not None:
            try:
                manager.shutdown()
            except Exception as exc:
                logger.warning("关闭特征进度管理器失败: %s", exc)
        try:
            reporter.close()
        except Exception as exc:
            logger.warning("关闭特征进度条失败: %s", exc)


def _feature_group_summary_call(task):
    """计算一个 ``方法 × 特征`` 下的全部有序分组。"""
    data, labels, ordered_groups, feature_name, method, params = task
    fitted_binner = _fit_group_summary_binner(data, feature_name, method, params)
    rows = []
    for group in ordered_groups:
        subset = data.loc[labels == group]
        if subset.empty:
            continue
        table = feature_bin_stats(
            data=subset,
            feature=feature_name,
            method=method,
            binner=fitted_binner,
            **params,
        )
        rows.append((str(group), table))
    return feature_name, method, rows


def _benchmark_binning_call(task):
    """计算一个 ``逾期字段 × DPD × 分箱方法`` 的基准结果。"""
    x, y, feature, method, overdue_name, dpd, params = task
    row = {
        "method": f"hscredit-{method}",
        "overdue": overdue_name,
        "dpd": dpd,
    }
    try:
        binner = OptimalBinning(method=method, **params)
        valid_target = y.notna()
        binner.fit(pd.DataFrame({feature: x.loc[valid_target]}), y.loc[valid_target])
        splits = np.asarray(binner.splits_.get(feature, []), dtype=float)
        mask = x.notna() & y.notna()
        xv = x[mask].to_numpy(dtype=float)
        yv = y[mask].to_numpy(dtype=int)
        if len(xv) == 0:
            return {**row, "error": "没有有效样本"}
        bins = np.digitize(xv, splits, right=True)
        bin_stats = compute_bin_stats(bins, yv, round_digits=False)
        valid_stats = bin_stats[bin_stats["分箱"] >= 0].reset_index(drop=True)
        bad_rate = valid_stats["坏样本率"].to_numpy(dtype=float)
        lift = valid_stats["LIFT值"].to_numpy(dtype=float)
        metric_monotonic = params.get("monotonic")
        if metric_monotonic not in {"ascending", "descending", "valley", "peak"}:
            metric_monotonic = "descending" if lift[0] >= lift[-1] else "ascending"
        quadratic_lift = quadratic_curve_coefficient(
            bins=bins,
            y=yv,
            metric="lift",
            monotonic=metric_monotonic,
        )
        composite_score = composite_binning_quality(
            bins=bins,
            y=yv,
            metric="lift",
            monotonic=metric_monotonic,
        )
        diffs = np.diff(bad_rate)
        nonzero_signs = np.sign(diffs)
        nonzero_signs = nonzero_signs[nonzero_signs != 0]
        turns = 0 if len(nonzero_signs) <= 1 else int(np.sum(nonzero_signs[1:] * nonzero_signs[:-1] < 0))
        return {
            **row,
            "n_bins": int(len(splits) + 1),
            "head_lift": float(lift[0]),
            "tail_lift": float(lift[-1]),
            "edge_gap": float(abs(lift[-1] - lift[0])),
            "max_lift": float(np.max(lift)),
            "min_lift": float(np.min(lift)),
            "quadratic_lift": round(float(quadratic_lift), 6),
            "composite_score": round(float(composite_score), 6),
            "monotonic": bool(np.all(diffs >= -1e-12) or np.all(diffs <= 1e-12)),
            "turns": turns,
            "splits": splits.tolist(),
            "lift_seq": np.round(lift, params.get("decimal", 4)).tolist(),
            "bad_rate_seq": np.round(bad_rate, params.get("decimal", 4)).tolist(),
        }
    except Exception as exc:  # 保持基准报告逐方法展示失败原因的既有契约
        return {**row, "error": f"分箱失败：{exc}"}


def _benchmark_binning_wide_table(
    table: pd.DataFrame,
    methods: List[str],
    overdue_columns: List[str],
    dpd_values: List[int],
    overdue_operator: str = ">",
) -> pd.DataFrame:
    """将方法基准长表转换为按逾期标签展开的两层列宽表。"""
    validate_overdue_operator(overdue_operator)
    key_columns = {"分箱方法", "逾期字段", "逾期阈值"}
    metric_columns = [column for column in table.columns if column not in key_columns]
    labels = [(overdue_name, dpd, overdue_label(overdue_name, dpd, overdue_operator)) for overdue_name in overdue_columns for dpd in dpd_values]
    columns = [("分箱详情", "分箱方法")]
    columns.extend((label, metric) for _, _, label in labels for metric in metric_columns)

    method_names = table["分箱方法"].drop_duplicates().tolist() if "分箱方法" in table else []
    method_names.extend(method_name for method_name in (f"hscredit-{method}" for method in methods) if method_name not in method_names)

    rows = []
    for method_name in method_names:
        row = {("分箱详情", "分箱方法"): method_name}
        method_table = table[table["分箱方法"] == method_name]
        for overdue_name, dpd, label in labels:
            matched = method_table[(method_table["逾期字段"] == overdue_name) & (method_table["逾期阈值"] == dpd)]
            values = matched.iloc[0] if not matched.empty else None
            for metric in metric_columns:
                row[(label, metric)] = values[metric] if values is not None else np.nan
        rows.append(row)

    return pd.DataFrame(rows, columns=pd.MultiIndex.from_tuples(columns))


def _feature_missing_rate(data: pd.DataFrame, feature: str, dropna: Union[bool, float, int, str] = False) -> float:
    """计算变量缺失率，和 auto_feature_analysis 的剔除口径保持一致."""
    missing_mask = data[feature].isna()
    if not isinstance(dropna, bool) and isinstance(dropna, (float, int, str)):
        missing_mask = missing_mask | data[feature].eq(dropna)
    return float(missing_mask.mean()) if len(data) > 0 else 0.0


def _auto_feature_target_maps(
    data: pd.DataFrame,
    target: str,
    overdue: Optional[List[str]] = None,
    dpds: Optional[List[Union[int, float]]] = None,
    del_grey: bool = False,
    overdue_operator: str = ">",
    *,
    handle_missing_target="drop",
) -> Tuple[str, List[str], Dict[str, str], Dict[str, np.ndarray]]:
    """生成自动特征分析使用的目标列、展示标签和标签数组.
    :param handle_missing_target: 缺失标签策略：drop 剔除（默认）、positive 归正、negative 归负、raise 报错；与 del_grey 独立。
    """
    frame, targets = bind_targets(
        data,
        target,
        overdue,
        dpds,
        del_grey,
        overdue_operator,
        default_target="target",
        handle_missing_target=handle_missing_target,
    )
    names = targets.names("plain")
    return (
        targets.names("space")[0],
        names,
        dict(zip(names, targets.names("at"))),
        {name: values.to_numpy() for name, values in targets.y_map(frame, "plain").items()},
    )


# feature_binning_summary 支持的摘要指标及其跨分箱聚合方式（取自 feature_bin_stats 的输出列）。
# 聚合方式说明：
#   'sum'      —— 对各分箱（不含合计行）求和
#   'max'      —— 取各分箱的最大值
#   'max_abs'  —— 取各分箱绝对值的最大值
#   'bad_rate' —— 按 sum(坏样本数) / sum(样本总数) 重新计算总体坏样本率
_BINNING_SUMMARY_AGG = {
    "样本总数": "sum",
    "好样本数": "sum",
    "坏样本数": "sum",
    "样本占比": "sum",
    "好样本占比": "sum",
    "坏样本占比": "sum",
    "坏样本率": "bad_rate",
    "分档WOE值": "max_abs",
    "分档IV值": "sum",
    "指标IV值": "max",
    "LIFT值": "max",
    "坏账改善": "max",
    "风险拒绝比": "max",
    "累积LIFT值": "max",
    "累积坏账改善": "max",
    "累计风险拒绝比": "max",
    "累积好样本数": "max",
    "累积坏样本数": "max",
    "分档KS值": "max",
}


def _normalize_binning_summary_metrics(metrics: Union[str, List[str]]) -> List[str]:
    """标准化摘要指标并保持传入顺序（去重、校验是否受支持）。"""
    normalized = [metrics] if isinstance(metrics, str) else list(metrics)
    if not normalized:
        raise ValueError("metrics 不能为空")

    invalid = [metric for metric in normalized if metric not in _BINNING_SUMMARY_AGG]
    if invalid:
        raise ValueError(f"不支持的metrics: {invalid}，可选: {list(_BINNING_SUMMARY_AGG)}")

    seen = set()
    deduped = []
    for metric in normalized:
        if metric not in seen:
            seen.add(metric)
            deduped.append(metric)
    return deduped


# 长格式（逾期标签按行堆叠）分箱表的标准列顺序
_LONG_FORMAT_COLUMNS = (
    "指标名称",
    "指标含义",
    "逾期标签",
    "分箱标签",
    "样本总数",
    "样本占比",
    "好样本数",
    "坏样本数",
    "好样本占比",
    "坏样本占比",
    "坏样本率",
    "分档WOE值",
    "分档IV值",
    "指标IV值",
    "LIFT值",
    "坏账改善",
    "风险拒绝比",
    "累积LIFT值",
    "累积坏账改善",
    "累计风险拒绝比",
    "累积好样本数",
    "累积坏样本数",
    "分档KS值",
)


def _summary_display_name(target_name: Any) -> Any:
    """将目标名称转换为摘要展示名称（ ``MOB1_3+`` → ``MOB1@3`` ）。"""
    if isinstance(target_name, str) and target_name.endswith("+") and "_" in target_name:
        overdue_name, dpd = target_name[:-1].rsplit("_", 1)
        return f"{overdue_name}@{dpd}"
    return target_name


def _reorder_long_format_columns(table: pd.DataFrame) -> pd.DataFrame:
    """按  :data:`_LONG_FORMAT_COLUMNS`  重排长格式分箱表列顺序，保留未列出的额外列。"""
    ordered = [col for col in _LONG_FORMAT_COLUMNS if col in table.columns]
    extras = [col for col in table.columns if col not in _LONG_FORMAT_COLUMNS]
    return table[ordered + extras]


def _normalize_binning_summary_methods(methods: Union[str, List[str]]) -> List[str]:
    """标准化分箱方法并保持传入顺序。

    内置算法走 :meth:`OptimalBinning.validate_method` 校验（大小写/空白归一化）。
    ``custom`` 是报告层的独立展示项，使用调用者提供的切点或分箱器。
    """
    raw = [methods] if isinstance(methods, str) else list(methods)
    if not raw:
        raise ValueError("methods 不能为空")

    normalized, invalid = [], []
    for method in raw:
        if isinstance(method, str) and method.strip().lower() == "custom":
            normalized.append("custom")
            continue
        try:
            normalized.append(OptimalBinning.validate_method(method))
        except ValueError:
            invalid.append(method)
    if invalid:
        raise ValueError(f"不支持的methods: {invalid}，可选: {[*OptimalBinning.VALID_METHODS, 'custom']}")
    if len(normalized) != len(set(normalized)):
        raise ValueError("methods 不能包含重复的分箱方法")
    return normalized


def _normalize_binning_summary_params(
    methods: List[str],
    bin_params: Optional[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """将全局或按方法配置的分箱参数展开为方法参数字典。"""
    if bin_params is None:
        return {method: {} for method in methods}
    if not isinstance(bin_params, dict):
        raise TypeError("bin_params 必须是字典")

    supported_methods = {*OptimalBinning.VALID_METHODS, "custom"}
    method_keys = set(bin_params).intersection(supported_methods)
    if method_keys:
        unknown = set(bin_params).difference(supported_methods)
        if unknown or any(not isinstance(value, dict) for value in bin_params.values()):
            raise ValueError("多层 bin_params 必须使用 method 作为 key、字典作为 value")
        return {method: dict(bin_params.get(method, {})) for method in methods}

    return {method: dict(bin_params) for method in methods}


def _summary_target_columns(table: pd.DataFrame) -> List[Tuple[str, str]]:
    """返回分箱表中的目标名称及其摘要展示名称。"""
    if not isinstance(table.columns, pd.MultiIndex):
        return [("", "")]

    targets = []
    for target_name in table.columns.get_level_values(0):
        if target_name == "分箱详情" or target_name in [item[0] for item in targets]:
            continue
        targets.append(
            (
                target_name,
                table.attrs.get("target_display_names", {}).get(target_name, _summary_display_name(target_name)),
            )
        )
    return targets


def _binning_summary_frame(rows, dimensions, metrics, targets):
    """显式单标签使用平面列，标签字典与逾期定义保留指标和标签两个维度。"""
    labels = targets.names("at")
    columns = [("分箱详情", field) for field in dimensions] + [(metric, label) for metric in metrics for label in labels]
    result = pd.DataFrame(rows).reindex(columns=pd.MultiIndex.from_tuples(columns))
    if targets.mode == "target" and not targets.explicit_multi and len(labels) == 1:
        result.columns = [*dimensions, *metrics]
    return result


def _aggregate_summary_metrics(valid: pd.DataFrame, resolve, metrics: List[str]) -> Dict[str, float]:
    """按  :data:`_BINNING_SUMMARY_AGG`  定义的聚合方式汇总单个目标的指标。

    :param valid: 已剔除合计行的分箱明细
    :param resolve: 指标名 → 实际列键 的映射函数（兼容单层/多级表头）
    :param metrics: 需要汇总的指标列表
    """
    aggregated: Dict[str, float] = {}
    for metric in metrics:
        kind = _BINNING_SUMMARY_AGG[metric]
        if kind == "bad_rate":
            bad_count = pd.to_numeric(valid[resolve("坏样本数")], errors="coerce").sum()
            sample_count = pd.to_numeric(valid[resolve("样本总数")], errors="coerce").sum()
            aggregated[metric] = bad_count / sample_count if sample_count else np.nan
            continue
        series = pd.to_numeric(valid[resolve(metric)], errors="coerce")
        if kind == "sum":
            aggregated[metric] = series.sum()
        elif kind == "max_abs":
            aggregated[metric] = series.abs().max()
        else:  # 'max'
            aggregated[metric] = series.max()
    return aggregated


def _summarize_binning_table(
    table: pd.DataFrame,
    single_target_name: str = "",
    metrics: Union[str, List[str]] = _BINNING_SUMMARY_METRICS,
) -> Dict[Tuple[str, str], float]:
    """按目标汇总一个特征、一个方法的分箱结果。"""
    metrics = _normalize_binning_summary_metrics(metrics)
    multi_columns = isinstance(table.columns, pd.MultiIndex)
    result: Dict[Tuple[str, str], float] = {}

    # 长格式：逾期标签按行堆叠，按 ``逾期标签`` 分组逐目标汇总
    if not multi_columns and "逾期标签" in table.columns:
        for target_name, group in table.groupby("逾期标签", sort=False):
            valid = group.loc[group["分箱标签"].astype(str) != "合计"]
            display_name = table.attrs.get("target_display_names", {}).get(target_name, _summary_display_name(target_name))
            for metric, value in _aggregate_summary_metrics(valid, lambda m: m, metrics).items():
                result[(metric, display_name)] = value
        return result

    label_column = ("分箱详情", "分箱标签") if multi_columns else "分箱标签"
    valid = table.loc[table[label_column].astype(str) != "合计"]

    target_columns = _summary_target_columns(table)
    if not multi_columns:
        target_columns = [("", single_target_name)]

    for target_name, display_name in target_columns:

        def resolve(metric: str, _target=target_name):
            # 单层表头直接取列名；多级表头优先取目标层，样本数等公共列回落到"分箱详情"
            if not multi_columns:
                return metric
            if (_target, metric) in valid.columns:
                return (_target, metric)
            if ("分箱详情", metric) in valid.columns:
                return ("分箱详情", metric)
            return (_target, metric)

        for metric, value in _aggregate_summary_metrics(valid, resolve, metrics).items():
            result[(metric, display_name)] = value
    return result


@analysis_inputs("data", roles=("amount",), feature_alias=True)
def feature_binning_summary(
    data: pd.DataFrame,
    feature: Union[str, List[str]] = None,
    methods: Union[str, List[str]] = "mdlp",
    bin_params: Optional[Dict[str, Any]] = None,
    target: Optional[TargetInput] = None,
    overdue: Optional[Union[str, List[str]]] = None,
    dpds: Optional[Union[int, float, List[Union[int, float]]]] = None,
    desc: Optional[Union[str, Dict[str, str]]] = None,
    max_n_bins: int = 5,
    min_n_bins: int = 2,
    min_bin_size: Optional[Union[float, int]] = 0.01,
    max_bin_size: Optional[Union[float, int]] = None,
    min_bad_rate: float = 0.0,
    missing_separate: bool = True,
    prebinning: Optional[Union[str, BaseBinning, Dict]] = None,
    prebinning_params: Optional[Dict[str, Any]] = None,
    special_codes: Optional[List] = None,
    cat_cutoff: Optional[Union[float, int]] = None,
    random_state: Optional[int] = None,
    decimal: int = 4,
    woe_clip: Optional[float] = None,
    del_grey: bool = False,
    margins: bool = False,
    amount: Optional[str] = None,
    verbose: int = 0,
    monotonic: Optional[Union[str, bool]] = None,
    long_format: bool = False,
    metrics: Union[str, List[str]] = _BINNING_SUMMARY_METRICS,
    n_jobs: Union[int, float] = -1,
    parallel_backend: Optional[str] = None,
    parallel_config: Optional[Dict[str, Any]] = None,
    *,
    overdue_operator: str = ">",
    features=None,
    handle_missing_target="drop",
    **kwargs,
) -> Tuple[Dict[str, Dict[str, pd.DataFrame]], pd.DataFrame]:
    """对一个或多个字段执行多种分箱，并生成跨方法摘要。

    ``bin_params`` 支持两种格式：单层参数应用于所有方法；以 method 为 key、
    参数字典为 value 的多层参数仅应用于对应方法。参数优先级为
    ``bin_params > 显式公共算法参数/kwargs`` ；标签定义和剔灰口径由顶层统一。

    ``methods`` 还支持 ``"custom"``，用于独立展示自定义分箱。需在该方法的
    ``bin_params`` 中传入覆盖全部特征的 ``rules`` 或 ``binner``；例如先用训练集
    ``data[feature].quantile([...])`` 生成切点，再通过 ``rules={feature: 切点列表}``
    在评估集统计。缺少某个字段的自定义规则时明确报错，不回退到自动分箱。

    ``long_format`` 控制 ``binning_tables`` 中每张分箱表的输出格式：默认 ``False``
    沿用原多级表头样式（多目标时按列展开）；设为 ``True`` 时每张表按 ``逾期标签``
    列将各目标纵向堆叠输出（透传给  :func:`feature_bin_stats` ）。摘要 ``binning_summary``
    的结构不受影响。

    ``metrics`` 指定 ``binning_summary`` 中按目标汇总的指标及其展示顺序，默认
    ``['分档KS值', 'LIFT值', '指标IV值', '坏样本数', '坏样本率']`` 。可选值为
    :func:`feature_bin_stats`  输出的指标列，各指标的跨分箱聚合方式如下（合计行不参与）：

    - **求和（sum）** ： ``样本总数`` / ``好样本数`` / ``坏样本数`` / ``分档IV值`` /
      ``样本占比`` / ``好样本占比`` / ``坏样本占比``

    - **取最大值（max）** ： ``指标IV值`` / ``LIFT值`` / ``坏账改善`` / ``风险拒绝比`` /
      ``累积LIFT值`` / ``累积坏账改善`` / ``累计风险拒绝比`` / ``累积好样本数`` /
      ``累积坏样本数`` / ``分档KS值``

    - **取绝对值最大值（max_abs）** ： ``分档WOE值``

    - **总体坏样本率（bad_rate）** ： ``坏样本率`` 按 ``sum(坏样本数) / sum(样本总数)`` 重新计算

    传入不受支持的指标将抛出 ``ValueError`` 。

    :param features: 字段集合入口，支持字符串或一维字段序列；默认 ``None`` ，不可与 ``feature`` 同时指定。
    :param methods: 方法名或方法列表，默认 ``"mdlp"`` ；可用值见  :attr:`OptimalBinning.VALID_METHODS` 。
    :param metrics: 摘要指标名或列表；默认包含 KS、LIFT、IV、坏样本数和坏样本率，聚合口径见上文。
    :param bin_params: 公共或按方法配置的分箱参数字典，默认 ``None`` ；覆盖同名公共算法参数。
    :param kwargs: 传递给分箱统计的扩展关键字参数；分箱算法参数优先放入 ``bin_params`` 。

    :param data: 数据集
    :param feature: 默认值为 ``None`` 。特征名称或特征名称列表
    :param target: 默认值为 ``None`` 。支持列名、一维 Series/ndarray/list、callable，
        或 ``{标签名: 标签数据或 callable}``；与 ``overdue+dpds`` 互斥。
        callable 接收当前完整 DataFrame；Series 按索引对齐，数组和列表按行位置对应。
    :param overdue: 默认值为 ``None`` 。逾期天数字段名或字段名序列；与 ``dpds`` 必须同时传入，
        与 ``target`` 互斥，标签方向由 ``overdue_operator`` 控制。
    :param dpds: 默认值为 ``None`` 。逾期阈值标量或非空序列，支持整数或小数；
        必须与 ``overdue`` 同时传入。按 ``overdue × dpds`` 组合生成标签。
    :param desc: 默认值为 ``None`` 。特征描述，支持 str（单个特征）或 dict（多个特征）
    :param max_n_bins: 最大分箱数，默认为5
    :param min_n_bins: 最小分箱数，默认为2
    :param min_bin_size: 每箱最小样本数或占比，默认为0.01；None表示不限制最小样本数
    :param max_bin_size: 每箱最大样本数或占比，默认为None（不限制）
    :param min_bad_rate: 每箱最小坏样本率，默认为0.0。坏样本率低于该值的分箱将与相邻
        分箱合并；无论该参数取值，坏样本率为 0/1 的退化分箱都会被合并以避免 WOE 异常
        （等宽 uniform / 等频 quantile 为保持切分结构精确，不参与该约束）

    :param missing_separate: 是否将缺失值单独分为一箱，默认为True
    :param prebinning: 预分箱方法，支持:

        - str: 预分箱方法名（所有VALID_METHODS中的方法都可作为预分箱方法）

        - BaseBinning: 预分箱器实例

        - Dict: 预分箱配置，如 {'method': 'cart', 'max_n_bins': 20}

        默认为None（不进行预分箱）

    :param prebinning_params: 默认值为 ``None`` 。预分箱参数，当prebinning为str时使用
    :param special_codes: 特殊值列表，默认为None
    :param cat_cutoff: 数值字段转为类别字段的识别阈值，默认 ``None`` （数值字段保持数值型）。
        ``0 < cat_cutoff < 1`` 时，非缺失唯一值数 / 非缺失样本数不超过该比例即按类别处理；
        ``cat_cutoff >= 1`` 时，唯一值数不超过 ``int(cat_cutoff)`` 即按类别处理。
        字符串、category 和布尔字段本身按类别处理；该参数不用于合并低频类别。

    :param random_state: 随机种子，默认为None
    :param decimal: 数值型切分点保留的小数位数，默认为4
    :param woe_clip: WOE值截断阈值，默认为None
        当某个分箱无坏样本或无好样本时，WOE可能变得极大（如±10以上），
        这会导致评分卡中对应分箱的分数异常。
        设置此参数可将WOE限制在[-woe_clip, woe_clip]范围内。

    :param del_grey: 是否逐标签剔除灰客户。``target`` 模式剔除非 0/1 的非缺失值；缺失由 handle_missing_target 独立处理；
        逾期模式下 ``>`` 剔除 ``(0, DPD]``，``>=`` 剔除 ``(0, DPD)``，
        ``<``、``<=`` 不设置灰区。各标签独立计算有效样本分母。
        默认 False；显式标签中非 0/1 值按 0 计算，逾期标签按比较结果计算。
    :param margins: 是否在分箱表最后添加合计行，默认 False

        - True: 在最后一行显示合计，缺失值和特殊值放在正常分箱之后、合计之前

    :param amount: 默认值为 ``None`` 。金额字段名称，用于金额口径分析。传入后会增加金额总数、金额占比等指标
    :param verbose: 是否输出详细信息，默认为False
    :param monotonic: 坏样本率单调性约束，默认为False

        - False: 不要求单调性

        - True 或 'auto': 自动检测最佳趋势（允许单增、单减、正U、倒U）

        - 'auto_asc_desc': 自动检测，但只允许单增或单减（不允许U型）

        - 'auto_heuristic': 使用启发式方法自动检测

        - 'ascending': 强制坏样本率递增

        - 'descending': 强制坏样本率递减

        - 'peak': 允许单峰形态(先升后降，倒U型)

        - 'valley': 允许单谷形态(先降后升，正U型)

        - 'peak_heuristic': 使用启发式方法检测峰值

        - 'valley_heuristic': 使用启发式方法检测谷值

    :param long_format: 分箱表输出格式，默认 False

        - False: 沿用原样式。多目标时使用多级表头（ ``分箱详情`` + 各逾期标签）按列展开

        - True: 长格式输出。各逾期标签纵向堆叠，新增 ``逾期标签`` 列标识目标，
          列顺序为 指标名称/指标含义/逾期标签/分箱标签/样本总数/样本占比/好样本数/坏样本数/...
          单目标时同样会输出 ``逾期标签`` 列。 ``margins=True`` 时按各逾期标签分组分别追加合计行

    :param parallel_config: 默认值为 ``None`` 。并行配置字典或 ``None`` 。支持 ``adaptive`` 、 ``prefer`` 、 ``require`` 、
        ``batch_size`` 、 ``pre_dispatch`` 、 ``max_nbytes`` 、 ``mmap_mode`` 、
        ``temp_folder`` 、 ``timeout`` 、 ``verbose`` 、 ``inner_max_num_threads`` 、
        ``backend_kwargs`` ；并行数和后端应分别通过对应公共参数传入。

    :type parallel_config: Optional[Dict[str, Any]]

    :param parallel_backend: joblib 后端名称，默认 ``None`` 由模块选择；常用 ``"threading"`` 、
        ``"loky"`` 、 ``"multiprocessing"`` ，也可使用已注册后端。
        显式后端必须与 ``parallel_config`` 中的共享内存要求兼容。

    :type parallel_backend: Optional[str]

    :param n_jobs: 并行总预算，默认 ``-1`` 自动按物理核与工作量调度； ``1`` 或 ``None`` 为串行，
        正整数为 worker 上限， ``0 < n_jobs < 1`` 为物理核比例（向上取整）。
        不接受布尔值、 ``0`` 或小于 ``-1`` 的值；嵌套任务共享总预算。

    :type n_jobs: Union[int, float]

    :return: ``(binning_tables, binning_summary)`` 。分箱表结构为
        ``{feature: {method: binning_table}}`` ，直接传入单标签时摘要为单层列，标签字典或 overdue + dpds 使用（指标，坏率标签）两级列。

    **参考样例**

    >>> tables, summary = feature_binning_summary(
    ...     data, ['score', 'age'], methods=['quantile', 'mdlp'],
    ...     overdue='MOB1', dpds=[3, 1, 0], max_n_bins=5,
    ...     bin_params={'mdlp': {'min_bin_size': 0.1}},
    ... )

    :param overdue_operator: 逾期标签比较符，支持 ``>`` 、 ``>=`` 、 ``<`` 、 ``<=`` ，默认 ``>`` 。
        满足比较条件记为坏样本(1)，否则为好样本(0)。
        ``del_grey=True`` 时， ``>`` 剔除 ``(0, dpd]`` ， ``>=`` 剔除 ``(0, dpd)`` ；
        ``<`` 和 ``<=`` 暂无灰客户，保留参数但不剔除样本。

    :type overdue_operator: str

    :param handle_missing_target: 缺失标签策略，默认 drop 剔除；positive 归为正样本，negative 归为负样本，raise 报错。与 del_grey 独立。
    """
    validate_overdue_operator(overdue_operator)
    reject_legacy_target_keywords(kwargs)
    data, target = bind_targets(
        data,
        target,
        overdue,
        dpds,
        del_grey,
        overdue_operator,
        handle_missing_target=handle_missing_target,
    )
    overdue, dpds = None, None
    features = [feature] if isinstance(feature, str) else list(feature)
    if not features:
        raise ValueError("feature 不能为空")
    missing_features = [name for name in features if name not in data.columns]
    if missing_features:
        raise KeyError(f"数据中不存在字段: {missing_features}")

    normalized_methods = _normalize_binning_summary_methods(methods)
    normalized_metrics = _normalize_binning_summary_metrics(metrics)
    per_method_params = _normalize_binning_summary_params(normalized_methods, bin_params)
    common_params = {
        "target": target,
        "overdue": overdue,
        "dpds": dpds,
        "overdue_operator": overdue_operator,
        "desc": desc,
        "max_n_bins": max_n_bins,
        "min_n_bins": min_n_bins,
        "min_bin_size": min_bin_size,
        "max_bin_size": max_bin_size,
        "min_bad_rate": min_bad_rate,
        "missing_separate": missing_separate,
        "prebinning": prebinning,
        "prebinning_params": prebinning_params,
        "special_codes": special_codes,
        "cat_cutoff": cat_cutoff,
        "random_state": random_state,
        "decimal": decimal,
        "woe_clip": woe_clip,
        "del_grey": del_grey,
        "margins": margins,
        "amount": amount,
        "verbose": verbose,
        "monotonic": monotonic,
        "long_format": long_format,
        **kwargs,
    }

    binning_tables = {name: {} for name in features}
    summary_rows = []
    single_target_name = target.names("at")[0]

    tasks = []
    for method in normalized_methods:
        method_params = {
            **common_params,
            **per_method_params[method],
            "target": target,
            "overdue": None,
            "dpds": None,
            "del_grey": del_grey,
            "overdue_operator": overdue_operator,
        }
        for reserved in ("data", "feature", "method", "return_rules"):
            method_params.pop(reserved, None)
        for name in features:
            call_kwargs = dict(method_params)
            call_kwargs["data"] = data
            call_kwargs.setdefault("n_jobs", -1)
            call_kwargs.setdefault("parallel_backend", parallel_backend)
            call_kwargs.setdefault("parallel_config", parallel_config)
            tasks.append((name, method, call_kwargs))

    has_parallel_children = any(_binning_has_parallel_children(method, params) for _, method, params in tasks)
    results = parallel_execute(
        _feature_summary_call,
        tasks,
        n_jobs=n_jobs,
        parallel_backend=parallel_backend,
        parallel_config=parallel_config,
        task_labels=[f"{method}:{name}" for name, method, _ in tasks],
        default_backend="threading",
        has_parallel_children=has_parallel_children,
        workload=_feature_report_workload(
            data,
            len(tasks),
            has_parallel_children=has_parallel_children,
            operation="特征分箱汇总",
            parameters=[task[2] for task in tasks],
        ),
    )
    for name, method, table in results:
        binning_tables[name][method] = table
        row = {("分箱详情", "分箱方法"): method, ("分箱详情", "指标名称"): name}
        row.update(_summarize_binning_table(table, single_target_name=single_target_name, metrics=normalized_metrics))
        summary_rows.append(row)

    binning_summary = _binning_summary_frame(summary_rows, ["分箱方法", "指标名称"], normalized_metrics, target)
    return binning_tables, binning_summary


def _fit_group_summary_binner(
    data: pd.DataFrame,
    feature: str,
    method: str,
    params: Dict[str, Any],
) -> BaseBinning:
    """在全量数据上拟合分组分析使用的统一分箱器。"""
    if method == "custom":
        custom_params = {**params, "margins": False, "return_rules": False, "return_binner": True}
        _, binners = feature_bin_stats(data, feature, method=method, **custom_params)
        return binners[feature]
    overdue = params.get("overdue")
    dpds = params.get("dpds")
    target = params.get("target")
    overdue_operator = params.get("overdue_operator", ">")

    data, targets = bind_targets(data, target, overdue, dpds, params.get("del_grey", False), overdue_operator)
    selected = targets.columns[0]
    for column in targets.columns:
        if data[column].dropna().nunique() == 2:
            selected = column
            break
    valid = data[selected].notna()
    train_data, y_train = data.loc[valid, [feature]], data.loc[valid, selected]

    binner_param_names = {
        "max_n_bins",
        "min_n_bins",
        "min_bin_size",
        "max_bin_size",
        "min_bad_rate",
        "missing_separate",
        "prebinning",
        "prebinning_params",
        "special_codes",
        "cat_cutoff",
        "random_state",
        "decimal",
        "woe_clip",
        "verbose",
        "monotonic",
    }
    binner_params = {name: params[name] for name in binner_param_names if name in params}
    stats_only_params = {
        "target",
        "overdue",
        "dpds",
        "overdue_operator",
        "desc",
        "del_grey",
        "margins",
        "amount",
        "long_format",
        "return_cols",
        "return_rules",
        "binner",
        "rules",
    }
    binner_params.update({name: value for name, value in params.items() if name not in binner_param_names and name not in stats_only_params})

    if method == "mdlp":
        binner_params.setdefault("lift_refine", True)
        binner_params.setdefault("lift_focus_weight", 3.0)
        binner_params.setdefault("sample_stability_weight", 0.2)
        binner_params.setdefault("monotonic_bonus_weight", 0.4)
        binner_params.setdefault("lift_refine_max_bins", binner_params.get("max_n_bins", 5))
    elif method == "quantile":
        binner_params.setdefault("lift_refine", False)
        binner_params.setdefault("min_bin_size", 0)

    binner = OptimalBinning(method=method, **binner_params)
    binner.fit(train_data[[feature]], y_train)
    return binner


@analysis_inputs("data", roles=("date", "group", "amount"), feature_alias=True)
def feature_group_binning_summary(
    data: pd.DataFrame,
    feature: Union[str, List[str]] = None,
    methods: Union[str, List[str]] = "mdlp",
    date: Optional[str] = None,
    freq: str = "M",
    group: Optional[str] = None,
    group_order: GroupOrder = "asc",
    dropna: bool = True,
    bin_params: Optional[Dict[str, Any]] = None,
    target: Optional[TargetInput] = None,
    overdue: Optional[Union[str, List[str]]] = None,
    dpds: Optional[Union[int, float, List[Union[int, float]]]] = None,
    desc: Optional[Union[str, Dict[str, str]]] = None,
    max_n_bins: int = 5,
    min_n_bins: int = 2,
    min_bin_size: Optional[Union[float, int]] = 0.01,
    max_bin_size: Optional[Union[float, int]] = None,
    min_bad_rate: float = 0.0,
    missing_separate: bool = True,
    prebinning: Optional[Union[str, BaseBinning, Dict]] = None,
    prebinning_params: Optional[Dict[str, Any]] = None,
    special_codes: Optional[List] = None,
    cat_cutoff: Optional[Union[float, int]] = None,
    random_state: Optional[int] = None,
    decimal: int = 4,
    woe_clip: Optional[float] = None,
    del_grey: bool = False,
    margins: bool = False,
    amount: Optional[str] = None,
    verbose: int = 0,
    monotonic: Optional[Union[str, bool]] = None,
    long_format: bool = False,
    metrics: Union[str, List[str]] = _BINNING_SUMMARY_METRICS,
    n_jobs: Union[int, float] = -1,
    parallel_backend: Optional[str] = None,
    parallel_config: Optional[Dict[str, Any]] = None,
    *,
    overdue_operator: str = ">",
    features=None,
    handle_missing_target="drop",
    **kwargs,
) -> Tuple[Dict[str, Dict[str, Dict[str, pd.DataFrame]]], pd.DataFrame]:
    """统计日期周期或类别分组下的特征分箱效果。

    分箱器在全量数据上拟合一次，各分组复用同一套分箱规则，因此不同日期周期或
    类别分组下的坏样本率、LIFT、KS、IV 等指标可以直接横向比较。

    :param features: 字段集合入口，支持字符串或一维字段序列；默认 ``None`` ，不可与 ``feature`` 同时指定。
    :param kwargs: 传递给分箱统计的扩展关键字参数；分箱算法参数优先放入 ``bin_params`` 。

    :param target: 默认值为 ``None`` 。支持列名、一维 Series/ndarray/list、callable，
        或 ``{标签名: 标签数据或 callable}``；与 ``overdue+dpds`` 互斥。
        callable 接收当前完整 DataFrame；Series 按索引对齐，数组和列表按行位置对应。
    :param overdue: 默认值为 ``None`` 。逾期天数字段名或字段名序列；与 ``dpds`` 必须同时传入，
        与 ``target`` 互斥，标签方向由 ``overdue_operator`` 控制。
    :param dpds: 默认值为 ``None`` 。逾期阈值标量或非空序列，支持整数或小数；
        必须与 ``overdue`` 同时传入。按 ``overdue × dpds`` 组合生成标签。
    :param desc: 默认值为 ``None`` 。特征描述，支持 str（单个特征）或 dict（多个特征）
    :param max_n_bins: 最大分箱数，默认为5
    :param min_n_bins: 最小分箱数，默认为2
    :param min_bin_size: 每箱最小样本数或占比，默认为0.01；None表示不限制最小样本数
    :param max_bin_size: 每箱最大样本数或占比，默认为None（不限制）
    :param min_bad_rate: 每箱最小坏样本率，默认为0.0。坏样本率低于该值的分箱将与相邻
        分箱合并；无论该参数取值，坏样本率为 0/1 的退化分箱都会被合并以避免 WOE 异常
        （等宽 uniform / 等频 quantile 为保持切分结构精确，不参与该约束）

    :param missing_separate: 是否将缺失值单独分为一箱，默认为True
    :param prebinning: 预分箱方法，支持:

        - str: 预分箱方法名（所有VALID_METHODS中的方法都可作为预分箱方法）

        - BaseBinning: 预分箱器实例

        - Dict: 预分箱配置，如 {'method': 'cart', 'max_n_bins': 20}

        默认为None（不进行预分箱）

    :param prebinning_params: 默认值为 ``None`` 。预分箱参数，当prebinning为str时使用
    :param special_codes: 特殊值列表，默认为None
    :param cat_cutoff: 数值字段转为类别字段的识别阈值，默认 ``None`` （数值字段保持数值型）。
        ``0 < cat_cutoff < 1`` 时，非缺失唯一值数 / 非缺失样本数不超过该比例即按类别处理；
        ``cat_cutoff >= 1`` 时，唯一值数不超过 ``int(cat_cutoff)`` 即按类别处理。
        字符串、category 和布尔字段本身按类别处理；该参数不用于合并低频类别。

    :param random_state: 随机种子，默认为None
    :param decimal: 数值型切分点保留的小数位数，默认为4
    :param woe_clip: WOE值截断阈值，默认为None
        当某个分箱无坏样本或无好样本时，WOE可能变得极大（如±10以上），
        这会导致评分卡中对应分箱的分数异常。
        设置此参数可将WOE限制在[-woe_clip, woe_clip]范围内。

    :param del_grey: 是否逐标签剔除灰客户。``target`` 模式剔除非 0/1 的非缺失值；缺失由 handle_missing_target 独立处理；
        逾期模式下 ``>`` 剔除 ``(0, DPD]``，``>=`` 剔除 ``(0, DPD)``，
        ``<``、``<=`` 不设置灰区。各标签独立计算有效样本分母。
        默认 False；显式标签中非 0/1 值按 0 计算，逾期标签按比较结果计算。
    :param margins: 是否在分箱表最后添加合计行，默认 False

        - True: 在最后一行显示合计，缺失值和特殊值放在正常分箱之后、合计之前

    :param amount: 默认值为 ``None`` 。金额字段名称，用于金额口径分析。传入后会增加金额总数、金额占比等指标
    :param verbose: 是否输出详细信息，默认为False
    :param monotonic: 坏样本率单调性约束，默认为False

        - False: 不要求单调性

        - True 或 'auto': 自动检测最佳趋势（允许单增、单减、正U、倒U）

        - 'auto_asc_desc': 自动检测，但只允许单增或单减（不允许U型）

        - 'auto_heuristic': 使用启发式方法自动检测

        - 'ascending': 强制坏样本率递增

        - 'descending': 强制坏样本率递减

        - 'peak': 允许单峰形态(先升后降，倒U型)

        - 'valley': 允许单谷形态(先降后升，正U型)

        - 'peak_heuristic': 使用启发式方法检测峰值

        - 'valley_heuristic': 使用启发式方法检测谷值

    :param long_format: 分箱表输出格式，默认 False

        - False: 沿用原样式。多目标时使用多级表头（ ``分箱详情`` + 各逾期标签）按列展开

        - True: 长格式输出。各逾期标签纵向堆叠，新增 ``逾期标签`` 列标识目标，
          列顺序为 指标名称/指标含义/逾期标签/分箱标签/样本总数/样本占比/好样本数/坏样本数/...
          单目标时同样会输出 ``逾期标签`` 列。 ``margins=True`` 时按各逾期标签分组分别追加合计行

    :param parallel_config: 默认值为 ``None`` 。并行配置字典或 ``None`` 。支持 ``adaptive`` 、 ``prefer`` 、 ``require`` 、
        ``batch_size`` 、 ``pre_dispatch`` 、 ``max_nbytes`` 、 ``mmap_mode`` 、
        ``temp_folder`` 、 ``timeout`` 、 ``verbose`` 、 ``inner_max_num_threads`` 、
        ``backend_kwargs`` ；并行数和后端应分别通过对应公共参数传入。

    :type parallel_config: Optional[Dict[str, Any]]

    :param parallel_backend: joblib 后端名称，默认 ``None`` 由模块选择；常用 ``"threading"`` 、
        ``"loky"`` 、 ``"multiprocessing"`` ，也可使用已注册后端。
        显式后端必须与 ``parallel_config`` 中的共享内存要求兼容。

    :type parallel_backend: Optional[str]

    :param n_jobs: 并行总预算，默认 ``-1`` 自动按物理核与工作量调度； ``1`` 或 ``None`` 为串行，
        正整数为 worker 上限， ``0 < n_jobs < 1`` 为物理核比例（向上取整）。
        不接受布尔值、 ``0`` 或小于 ``-1`` 的值；嵌套任务共享总预算。

    :type n_jobs: Union[int, float]

    :param data: 原始明细数据
    :type data: pd.DataFrame
    :param feature: 默认值为 ``None`` 。待分析特征名或特征名列表
    :type feature: Union[str, List[str]]
    :param methods: 默认值为 ``'mdlp'`` 。分箱方法或方法列表
    :type methods: Union[str, List[str]]
    :param date: 默认值为 ``None`` 。日期字段，与 ``freq`` 配合生成时间分组；与 ``group`` 二选一
    :type date: Optional[str]
    :param freq: 日期分组频率，默认 ``"M"`` （月末），接受 pandas 日期偏移频率，
        如 ``"D"`` 、 ``"W-MON"`` 、 ``"MS"`` 、 ``"ME"`` 、 ``"QE"`` ；兼容旧别名 ``M/Q/Y`` 。

    :type freq: str
    :param group: 默认值为 ``None`` 。类别分组字段；与 ``date`` 二选一
    :type group: Optional[str]
    :param group_order: 分组顺序： ``"asc"`` （默认）升序， ``"desc"`` 降序，
        ``"appearance"`` 按出现顺序；也支持排序函数或显式组名列表。

    :type group_order: GroupOrder
    :param dropna: 默认值为 ``True`` 。是否删除分组字段缺失样本；为 False 时归入“缺失”组
    :type dropna: bool
    :param bin_params: 默认值为 ``None`` 。全局或按分箱方法配置的参数，规则与
        :func:`feature_binning_summary`  一致

    :type bin_params: Optional[Dict[str, Any]]
    :param metrics: summary 汇总指标，规则与  :func:`feature_binning_summary`  一致
    :type metrics: Union[str, List[str]]
    :return: ``(binning_tables, binning_summary)`` 。分箱表结构为
        ``{feature: {method: {group: binning_table}}}`` ；直接传入单标签时摘要为单层列，标签字典或 overdue + dpds 使用（指标，坏率标签）两级列。

    **参考样例**

    >>> tables, summary = feature_group_binning_summary(
    ...     data, feature='score', methods=['quantile', 'mdlp'],
    ...     date='申请日期', freq='M', overdue='MOB1', dpds=[3, 0],
    ... )
    >>> category_tables, category_summary = feature_group_binning_summary(
    ...     data, feature='score', group='商品类别', target='FPD',
    ... )

    :param overdue_operator: 逾期标签比较符，支持 ``>`` 、 ``>=`` 、 ``<`` 、 ``<=`` ，默认 ``>`` 。
        满足比较条件记为坏样本(1)，否则为好样本(0)。
        ``del_grey=True`` 时， ``>`` 剔除 ``(0, dpd]`` ， ``>=`` 剔除 ``(0, dpd)`` ；
        ``<`` 和 ``<=`` 暂无灰客户，保留参数但不剔除样本。

    :type overdue_operator: str

    :param handle_missing_target: 缺失标签策略，默认 drop 剔除；positive 归为正样本，negative 归为负样本，raise 报错。与 del_grey 独立。
    """
    validate_overdue_operator(overdue_operator)
    reject_legacy_target_keywords(kwargs)
    data, target = bind_targets(
        data,
        target,
        overdue,
        dpds,
        del_grey,
        overdue_operator,
        handle_missing_target=handle_missing_target,
    )
    overdue, dpds = None, None
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("data 必须是非空的 DataFrame")

    features = [feature] if isinstance(feature, str) else list(feature)
    if not features:
        raise ValueError("feature 不能为空")
    missing_features = [name for name in features if name not in data.columns]
    if missing_features:
        raise KeyError(f"数据中不存在字段: {missing_features}")

    labels, ordered_groups = _resolve_group_labels(data, date, freq, group, dropna, group_order)
    if not ordered_groups:
        raise ValueError("根据 date/group 未能切分出任何有效分组")

    normalized_methods = _normalize_binning_summary_methods(methods)
    normalized_metrics = _normalize_binning_summary_metrics(metrics)
    per_method_params = _normalize_binning_summary_params(normalized_methods, bin_params)
    common_params = {
        "target": target,
        "overdue": overdue,
        "dpds": dpds,
        "overdue_operator": overdue_operator,
        "desc": desc,
        "max_n_bins": max_n_bins,
        "min_n_bins": min_n_bins,
        "min_bin_size": min_bin_size,
        "max_bin_size": max_bin_size,
        "min_bad_rate": min_bad_rate,
        "missing_separate": missing_separate,
        "prebinning": prebinning,
        "prebinning_params": prebinning_params,
        "special_codes": special_codes,
        "cat_cutoff": cat_cutoff,
        "random_state": random_state,
        "decimal": decimal,
        "woe_clip": woe_clip,
        "del_grey": del_grey,
        "margins": margins,
        "amount": amount,
        "verbose": verbose,
        "monotonic": monotonic,
        "long_format": long_format,
        **kwargs,
    }

    group_field = group or f"{date}@{frequency_name(freq)}"
    binning_tables: Dict[str, Dict[str, Dict[str, pd.DataFrame]]] = {name: {method: {} for method in normalized_methods} for name in features}
    summary_rows = []
    single_target_name = target.names("at")[0]

    tasks = []
    for method in normalized_methods:
        method_params = {
            **common_params,
            **per_method_params[method],
            "target": target,
            "overdue": None,
            "dpds": None,
            "del_grey": del_grey,
            "overdue_operator": overdue_operator,
        }
        for reserved in ("data", "feature", "method", "return_rules", "binner"):
            method_params.pop(reserved, None)
        method_params.setdefault("n_jobs", -1)
        method_params.setdefault("parallel_backend", parallel_backend)
        method_params.setdefault("parallel_config", parallel_config)
        for name in features:
            tasks.append((data, labels, ordered_groups, name, method, dict(method_params)))

    has_parallel_children = any(_binning_has_parallel_children(method, params) for _, _, _, _, method, params in tasks)
    results = parallel_execute(
        _feature_group_summary_call,
        tasks,
        n_jobs=n_jobs,
        parallel_backend=parallel_backend,
        parallel_config=parallel_config,
        task_labels=[f"{method}:{name}" for _, _, _, name, method, _ in tasks],
        default_backend="threading",
        has_parallel_children=has_parallel_children,
        workload=_feature_report_workload(
            data,
            len(tasks),
            has_parallel_children=has_parallel_children,
            operation="分组特征分箱汇总",
            cost_per_item=16.0,
            parameters=[task[5] for task in tasks],
            table_copies=max(1, len(ordered_groups)),
        ),
    )
    for name, method, group_results in results:
        for group_name, table in group_results:
            binning_tables[name][method][group_name] = table
            row = {
                ("分箱详情", "分箱方法"): method,
                ("分箱详情", "指标名称"): name,
                ("分箱详情", "分组字段"): group_field,
                ("分箱详情", "分组"): group_name,
            }
            row.update(
                _summarize_binning_table(
                    table,
                    single_target_name=single_target_name,
                    metrics=normalized_metrics,
                )
            )
            summary_rows.append(row)

    binning_summary = _binning_summary_frame(summary_rows, ["分箱方法", "指标名称", "分组字段", "分组"], normalized_metrics, target)
    return binning_tables, binning_summary


def _finalize_bin_table(
    table,
    *,
    amount,
    round_digits,
    return_cols,
    targets,
    del_grey,
    handle_missing_target="drop",
):
    """合计完成后再选择字段与展示精度，并保留标签/指标口径。
    :param handle_missing_target: 缺失标签策略：drop 剔除（默认）、positive 归正、negative 归负、raise 报错；与 del_grey 独立。
    """
    from ..core.metrics._semantics import format_bin_stats, metric_metadata

    target_type = "amount_weighted" if amount is not None else "binary"
    table.attrs.setdefault("统计口径", metric_metadata(target_type))
    table.attrs["标签口径"] = {
        "模式": targets.mode,
        "标签": targets.names(),
        "逾期比较符": targets.operator if targets.mode == "overdue" else None,
        "剔灰": targets.del_grey,
        "缺失处理": {
            "drop": "剔除缺失标签",
            "positive": "缺失标签归为正样本1",
            "negative": "缺失标签归为负样本0",
            "raise": "缺失标签报错",
        }[targets.handle_missing_target]
        + ("；负数按比较符判定" if targets.mode == "overdue" else "；灰样本按 del_grey 独立处理"),
    }
    table = format_bin_stats(table, target_type=target_type, round_digits=round_digits)
    if return_cols is not None:
        base = ["指标名称", "指标含义", "逾期标签", "分箱标签", "分箱"]
        wanted = list(dict.fromkeys(base + list(return_cols)))
        if isinstance(table.columns, pd.MultiIndex):
            columns = [(group, name) for group in dict.fromkeys(table.columns.get_level_values(0)) for name in wanted if (group, name) in table.columns]
        else:
            columns = [name for name in wanted if name in table.columns]
        table = table.loc[:, columns]
    return table


def _create_bin_table(
    bins: np.ndarray,
    y: np.ndarray,
    feature_name: str,
    desc: str = "",
    splits: Optional[np.ndarray] = None,
    amount: Optional[np.ndarray] = None,
    bin_labels: Optional[List[str]] = None,
    keep_bin_ids: bool = False,
    woe_clip: Optional[float] = None,
) -> pd.DataFrame:
    """创建分箱统计表。"""
    if bin_labels is None:
        bin_labels = _get_bin_labels(splits, bins)

    if amount is not None:
        stats = compute_bin_stats(
            bins,
            y,
            target_type="amount_weighted",
            amount=amount,
            bin_labels=bin_labels,
            round_digits=False,
            woe_clip=woe_clip,
        )
    else:
        stats = compute_bin_stats(bins, y, target_type="binary", bin_labels=bin_labels, round_digits=False, woe_clip=woe_clip)

    stats.insert(0, "指标含义", desc if desc else feature_name)
    stats.insert(0, "指标名称", feature_name)

    if "分箱" in stats.columns and not keep_bin_ids:
        stats = stats.drop(columns=["分箱"])

    return stats


def _get_binner_bin_labels(
    binner: BaseBinning,
    feature: str,
    bins: np.ndarray,
    fallback_splits: Optional[np.ndarray] = None,
) -> List[str]:
    """按 ``bins`` 的唯一值顺序生成分箱标签，优先复用分箱器内部标签。"""
    unique_bins = np.unique(bins)
    label_map: Dict[int, str] = {}

    table = getattr(binner, "bin_tables_", {}).get(feature)
    if table is not None and "分箱" in table.columns and "分箱标签" in table.columns:
        label_map = dict(zip(table["分箱"].astype(int), table["分箱标签"].astype(str)))

    labels: List[str] = []
    for bin_value in unique_bins:
        bin_int = int(bin_value)
        if bin_int in label_map:
            labels.append(label_map[bin_int])
        elif bin_int == -1:
            labels.append(MISSING_BIN_LABEL)
        elif bin_int == -2:
            labels.append("special")
        else:
            labels.append(f"bin_{bin_int}")

    if label_map:
        return labels

    return _get_bin_labels(fallback_splits, bins)


def _get_bin_labels(splits: Optional[np.ndarray], bins: np.ndarray) -> List[str]:
    """根据切分点生成分箱标签。"""
    unique_bins = np.unique(bins)

    if splits is None or len(splits) == 0:
        labels = []
        for current_bin in unique_bins:
            bin_value = int(current_bin)
            if bin_value == -1:
                labels.append(MISSING_BIN_LABEL)
            elif bin_value == -2:
                labels.append("special")
            else:
                labels.append("[-inf, +inf)")
        return labels

    if isinstance(splits, list):
        labels = []
        for current_bin in unique_bins:
            bin_value = int(current_bin)
            if bin_value == -1:
                labels.append(MISSING_BIN_LABEL)
            elif bin_value == -2:
                labels.append("special")
            elif 0 <= bin_value < len(splits):
                group = splits[bin_value]
                if isinstance(group, list):
                    labels.append(category_group_label(group))
                else:
                    labels.append(str(group))
            else:
                labels.append(f"bin_{bin_value}")
        return labels

    # 过滤掉 NaN split points，用真实切分点生成分箱标签
    real_splits = splits[~np.isnan(splits)]
    n_real_splits = len(real_splits)
    labels = []
    for current_bin in unique_bins:
        bin_value = int(current_bin)
        if bin_value == -1:
            labels.append(MISSING_BIN_LABEL)
        elif bin_value == -2:
            labels.append("special")
        elif bin_value == 0:
            labels.append(f"[-inf, {real_splits[0]})")
        elif bin_value >= n_real_splits:
            if n_real_splits == 0:
                labels.append("[-inf, +inf)")
            else:
                labels.append(f"[{real_splits[-1]}, +inf)")
        else:
            labels.append(f"[{real_splits[bin_value - 1]}, {real_splits[bin_value]})")

    return labels


def _merge_multi_target_tables(
    tables: List[pd.DataFrame],
    target_names: List[str],
    merge_columns: List[str],
) -> pd.DataFrame:
    """合并多目标的分箱表。"""
    if not tables:
        return pd.DataFrame()

    if len(tables) == 1:
        return tables[0]

    base_table = tables[0].copy()
    available_merge_cols = [column for column in merge_columns if column in base_table.columns]
    merge_keys = pd.concat([table[available_merge_cols] for table in tables], ignore_index=True).drop_duplicates()
    merge_keys.columns = pd.MultiIndex.from_tuples([("分箱详情", column) for column in available_merge_cols])
    non_merge_cols = [column for column in base_table.columns if column not in available_merge_cols]
    base_table = base_table[available_merge_cols + non_merge_cols]

    multi_cols = []
    for column in base_table.columns:
        if column in available_merge_cols:
            multi_cols.append(("分箱详情", column))
        else:
            multi_cols.append((target_names[0], column))
    base_table.columns = pd.MultiIndex.from_tuples(multi_cols)

    for table, target_name in zip(tables[1:], target_names[1:]):
        table_multi_cols = []
        for column in table.columns:
            if column in available_merge_cols:
                table_multi_cols.append(("分箱详情", column))
            else:
                table_multi_cols.append((target_name, column))
        table_copy = table.copy()
        table_copy.columns = pd.MultiIndex.from_tuples(table_multi_cols)

        merge_on = [("分箱详情", column) for column in available_merge_cols]
        # 剔灰后不同目标可能缺少不同的分箱（例如某个 DPD 的灰样本
        # 恰好占满一个箱）。使用内连接会把该箱从所有目标一起删掉，
        # 进而改变另一个目标的分母。按分箱详情做外连接，保留所有
        # 目标出现过的箱；缺失目标的统计量再按零样本处理。
        base_table = base_table.merge(table_copy, on=merge_on, how="outer", sort=False)

    # 外连接后，某个目标没有观测到某个分箱时，该目标在该箱的计数和
    # 派生统计应为零。公共分箱信息保持原样，避免把 NaN 传给下游
    # 透视、绘图和合计计算。
    target_columns = [column for column in base_table.columns if isinstance(column, tuple) and column[0] != "分箱详情"]
    for column in target_columns:
        if pd.api.types.is_numeric_dtype(base_table[column]):
            base_table[column] = base_table[column].fillna(0)

    return merge_keys.merge(base_table, on=list(merge_keys.columns), how="left", sort=False)


@binning_options
@analysis_inputs("data", roles=("amount",), feature_alias=True)
def feature_bin_stats(
    data: pd.DataFrame,
    feature: Union[str, List[str]] = None,
    target: Optional[TargetInput] = None,
    overdue: Optional[Union[str, List[str]]] = None,
    dpds: Optional[Union[int, float, List[Union[int, float]]]] = None,
    rules: Optional[Union[List, Dict[str, List]]] = None,
    method: str = "mdlp",
    desc: Optional[Union[str, Dict[str, str]]] = None,
    binner: Optional[Union[BaseBinning, Dict[str, BaseBinning]]] = None,
    max_n_bins: int = 5,
    min_bin_size: Optional[Union[float, int]] = 0.01,
    missing_separate: bool = True,
    prebinning: Optional[Union[str, BaseBinning, Dict]] = None,  # 默认禁用预分箱，保证分位数分箱准确性
    prebinning_params: Optional[Dict[str, Any]] = None,
    return_cols: Optional[List[str]] = None,
    return_rules: bool = False,
    del_grey: bool = False,
    margins: bool = False,
    amount: Optional[str] = None,
    verbose: int = 0,
    monotonic: Optional[Union[str, bool]] = None,
    long_format: bool = False,
    n_jobs: Union[int, float] = -1,
    parallel_backend: Optional[str] = None,
    parallel_config: Optional[Dict[str, Any]] = None,
    *,
    overdue_operator: str = ">",
    return_binner: bool = False,
    round_digits: bool = True,
    features=None,
    bin_params=None,
    handle_missing_target="drop",
    **kwargs,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, Dict]]:
    """特征分箱统计表，汇总统计特征每个分箱的各项指标信息.

    支持单特征或多特征，支持单目标或多逾期标签+逾期天数组合分析。
    当传入 overdue 和 dpds 时，会生成多级表头展示不同标签组合下的分箱统计。

    :param parallel_config: 默认值为 ``None`` 。并行配置字典或 ``None`` 。支持 ``adaptive`` 、 ``prefer`` 、 ``require`` 、
        ``batch_size`` 、 ``pre_dispatch`` 、 ``max_nbytes`` 、 ``mmap_mode`` 、
        ``temp_folder`` 、 ``timeout`` 、 ``verbose`` 、 ``inner_max_num_threads`` 、
        ``backend_kwargs`` ；并行数和后端应分别通过对应公共参数传入。

    :type parallel_config: Optional[Dict[str, Any]]

    :param parallel_backend: joblib 后端名称，默认 ``None`` 由模块选择；常用 ``"threading"`` 、
        ``"loky"`` 、 ``"multiprocessing"`` ，也可使用已注册后端。
        显式后端必须与 ``parallel_config`` 中的共享内存要求兼容。

    :type parallel_backend: Optional[str]

    :param n_jobs: 并行总预算，默认 ``-1`` 自动按物理核与工作量调度； ``1`` 或 ``None`` 为串行，
        正整数为 worker 上限， ``0 < n_jobs < 1`` 为物理核比例（向上取整）。
        不接受布尔值、 ``0`` 或小于 ``-1`` 的值；嵌套任务共享总预算。

    :type n_jobs: Union[int, float]

    :param data: 数据集
    :type data: pd.DataFrame
    :param feature: 默认值为 ``None`` 。特征名称或特征名称列表
    :type feature: Union[str, List[str]]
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
    :param rules: 默认值为 ``None`` 。固定规则列表或按字段名映射的字典。数值缺失默认独立成箱。
        指定 missing_separate=False 时，可用 np.nan、None 或空字符串指定缺失归属位置。
        类别规则使用嵌套列表，空字符串和空白字符串保持原值，np.nan 或 None 表示缺失。
        对 rules 中未包含的特征，按 method 参数重新训练分箱器。
        优先级: binner > rules > method

    :type rules: Optional[Union[List, Dict[str, List]]]
    :param method: 分箱方法，可选（与 OptimalBinning.VALID_METHODS 一致，共17种）：

        - 无监督方法: 'uniform'(等宽), 'quantile'(等频), 'kmeans'(K-Means聚类),
                    'kernel_density'(核密度)

        - 有监督方法: 'tree'(决策树), 'cart'(CART), 'chi'(卡方), 'mdlp'(信息论),
                    'best_ks'(最优KS), 'best_iv'(最优IV), 'best_lift'(Best Lift),
                    'target_bad_rate'(目标坏样本率), 'monotonic'(单调性),
                    'genetic'(遗传算法), 'smooth'(平滑)

        - 运筹规划方法: 'or_tools'、'cp_sat'，可使用 OR-Tools 原生求解器，
                    缺少 OR-Tools 时使用候选搜索后端

        默认: 'mdlp'

    :type method: str
    :param desc: 默认值为 ``None`` 。特征描述，支持 str（单个特征）或 dict（多个特征）
    :type desc: Optional[Union[str, Dict[str, str]]]
    :param binner: 默认值为 ``None`` 。分箱器，支持以下三种传入方式：

        - BaseBinning（已训练）: 对其中已包含的特征直接使用，未包含的特征按 method 参数重新训练

        - BaseBinning（未训练）: 作为模板，对每个特征 deepcopy 后 fit

        - Dict[str, BaseBinning]: 按特征名映射的已训练分箱器字典，未包含的特征按 method 参数重新训练

        优先级: binner > rules > method

    :type binner: Optional[Union[BaseBinning, Dict[str, BaseBinning]]]
    :param max_n_bins: 最大分箱数，默认 5
    :type max_n_bins: int
    :param min_bin_size: 每箱最小样本数或占比，默认 0.01；None 表示不限制
    :type min_bin_size: Optional[Union[float, int]]
    :param missing_separate: 是否将缺失值单独分箱，默认 True
    :type missing_separate: bool
    :param prebinning: 预分箱配置，参数格式与 OptimalBinning 保持一致，默认 None，不启用预分箱。

        - None: 不使用预分箱

        - str: 预分箱方法名（如 'quantile' / 'tree'）

        - BaseBinning: 预分箱器实例

        - Dict: 预分箱配置字典

    :type prebinning: Optional[Union[str, BaseBinning, Dict]]
    :param prebinning_params: 预分箱参数（传给 OptimalBinning.prebinning_params）。
        默认 None；启用预分箱时使用 {'max_n_bins': 100}，未启用时不执行预分箱。

    :type prebinning_params: Optional[Dict[str, Any]]
    :param return_cols: 指定返回的列名列表，默认返回所有列
    :type return_cols: Optional[List[str]]
    :param return_rules: 是否返回分箱规则，默认 False
    :type return_rules: bool
    :param return_binner: 默认值为 ``False`` 。返回 (统计表, {特征: 已拟合分箱器})，并保留统计表中的稳定“分箱”编号
        与return_rules同时启用时返回 (统计表, 规则字典, 分箱器字典)

    :type return_binner: bool
    :param del_grey: 是否逐标签剔除灰客户。``target`` 模式剔除非 0/1 的非缺失值；缺失由 handle_missing_target 独立处理；
        逾期模式下 ``>`` 剔除 ``(0, DPD]``，``>=`` 剔除 ``(0, DPD)``，
        ``<``、``<=`` 不设置灰区。各标签独立计算有效样本分母。
        默认 False；显式标签中非 0/1 值按 0 计算，逾期标签按比较结果计算。
    :type del_grey: bool
    :param margins: 是否在分箱表最后添加合计行，默认 False

        - True: 在最后一行显示合计，缺失值和特殊值放在正常分箱之后、合计之前

    :type margins: bool
    :param amount: 默认值为 ``None`` 。金额字段名称，用于金额口径分析。传入后会增加金额总数、金额占比等指标
    :type amount: Optional[str]
    :param verbose: 是否输出详细信息，默认 0
    :type verbose: int
    :param monotonic: 单调约束，默认 ``None`` 不附加约束； ``False`` 不要求单调，
        ``True`` / ``"auto"`` 自动选择趋势。其他可选值与 :class:`OptimalBinning` 一致，
        包括 ``"ascending"`` 、 ``"descending"`` 、 ``"peak"`` 、 ``"valley"`` 及对应启发式选项。

    :type monotonic: Optional[Union[str, bool]]
    :param long_format: 分箱表输出格式，默认 False

        - False: 沿用原样式。多目标时使用多级表头（ ``分箱详情`` + 各逾期标签）按列展开

        - True: 长格式输出。各逾期标签纵向堆叠，新增 ``逾期标签`` 列标识目标，
          列顺序为 指标名称/指标含义/逾期标签/分箱标签/样本总数/样本占比/好样本数/坏样本数/...
          单目标时同样会输出 ``逾期标签`` 列。 ``margins=True`` 时按各逾期标签分组分别追加合计行

    :type long_format: bool
    :param features: feature 的集合形式入口，支持字段名或一维字段序列，默认 None；不可与 feature 同时指定。
    :param bin_params: 分箱参数映射，默认 None；显式顶层参数优先于此映射，再使用函数默认值。
        不允许在此指定 data、target、overdue、dpds、feature 或 features。
    :param kwargs: 传给分箱器的扩展参数，例如 lift_refine；也可通过 bin_params 集中配置。

    :return:

        - pd.DataFrame: 特征分箱统计表

        - return_rules=True 时返回 (统计表, 分箱规则字典)。

        - return_binner=True 时返回 (统计表, 已拟合分箱器字典)。

        - 两者均为 True 时返回 (统计表, 分箱规则字典, 已拟合分箱器字典)。

    **参考样例**

    >>> # 单特征单目标分析
    >>> table = feature_bin_stats(data, 'score', target='target', method='mdlp')
    >>>
    >>> # 单特征多逾期标签分析
    >>> table = feature_bin_stats(data, 'score', overdue=['MOB1', 'MOB3'], dpds=[0, 7])
    >>>
    >>> # 多特征分析
    >>> table = feature_bin_stats(data, ['score', 'age'], overdue='MOB1', dpds=7)
    >>>
    >>> # 使用自定义分箱规则
    >>> table = feature_bin_stats(data, 'score', rules=[300, 500, 700])
    >>>
    >>> # 使用单调性分箱
    >>> table = feature_bin_stats(data, 'score', method='mdlp', monotonic='peak')
    >>>
    >>> # 使用单调性约束 + 强制升序
    >>> table = feature_bin_stats(data, 'score', method='mdlp', monotonic='auto_asc')
    >>>
    >>> # 直接使用 monotonic 方法
    >>> table = feature_bin_stats(data, 'score', method='monotonic', monotonic='peak')
    >>>
    >>> # 金额口径分析
    >>> table = feature_bin_stats(data, 'score', target='target', amount='loan_amount')
    >>>
    >>> # 长格式输出：多逾期标签纵向堆叠，新增"逾期标签"列
    >>> table = feature_bin_stats(data, 'score', overdue='MOB1', dpds=[15, 0], long_format=True)

    :param overdue_operator: 逾期标签比较符，支持 ``>`` 、 ``>=`` 、 ``<`` 、 ``<=`` ，默认 ``>`` 。
        满足比较条件记为坏样本(1)，否则为好样本(0)。
        ``del_grey=True`` 时， ``>`` 剔除 ``(0, dpd]`` ， ``>=`` 剔除 ``(0, dpd)`` ；
        ``<`` 和 ``<=`` 暂无灰客户，保留参数但不剔除样本。

    :type overdue_operator: str
    :param round_digits: 默认 True，合计完成后才按展示精度舍入；False 返回原始计算精度。
    :type round_digits: bool

    :param handle_missing_target: 缺失标签策略，默认 drop 剔除；positive 归为正样本，negative 归为负样本，raise 报错。与 del_grey 独立。
    """
    validate_overdue_operator(overdue_operator)
    reject_legacy_target_keywords(kwargs)
    data, target = bind_targets(
        data,
        target,
        overdue,
        dpds,
        del_grey,
        overdue_operator,
        handle_missing_target=handle_missing_target,
    )
    overdue, dpds = None, None
    del_grey = target.needs_filtering(data) or (del_grey and (target.mode == "target" or target.operator in (">", ">=")))
    _validate_report_parallel(n_jobs, parallel_backend, parallel_config)
    # 统一处理 feature 参数
    if isinstance(feature, str):
        features = [feature]
    else:
        features = list(feature)

    if len(features) > 1:
        child_margins = margins if long_format else False
        call_kwargs = {
            "data": data,
            "target": target,
            "overdue": overdue,
            "dpds": dpds,
            "overdue_operator": overdue_operator,
            "rules": rules,
            "method": method,
            "desc": desc,
            "binner": binner,
            "max_n_bins": max_n_bins,
            "min_bin_size": min_bin_size,
            "missing_separate": missing_separate,
            "prebinning": prebinning,
            "prebinning_params": prebinning_params,
            "return_cols": None,
            "round_digits": False,
            "return_rules": True,
            "return_binner": return_binner,
            "del_grey": del_grey,
            "margins": child_margins,
            "amount": amount,
            "verbose": verbose,
            "monotonic": monotonic,
            "long_format": long_format,
            "n_jobs": -1,
            "parallel_backend": parallel_backend,
            "parallel_config": parallel_config,
            **kwargs,
        }
        tasks = [(name, dict(call_kwargs)) for name in features]
        has_parallel_children = _binning_has_parallel_children(method, call_kwargs)
        results = parallel_execute(
            _feature_stats_call,
            tasks,
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
            parallel_config=parallel_config,
            task_labels=features,
            default_backend="threading",
            has_parallel_children=has_parallel_children,
            workload=_feature_report_workload(
                data,
                len(tasks),
                has_parallel_children=has_parallel_children,
                operation="多特征分箱统计",
                parameters=[call_kwargs],
            ),
        )
        tables = []
        rules_by_feature = {}
        binners_by_feature = {}
        for name, result in results:
            if return_binner:
                table, learned_rules, learned_binners = result
                binners_by_feature.update(learned_binners)
            else:
                table, learned_rules = result
            tables.append(table)
            rules_by_feature[name] = learned_rules.get(name, [])
        final_table = pd.concat(tables, axis=0, ignore_index=True)
        if long_format:
            final_table = _reorder_long_format_columns(final_table)
        elif margins:
            final_table = add_margins(final_table)
        final_table = _finalize_bin_table(
            final_table,
            amount=amount,
            round_digits=round_digits,
            return_cols=return_cols,
            targets=target,
            del_grey=del_grey,
            handle_missing_target=handle_missing_target,
        )
        if return_rules and return_binner:
            return final_table, rules_by_feature, binners_by_feature
        if return_binner:
            return final_table, binners_by_feature
        if return_rules:
            return final_table, rules_by_feature
        return final_table

    # 统一处理 desc 参数
    if desc is None:
        desc_dict = {f: f for f in features}
    elif isinstance(desc, str):
        desc_dict = {f: desc if f == features[0] else f for f in features}
    else:
        desc_dict = desc

    target_configs = [{"name": name, "column": label.column} for name, label in zip(target.names(), target.labels)]

    # 存储所有特征的结果
    all_feature_tables = []
    all_feature_rules = {}
    all_feature_binners = {}

    # 构建默认分箱器参数（在循环外，避免重复计算）
    method_for_binner = "mdlp" if method == "optimal" else method

    default_binner_params = {
        "method": method_for_binner,
        "max_n_bins": max_n_bins,
        "min_bin_size": min_bin_size,
        "missing_separate": missing_separate,
        "prebinning": prebinning,
        "prebinning_params": prebinning_params,
        "n_jobs": n_jobs,
        "parallel_backend": parallel_backend,
        "parallel_config": parallel_config,
    }

    # MDLP默认开启后处理微调，用户可通过 kwargs 覆盖
    if method_for_binner == "mdlp":
        default_binner_params.setdefault("lift_refine", True)
        default_binner_params.setdefault("lift_focus_weight", 3.0)
        default_binner_params.setdefault("sample_stability_weight", 0.2)
        default_binner_params.setdefault("monotonic_bonus_weight", 0.4)
        default_binner_params.setdefault("lift_refine_max_bins", max_n_bins)

    # quantile 方法需禁用 Lift 后处理，保证分位数切分点精确
    if method == "quantile":
        default_binner_params.setdefault("lift_refine", False)

    # 透传 monotonic 参数（优先级高于 kwargs）
    if monotonic is not None:
        default_binner_params["monotonic"] = monotonic

    # 添加其他额外参数
    default_binner_params.update(kwargs)

    for feat in features:
        # === 确定当前特征的分箱器 ===
        # 优先级: binner(已训练且覆盖该特征) > rules(覆盖该特征) > binner(未训练模板) > method(新建)
        current_binner = None
        need_fit = False

        # 1. 检查 binner 是否覆盖该特征
        if binner is not None:
            if isinstance(binner, dict):
                # 按特征名映射的分箱器字典
                if feat in binner:
                    feat_binner = binner[feat]
                    if getattr(feat_binner, "_is_fitted", False) and hasattr(feat_binner, "splits_") and feat in feat_binner.splits_:
                        current_binner = feat_binner  # 直接使用已训练的分箱器
            elif isinstance(binner, BaseBinning):
                if getattr(binner, "_is_fitted", False) and hasattr(binner, "splits_") and feat in binner.splits_:
                    # 已训练的分箱器且包含该特征 → 直接使用
                    current_binner = binner
                elif not getattr(binner, "_is_fitted", False):
                    # 未训练的分箱器 → 作为模板 deepcopy 后训练
                    current_binner = deepcopy(binner)
                    need_fit = True

        # 2. 检查 rules 是否覆盖该特征
        feat_rule = None
        if current_binner is None and rules is not None:
            if isinstance(rules, dict) and feat in rules:
                feat_rule = rules[feat]
            elif isinstance(rules, (list, tuple, np.ndarray)):
                feat_rule = rules

        # 3. 如果 binner 和 rules 都没覆盖，创建新的分箱器
        if current_binner is None and feat_rule is None:
            if method == "custom":
                raise ValueError(f"custom 分箱必须通过 rules 或 binner 提供字段 '{feat}' 的分箱规则")
            current_binner = OptimalBinning(**default_binner_params)
            need_fit = True

        # 需要训练或应用规则时，准备训练数据
        if need_fit or feat_rule is not None:

            def _training_view(config):
                values = data[config["column"]]
                valid = values.notna()
                return data.loc[valid, [feat]], values.loc[valid]

            # 某个 DPD 剔灰后可能没有有效样本或只剩一个类别。
            # 分箱器只需在一个可用目标上拟合，后续目标仍按各自
            # 标签统计；不能因第一个 DPD 不可拟合而放弃整组报告。
            train_data, y_train = _training_view(target_configs[0])
            for config in target_configs:
                candidate_data, candidate_y = _training_view(config)
                if len(candidate_data) and candidate_y.dropna().nunique() >= 2:
                    train_data, y_train = candidate_data, candidate_y
                    break

            if feat_rule is not None:
                # 固定规则沿用分箱器的缺失位置和类别分组语义。只计算统计，单类标签也可出表。
                if isinstance(feat_rule, np.ndarray):
                    feat_rule = feat_rule.tolist()
                if missing_separate and isinstance(feat_rule, (list, tuple)) and not (feat_rule and isinstance(feat_rule[0], list)):
                    # 报告的 rules 默认独立统计缺失，标记不能成为数值边界或改变普通箱计数。
                    feat_rule, _ = parse_numerical_user_splits(feat, feat_rule)
                current_binner = OptimalBinning(method="quantile", missing_separate=missing_separate, n_jobs=1)
                current_binner.import_rules({feat: feat_rule})
                current_binner._finalize_reserved_bins(train_data, y_train)
            else:
                # 拟合分箱器
                current_binner.fit(train_data[[feat]], y_train)

        # 为每个目标生成分箱表
        feat_tables = []
        target_names = []

        # 根据del_grey确定merge_columns
        # merge_columns: 这些列在不同目标下是相同的，放在"分箱详情"层级下
        # 当 del_grey=True 时，不同目标下样本数不同，样本数相关列不应该合并
        # 当 del_grey=False 时，样本数相同，可以合并样本数相关列
        # 注意：样本占比也受 del_grey 影响，因为分母（总样本数）可能不同
        # 列名已统一，无论金额口径还是样本口径都使用相同的列名
        base_merge_cols = ["指标名称", "指标含义", "分箱标签"]
        if return_binner:
            base_merge_cols.append("分箱")

        if isinstance(del_grey, bool) and del_grey:
            # 剔除灰样本：只保留基础分箱信息作为公共列
            merge_cols = base_merge_cols
        else:
            # 保留灰样本或单目标：样本数和占比也是公共列
            merge_cols = base_merge_cols + ["样本总数", "样本占比"]

        for target_cfg in target_configs:
            target_name = target_cfg["name"]
            target_names.append(target_name)

            columns = list(dict.fromkeys([feat, target_cfg["column"]] + ([amount] if amount in data.columns else [])))
            analysis_data = data.loc[data[target_cfg["column"]].notna(), columns].copy()
            y = analysis_data[target_cfg["column"]]

            # 分箱转换
            X_feat = analysis_data[[feat]]
            splits = current_binner.splits_.get(feat, np.array([]))
            try:
                transformed = current_binner.transform(X_feat, metric="indices")
                bins = transformed[feat].to_numpy(dtype=float)
            except Exception:
                x_values = X_feat[feat].values
                missing_mask = pd.isna(x_values)
                real_splits = splits[~np.isnan(splits)] if isinstance(splits, np.ndarray) and len(splits) > 0 else splits
                bins = np.digitize(x_values, real_splits, right=True)
                bins = bins.astype(float)
                bins[missing_mask] = -1
            bin_labels = _get_binner_bin_labels(current_binner, feat, bins, fallback_splits=splits)

            # 准备金额数据（如果有）
            amount_values = analysis_data[amount].values if amount is not None and amount in analysis_data.columns else None

            # 创建分箱表
            splits = current_binner.splits_.get(feat)
            bin_table = _create_bin_table(
                bins=bins,
                y=y.values,
                feature_name=feat,
                desc=desc_dict.get(feat, feat),
                splits=splits,
                amount=amount_values,
                bin_labels=bin_labels,
                keep_bin_ids=return_binner,
                woe_clip=getattr(current_binner, "woe_clip", None),
            )

            # 长格式：插入"逾期标签"列标识当前目标
            if long_format:
                bin_table.insert(2, "逾期标签", target_name)

            feat_tables.append(bin_table)

            if verbose > 0:
                n_samples = len(analysis_data)
                n_bad = y.sum()
                bad_rate = y.mean()
                logger.info(f"特征 {feat} - 目标 {target_name}: 样本数 {n_samples}, 坏样本数 {n_bad}, 坏样本率 {bad_rate:.4f}, 分箱数 {len(bin_table)}")

        # 合并多目标表
        if long_format:
            # 长格式：各逾期标签纵向堆叠；margins 时按目标分别追加合计行
            if margins:
                feat_tables = [add_margins(table) for table in feat_tables]
            merged_table = pd.concat(feat_tables, axis=0, ignore_index=True)
        elif len(feat_tables) > 1:
            merged_table = _merge_multi_target_tables(feat_tables, target_names, merge_cols)
        else:
            merged_table = feat_tables[0]

        all_feature_tables.append(merged_table)
        if return_binner:
            all_feature_binners[feat] = current_binner

        # 保存分箱规则
        if return_rules:
            exported = current_binner.export_rules().get(feat, [])
            all_feature_rules[feat] = exported.tolist() if isinstance(exported, np.ndarray) else exported

    # 合并多特征表
    if len(all_feature_tables) == 1:
        final_table = all_feature_tables[0]
    else:
        final_table = pd.concat(all_feature_tables, axis=0, ignore_index=True)

    if long_format:
        # 长格式合计行已按目标分组追加，此处仅规范列顺序
        final_table = _reorder_long_format_columns(final_table)
    elif margins:
        # 添加合计行
        final_table = add_margins(final_table)

    final_table.attrs["target_display_names"] = dict(zip(target.names(), target.names("at")))
    final_table = _finalize_bin_table(
        final_table,
        amount=amount,
        round_digits=round_digits,
        return_cols=return_cols,
        targets=target,
        del_grey=del_grey,
        handle_missing_target=handle_missing_target,
    )
    if return_rules and return_binner:
        return final_table, all_feature_rules, all_feature_binners
    if return_binner:
        return final_table, all_feature_binners
    if return_rules:
        return final_table, all_feature_rules
    return final_table


@binning_options
@analysis_inputs("data", roles=("amount",), dimensions=2)
def feature_bin_stats_2d(
    data: pd.DataFrame,
    features: List[str] = None,
    target: Optional[TargetInput] = None,
    overdue: Optional[Union[str, List[str]]] = None,
    dpds: Optional[Union[int, float, List[Union[int, float]]]] = None,
    binner: Optional[OptimalBinning2D] = None,
    method: str = "quantile",
    desc: Optional[str] = None,
    max_n_bins: int = 5,
    min_bin_size: Union[float, int] = 0.02,
    del_grey: bool = False,
    margins: bool = False,
    amount: Optional[str] = None,
    return_cols: Optional[List[str]] = None,
    return_binner: bool = False,
    long_format: bool = False,
    n_jobs: Union[int, float] = -1,
    parallel_backend: Optional[str] = None,
    parallel_config: Optional[Dict[str, Any]] = None,
    *,
    overdue_operator: str = ">",
    round_digits: bool = True,
    x1=None,
    x2=None,
    bin_params=None,
    handle_missing_target="drop",
    **kwargs,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, OptimalBinning2D]]:
    """生成两个特征的联合二维分箱统计表.

    二维区域在第一个目标口径上拟合一次，其余逾期目标复用同一套区域，并按各自
    ``overdue × dpd`` 口径重新计算样本数、坏样本率、WOE、IV、KS 等指标。
    ``del_grey=True`` 时每个目标按 overdue_operator 对应区间独立剔除灰样本。

    :param round_digits: 默认 True，在合计和多目标合并后舍入展示结果；False 保留原始精度。
    :type round_digits: bool

    :param parallel_config: 默认值为 ``None`` 。并行配置字典或 ``None`` 。支持 ``adaptive`` 、 ``prefer`` 、 ``require`` 、
        ``batch_size`` 、 ``pre_dispatch`` 、 ``max_nbytes`` 、 ``mmap_mode`` 、
        ``temp_folder`` 、 ``timeout`` 、 ``verbose`` 、 ``inner_max_num_threads`` 、
        ``backend_kwargs`` ；并行数和后端应分别通过对应公共参数传入。

    :type parallel_config: Optional[Dict[str, Any]]

    :param parallel_backend: joblib 后端名称，默认 ``None`` 由模块选择；常用 ``"threading"`` 、
        ``"loky"`` 、 ``"multiprocessing"`` ，也可使用已注册后端。
        显式后端必须与 ``parallel_config`` 中的共享内存要求兼容。

    :type parallel_backend: Optional[str]

    :param n_jobs: 并行总预算，默认 ``-1`` 自动按物理核与工作量调度； ``1`` 或 ``None`` 为串行，
        正整数为 worker 上限， ``0 < n_jobs < 1`` 为物理核比例（向上取整）。
        不接受布尔值、 ``0`` 或小于 ``-1`` 的值；嵌套任务共享总预算。

    :type n_jobs: Union[int, float]

    :param data: 原始明细数据
    :type data: pd.DataFrame
    :param features: 默认值为 ``None`` 。恰好两个特征名，顺序对应二维分箱的两个轴
    :type features: List[str]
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
    :param binner: 默认值为 ``None`` 。可选的已拟合或未拟合  :class:`OptimalBinning2D`
    :type binner: Optional[OptimalBinning2D]
    :param method: 两个轴的一维分箱方法，默认 ``quantile``
    :type method: str
    :param desc: 指标含义，默认使用 ``特征1X特征2``
    :type desc: Optional[str]
    :param max_n_bins: 默认值为 ``5`` 。每个轴最大分箱数
    :type max_n_bins: int
    :param min_bin_size: 默认值为 ``0.02`` 。二维普通分箱最小样本数或占比
    :type min_bin_size: Union[float, int]
    :param del_grey: 是否逐标签剔除灰客户。``target`` 模式剔除非 0/1 的非缺失值；缺失由 handle_missing_target 独立处理；
        逾期模式下 ``>`` 剔除 ``(0, DPD]``，``>=`` 剔除 ``(0, DPD)``，
        ``<``、``<=`` 不设置灰区。各标签独立计算有效样本分母。
        默认 False；显式标签中非 0/1 值按 0 计算，逾期标签按比较结果计算。
    :type del_grey: bool
    :param margins: 默认值为 ``False`` 。是否为每个目标追加合计行
    :type margins: bool
    :param amount: 默认值为 ``None`` 。金额字段；传入后按金额口径计算统计
    :type amount: Optional[str]
    :param return_cols: 默认值为 ``None`` 。指定保留的统计列
    :type return_cols: Optional[List[str]]
    :param return_binner: 默认值为 ``False`` 。是否同时返回已拟合二维分箱器
    :type return_binner: bool
    :param long_format: 默认值为 ``False`` 。是否按逾期标签纵向堆叠输出
    :type long_format: bool
    :param x1: 第一个特征名，与 x2 成对使用；不可与 features 同时指定，默认 None。
    :param x2: 第二个特征名，与 x1 成对使用；不可与 features 同时指定，默认 None。
    :param bin_params: 分箱参数映射，默认 None；显式顶层参数优先于映射，再使用函数默认值。
        标签和特征应通过顶层参数传入。
    :param kwargs: 传给 OptimalBinning2D 的扩展参数，例如 x_params、y_params。
    :return: 二维分箱统计表； ``return_binner=True`` 时返回 ``(table, binner)``

    **参考样例**

    >>> table, binner = feature_bin_stats_2d(
    ...     data, ['评分', '多头数'], overdue='MOB1', dpds=[7, 3, 0],
    ...     del_grey=True, margins=True, return_binner=True,
    ... )

    :param overdue_operator: 逾期标签比较符，支持 ``>`` 、 ``>=`` 、 ``<`` 、 ``<=`` ，默认 ``>`` 。
        满足比较条件记为坏样本(1)，否则为好样本(0)。
        ``del_grey=True`` 时， ``>`` 剔除 ``(0, dpd]`` ， ``>=`` 剔除 ``(0, dpd)`` ；
        ``<`` 和 ``<=`` 暂无灰客户，保留参数但不剔除样本。

    :type overdue_operator: str

    :param handle_missing_target: 缺失标签策略，默认 drop 剔除；positive 归为正样本，negative 归为负样本，raise 报错。与 del_grey 独立。
    """
    validate_overdue_operator(overdue_operator)
    reject_legacy_target_keywords(kwargs)
    data, target = bind_targets(
        data,
        target,
        overdue,
        dpds,
        del_grey,
        overdue_operator,
        handle_missing_target=handle_missing_target,
    )
    overdue, dpds = None, None
    del_grey = target.needs_filtering(data) or (del_grey and (target.mode == "target" or target.operator in (">", ">=")))
    _validate_report_parallel(n_jobs, parallel_backend, parallel_config)
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("data 必须是非空的 DataFrame")
    features = list(features or [])
    if len(features) != 2:
        raise ValueError("features 必须且只能包含两个特征名")
    missing = [column for column in features if column not in data.columns]
    if missing:
        raise KeyError(f"数据中不存在字段: {missing}")
    target_configs = [{"name": name, "column": label.column} for name, label in zip(target.names(), target.labels)]

    def target_view(config):
        values = data[config["column"]]
        columns = list(dict.fromkeys(features + [config["column"]] + ([amount] if amount in data.columns else [])))
        valid = values.notna()
        return data.loc[valid, columns].copy(), values.loc[valid]

    fitted_binner = deepcopy(binner) if binner is not None else None
    if fitted_binner is not None and not isinstance(fitted_binner, OptimalBinning2D):
        raise TypeError("binner 必须是 OptimalBinning2D 实例")
    first_view, first_y = target_view(target_configs[0])
    for config in target_configs:
        candidate_view, candidate_y = target_view(config)
        if len(candidate_view) and candidate_y.dropna().nunique() >= 2:
            first_view, first_y = candidate_view, candidate_y
            break
    if fitted_binner is None:
        fitted_binner = OptimalBinning2D(
            method=method,
            max_n_bins=max_n_bins,
            min_bin_size=min_bin_size,
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
            parallel_config=parallel_config,
            **kwargs,
        )
    if not getattr(fitted_binner, "_is_fitted", False):
        fitted_binner.fit(first_view[features], first_y, features=features)

    feature_name = f"{features[0]}X{features[1]}"
    description = desc or feature_name
    tables: List[pd.DataFrame] = []
    target_names: List[str] = []
    for config in target_configs:
        analysis_data, y_values = target_view(config)
        indices = fitted_binner.transform(analysis_data[features], metric="indices").iloc[:, 0].to_numpy()
        labels = fitted_binner.transform(analysis_data[features], metric="bins").iloc[:, 0].to_numpy()
        label_lookup = {int(bin_id): label for bin_id, label in zip(indices, labels)}
        bin_labels = [label_lookup[int(bin_id)] for bin_id in np.unique(indices)]
        amount_values = analysis_data[amount].to_numpy() if amount is not None and amount in analysis_data.columns else None
        table = _create_bin_table(
            bins=indices,
            y=y_values.to_numpy(),
            feature_name=feature_name,
            desc=description,
            amount=amount_values,
            bin_labels=bin_labels,
            woe_clip=getattr(fitted_binner, "woe_clip", None),
        )
        if long_format:
            table.insert(2, "逾期标签", config["name"])
        if margins:
            table = add_margins(table)
        tables.append(table)
        target_names.append(config["name"])

    if long_format:
        final_table = _reorder_long_format_columns(pd.concat(tables, axis=0, ignore_index=True))
    elif len(tables) > 1:
        merge_columns = ["指标名称", "指标含义", "分箱标签"]
        if not del_grey:
            merge_columns.extend(["样本总数", "样本占比"])
        final_table = _merge_multi_target_tables(tables, target_names, merge_columns)
    else:
        final_table = tables[0]

    final_table.attrs["target_display_names"] = dict(zip(target.names(), target.names("at")))
    if return_binner:
        final_table = _finalize_bin_table(
            final_table,
            amount=amount,
            round_digits=round_digits,
            return_cols=return_cols,
            targets=target,
            del_grey=del_grey,
            handle_missing_target=handle_missing_target,
        )
        return final_table, fitted_binner
    return _finalize_bin_table(
        final_table,
        amount=amount,
        round_digits=round_digits,
        return_cols=return_cols,
        targets=target,
        del_grey=del_grey,
        handle_missing_target=handle_missing_target,
    )


@binning_options
def benchmark_binning_methods(
    data: pd.DataFrame,
    feature: str,
    overdue: Optional[Union[str, List[str]]] = None,
    dpds: Optional[Union[int, float, List[Union[int, float]]]] = None,
    max_n_bins: int = 5,
    min_bin_size: Union[float, int] = 0.01,
    monotonic: Union[bool, str] = "auto_asc_desc",
    methods: Optional[List[str]] = None,
    n_jobs: Union[int, float] = -1,
    parallel_backend: Optional[str] = None,
    parallel_config: Optional[Dict[str, Any]] = None,
    min_n_bins: int = 2,
    max_bin_size: Optional[Union[float, int]] = None,
    min_bad_rate: float = 0.0,
    missing_separate: bool = True,
    prebinning: Optional[Union[str, BaseBinning, Dict]] = "quantile",
    prebinning_params: Optional[Dict[str, Any]] = None,
    special_codes: Optional[List] = None,
    cat_cutoff: Optional[Union[float, int]] = None,
    random_state: Optional[int] = None,
    verbose: Union[bool, int] = False,
    decimal: int = 4,
    woe_clip: Optional[float] = None,
    lift_refine: bool = True,
    long_format: bool = False,
    del_grey: bool = False,
    *,
    target: Optional[TargetInput] = None,
    overdue_operator: str = ">",
    bin_params: Optional[Dict[str, Any]] = None,
    handle_missing_target="drop",
    **kwargs,
) -> pd.DataFrame:
    """逐方法对比 hscredit 内部分箱效果。

    仅使用 hscredit 内置分箱器，不依赖额外第三方分箱库。传入多个
    ``overdue`` 和多个 ``dpds`` 时，按全部组合分别执行基准测试。
    ``methods=None`` 时遍历  :attr:`OptimalBinning.VALID_METHODS`
    登记的所有方法。方法专属参数可通过 ``kwargs`` 透传给
    :class:`OptimalBinning` 。

    :param parallel_config: 默认值为 ``None`` 。并行配置字典或 ``None`` 。支持 ``adaptive`` 、 ``prefer`` 、 ``require`` 、
        ``batch_size`` 、 ``pre_dispatch`` 、 ``max_nbytes`` 、 ``mmap_mode`` 、
        ``temp_folder`` 、 ``timeout`` 、 ``verbose`` 、 ``inner_max_num_threads`` 、
        ``backend_kwargs`` ；并行数和后端应分别通过对应公共参数传入。

    :type parallel_config: Optional[Dict[str, Any]]

    :param parallel_backend: joblib 后端名称，默认 ``None`` 由模块选择；常用 ``"threading"`` 、
        ``"loky"`` 、 ``"multiprocessing"`` ，也可使用已注册后端。
        显式后端必须与 ``parallel_config`` 中的共享内存要求兼容。

    :type parallel_backend: Optional[str]

    :param n_jobs: 并行总预算，默认 ``-1`` 自动按物理核与工作量调度； ``1`` 或 ``None`` 为串行，
        正整数为 worker 上限， ``0 < n_jobs < 1`` 为物理核比例（向上取整）。
        不接受布尔值、 ``0`` 或小于 ``-1`` 的值；嵌套任务共享总预算。

    :type n_jobs: Union[int, float]

    :param data: 包含特征和逾期字段的数据集
    :type data: pd.DataFrame
    :param feature: 待比较的特征字段名
    :type feature: str
    :param target: 默认值为 ``None`` 。支持列名、一维 Series/ndarray/list、callable，
        或 ``{标签名: 标签数据或 callable}``；与 ``overdue+dpds`` 互斥。
        callable 接收当前完整 DataFrame；Series 按索引对齐，数组和列表按行位置对应。
    :param overdue: 默认值为 ``None`` 。逾期天数字段名或字段名序列；与 ``dpds`` 必须同时传入，
        与 ``target`` 互斥，标签方向由 ``overdue_operator`` 控制。
    :type overdue: Optional[Union[str, List[str]]]
    :param dpds: 默认值为 ``None`` 。逾期阈值标量或非空序列，支持整数或小数；
        必须与 ``overdue`` 同时传入。按 ``overdue × dpds`` 组合生成标签。
    :type dpds: Optional[Union[int, float, List[Union[int, float]]]]
    :param max_n_bins: 最大分箱数，默认 5
    :type max_n_bins: int
    :param min_bin_size: 每箱最小样本占比或样本数，默认 0.01
    :type min_bin_size: Union[float, int]
    :param monotonic: 单调性约束，默认 ``auto_asc_desc``
    :type monotonic: Union[bool, str]
    :param methods: 待比较方法；默认遍历全部已登记方法
    :type methods: Optional[List[str]]
    :param min_n_bins: 最小分箱数，默认 2
    :type min_n_bins: int
    :param max_bin_size: 默认值为 ``None`` 。每箱最大样本占比或样本数
    :type max_bin_size: Optional[Union[float, int]]
    :param min_bad_rate: 默认值为 ``0.0`` 。每箱最小坏样本率
    :type min_bad_rate: float
    :param missing_separate: 默认值为 ``True`` 。是否将缺失值单独分箱
    :type missing_separate: bool
    :param prebinning: 预分箱方法或配置，默认 ``quantile``
    :type prebinning: Optional[Union[str, BaseBinning, Dict]]
    :param prebinning_params: 预分箱参数；默认使用 ``{'max_n_bins': 100}``
    :type prebinning_params: Optional[Dict[str, Any]]
    :param special_codes: 默认值为 ``None`` 。特殊值列表
    :type special_codes: Optional[List]
    :param cat_cutoff: 默认值为 ``None`` 。类别合并阈值
    :type cat_cutoff: Optional[Union[float, int]]
    :param random_state: 默认值为 ``None`` 。随机种子
    :type random_state: Optional[int]
    :param verbose: 默认值为 ``False`` 。是否输出详细信息
    :type verbose: Union[bool, int]
    :param decimal: 默认值为 ``4`` 。切分点保留小数位数
    :type decimal: int
    :param woe_clip: 默认值为 ``None`` 。WOE 截断阈值
    :type woe_clip: Optional[float]
    :param lift_refine: 是否启用 Lift 优化，默认 True
    :type lift_refine: bool
    :param long_format: 是否返回平铺长表，默认 False，返回按逾期标签展开的两层列宽表
    :type long_format: bool
    :param kwargs: 透传给 ``OptimalBinning`` 的方法专属参数
    :return: 使用中文指标列名的分箱方法对比表

    :param del_grey: 是否逐标签剔除灰客户。``target`` 模式剔除非 0/1 的非缺失值；缺失由 handle_missing_target 独立处理；
        逾期模式下 ``>`` 剔除 ``(0, DPD]``，``>=`` 剔除 ``(0, DPD)``，
        ``<``、``<=`` 不设置灰区。各标签独立计算有效样本分母。
        默认 False；显式标签中非 0/1 值按 0 计算，逾期标签按比较结果计算。
    :param overdue_operator: 逾期标签比较符，支持 ``>`` 、 ``>=`` 、 ``<`` 、 ``<=`` ，默认 ``>`` 。
        满足比较条件记为坏样本(1)，否则为好样本(0)。
        ``del_grey=True`` 时， ``>`` 剔除 ``(0, dpd]`` ， ``>=`` 剔除 ``(0, dpd)`` ；
        ``<`` 和 ``<=`` 暂无灰客户，保留参数但不剔除样本。

    :type overdue_operator: str

    :param handle_missing_target: 缺失标签策略，默认 drop 剔除；positive 归为正样本，negative 归为负样本，raise 报错。与 del_grey 独立。
    """
    reject_legacy_target_keywords(kwargs)
    if target is None and overdue is None and dpds is None:
        overdue, dpds = "MOB1", [3, 0]
    data, targets = bind_targets(
        data,
        target,
        overdue,
        dpds,
        del_grey,
        overdue_operator,
        handle_missing_target=handle_missing_target,
    )
    validate_overdue_operator(overdue_operator)
    column_names = {
        "method": "分箱方法",
        "overdue": "逾期字段",
        "dpd": "逾期阈值",
        "n_bins": "分箱数",
        "head_lift": "首箱LIFT值",
        "tail_lift": "尾箱LIFT值",
        "edge_gap": "头尾LIFT差",
        "max_lift": "最大LIFT值",
        "min_lift": "最小LIFT值",
        "quadratic_lift": "LIFT二次项系数",
        "composite_score": "综合评分",
        "monotonic": "是否单调",
        "turns": "趋势转折数",
        "splits": "切分点",
        "lift_seq": "LIFT序列",
        "bad_rate_seq": "坏样本率序列",
    }
    internal_columns = list(column_names)

    if feature not in data.columns:
        raise KeyError(f"数据中不存在特征字段：{feature}")

    overdue_columns = list(targets.source_columns)
    dpd_values = list(dict.fromkeys(label.dpd for label in targets.labels))

    if methods is None:
        methods = list(OptimalBinning.VALID_METHODS)

    x = pd.to_numeric(data[feature], errors="coerce")

    def _eval_splits(x_s: pd.Series, y_s: pd.Series, splits: Optional[List], model_name: str, dpd: int) -> Dict[str, Any]:
        mask = x_s.notna() & y_s.notna()
        xv = x_s[mask].values.astype(float)
        yv = y_s[mask].values.astype(int)
        if len(xv) == 0:
            return {"method": model_name, "dpd": dpd, "error": "no valid samples"}

        sp = np.array(splits if splits is not None else [], dtype=float)
        bins = np.digitize(xv, sp, right=True)
        n_bins = len(sp) + 1

        counts = np.bincount(bins, minlength=n_bins).astype(float)
        bad = np.bincount(bins, weights=yv, minlength=n_bins).astype(float)
        bad_rate = bad / np.maximum(counts, 1.0)
        overall_bad_rate = max(yv.mean(), 1e-12)
        lift = bad_rate / overall_bad_rate

        diffs = np.diff(bad_rate)
        asc = bool(np.all(diffs >= -1e-12))
        desc = bool(np.all(diffs <= 1e-12))
        nz = np.sign(diffs)
        nz = nz[nz != 0]
        turns = 0 if len(nz) <= 1 else int(np.sum(nz[1:] * nz[:-1] < 0))

        return {
            "method": model_name,
            "dpd": dpd,
            "n_bins": int(n_bins),
            "head_lift": float(lift[0]),
            "tail_lift": float(lift[-1]),
            "edge_gap": float(abs(lift[-1] - lift[0])),
            "max_lift": float(np.max(lift)),
            "min_lift": float(np.min(lift)),
            "monotonic": bool(asc or desc),
            "turns": turns,
            "splits": sp.tolist(),
        }

    common_params = {
        "max_n_bins": max_n_bins,
        "min_n_bins": min_n_bins,
        "min_bin_size": min_bin_size,
        "max_bin_size": max_bin_size,
        "min_bad_rate": min_bad_rate,
        "monotonic": monotonic,
        "missing_separate": missing_separate,
        "prebinning": prebinning,
        "prebinning_params": {"max_n_bins": 100} if prebinning_params is None else prebinning_params,
        "special_codes": special_codes,
        "cat_cutoff": cat_cutoff,
        "random_state": random_state,
        "verbose": verbose,
        "decimal": decimal,
        "woe_clip": woe_clip,
        "lift_refine": lift_refine,
        "n_jobs": n_jobs,
        "parallel_backend": parallel_backend,
        "parallel_config": parallel_config,
        **kwargs,
    }

    tasks = []
    for name, definition in zip(targets.names(), targets.labels):
        for method in methods:
            tasks.append(
                (
                    x,
                    data[definition.column],
                    feature,
                    method,
                    definition.overdue if definition.overdue is not None else name,
                    definition.dpd,
                    dict(common_params),
                )
            )

    has_parallel_children = any(_binning_has_parallel_children(task[3], task[6]) for task in tasks)
    rows = parallel_execute(
        _benchmark_binning_call,
        tasks,
        n_jobs=n_jobs,
        parallel_backend=parallel_backend,
        parallel_config=parallel_config,
        task_labels=[f"{task[4]}:{task[5]}:{task[3]}" for task in tasks],
        default_backend="threading",
        has_parallel_children=has_parallel_children,
        workload=_feature_report_workload(
            data,
            len(tasks),
            has_parallel_children=has_parallel_children,
            operation="分箱方法基准",
            cost_per_item=16.0,
            parameters=[common_params],
            output_rows_per_task=1,
        ),
    )

    result = pd.DataFrame([row for row in rows if not row.get("error")])
    if result.empty:
        long_table = pd.DataFrame(columns=list(column_names.values()))
        if long_format:
            return long_table
        return _benchmark_binning_wide_table(long_table, methods, overdue_columns, dpd_values, overdue_operator=overdue_operator)

    for column in internal_columns:
        if column not in result.columns:
            result[column] = np.nan
    result = result.sort_values(
        ["overdue", "dpd", "monotonic", "edge_gap", "head_lift"],
        ascending=[True, True, False, False, False],
        na_position="last",
    )
    long_table = result[internal_columns].rename(columns=column_names).sort_values("综合评分", ascending=False).reset_index(drop=True)
    if targets.mode == "target":
        long_table = long_table.rename(columns={"逾期字段": "目标标签"}).drop(columns="逾期阈值")
        if long_format:
            return long_table
        metrics = [column for column in long_table if column not in ("目标标签", "分箱方法")]
        rows = []
        for method_name in long_table["分箱方法"].drop_duplicates():
            row = {("分箱详情", "分箱方法"): method_name}
            for name in targets.names():
                matched = long_table.loc[(long_table["分箱方法"] == method_name) & (long_table["目标标签"] == name)]
                for metric in metrics:
                    row[(name, metric)] = matched.iloc[0][metric] if len(matched) else np.nan
            rows.append(row)
        result = pd.DataFrame(rows)
        result.columns = pd.MultiIndex.from_tuples(result.columns)
        return result
    if long_format:
        return long_table
    return _benchmark_binning_wide_table(long_table, methods, overdue_columns, dpd_values, overdue_operator=overdue_operator)


def _normalize_efficiency_rules(
    feature: str,
    rules: Union[List, Tuple, np.ndarray, Dict[str, List]],
) -> Tuple[List, Dict[str, List]]:
    """标准化手工分箱规则，兼容 list 和 dict 两种输入方式。

    注意：已废弃，请使用 _generate_quantile_rules 生成固定分位数规则。
    """
    if rules is None:
        raise ValueError("rules 不能为空，请传入手工分箱边界列表或 {特征名: 边界列表} 字典")

    if isinstance(rules, dict):
        if feature not in rules:
            raise ValueError(f"rules 中未找到特征 '{feature}' 的分箱边界")
        feature_rules = rules[feature]
    else:
        feature_rules = rules

    if not isinstance(feature_rules, (list, tuple, np.ndarray)):
        raise ValueError("rules 必须是列表、元组、ndarray 或按特征名映射的字典")

    normalized_rules = list(feature_rules)
    if len(normalized_rules) == 0:
        raise ValueError("rules 不能为空列表")

    return normalized_rules, {feature: normalized_rules}


# 固定分位数列表，用于自动生成手工分箱边界
FIXED_QUANTILES = [0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99]


def _generate_quantile_rules(
    data: pd.DataFrame,
    feature: str,
    quantiles: Optional[List[float]] = None,
    decimals: int = 4,
) -> List[float]:
    """根据分位数列表自动生成分箱边界。

    :param data: 数据集
    :param feature: 特征名
    :param quantiles: 分位数列表，默认使用 FIXED_QUANTILES
    :param decimals: 保留小数位数，默认 4
    :return: 分箱边界列表（已去重并保留指定小数位）
    """
    if quantiles is None:
        quantiles = FIXED_QUANTILES

    x = pd.to_numeric(data[feature], errors="coerce")
    valid_mask = ~x.isna()
    x_valid = x[valid_mask]

    if len(x_valid) == 0:
        return []

    # 计算分位数对应的值
    boundaries = []
    for q in quantiles:
        value = x_valid.quantile(q)
        if pd.notna(value):
            # 转换为普通 Python float，避免 numpy 类型
            float_value = round(float(value), decimals)
            boundaries.append(float_value)

    # 去重并保持排序
    boundaries = sorted(set(boundaries))

    return boundaries


def _prepare_efficiency_dataset(
    data: pd.DataFrame,
    feature: str,
    target: str,
    overdue: Optional[Union[str, List[str]]] = None,
    dpds=None,
    del_grey: bool = False,
    overdue_operator: str = ">",
    *,
    handle_missing_target="drop",
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """为效率分析准备目标变量和可绘图数据。
    :param handle_missing_target: 缺失标签策略：drop 剔除（默认）、positive 归正、negative 归负、raise 报错；与 del_grey 独立。
    """
    if feature not in data:
        raise ValueError(f"数据中不存在特征列 '{feature}'")
    working_data, targets = bind_targets(
        data,
        target,
        overdue,
        dpds,
        del_grey,
        overdue_operator,
        default_target="target",
        handle_missing_target=handle_missing_target,
    )
    if len(targets) != 1:
        raise ValueError("单个效率图需要一个标签")
    actual_target = targets.columns[0]
    working_data = working_data.loc[working_data[actual_target].notna()].copy()
    score = pd.to_numeric(working_data[feature], errors="coerce")
    plot_data = working_data.loc[score.notna()].copy()
    plot_data[feature] = score.loc[score.notna()]
    if plot_data.empty:
        raise ValueError(f"特征 '{feature}' 没有有效数值数据")
    if plot_data[actual_target].nunique() != 2:
        raise ValueError("效率分析目标必须同时包含 0 和 1")
    return working_data, plot_data, actual_target


@binning_options(keep_config=True)
@analysis_inputs("data", roles=("date", "group", "amount"), multi_group=True)
def feature_efficiency_analysis(
    data: pd.DataFrame,
    feature: str,
    rules: Optional[Union[List, Tuple, np.ndarray, Dict[str, List]]] = None,
    target: Optional[TargetInput] = None,
    overdue: Optional[Union[str, List[str]]] = None,
    dpds=None,
    method: str = "mdlp",
    desc: Optional[str] = None,
    date: Optional[str] = None,
    group: Optional[Union[str, List[str]]] = None,
    freq: str = "M",
    max_n_bins: int = 5,
    min_bin_size: float = 0.05,
    missing_separate: bool = True,
    prebinning: Optional[Union[str, BaseBinning, Dict]] = "quantile",
    prebinning_params: Optional[Dict[str, Any]] = None,
    del_grey: bool = False,
    margins: bool = False,
    amount: Optional[str] = None,
    figsize: Tuple[float, float] = (15, 10),
    trend_figsize: Optional[Tuple[float, float]] = None,
    comparison_orientation: str = "horizontal",
    bin_params: Optional[Dict[str, Any]] = None,
    trend_kwargs: Optional[Dict[str, Any]] = None,
    output_dir: Optional[str] = None,
    suffix: str = "",
    quantiles: Optional[List[float]] = None,
    rule_decimals: int = 4,
    save: Optional[str] = None,
    n_jobs: Union[int, float] = -1,
    parallel_backend: Optional[str] = None,
    parallel_config: Optional[Dict[str, Any]] = None,
    *,
    overdue_operator: str = ">",
    handle_missing_target="drop",
    score_direction: str = "auto",
) -> Dict[str, Any]:
    """特征效率分析：对比手工分箱与自动分箱效果，并输出趋势图。

    适用于单个数值型指标或评分变量的快速效果评估。函数会：

    1. 自动生成分位数分箱规则（默认使用 [0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99]）

    2. 生成手工分箱与自动分箱两张分箱表

    3. 输出 2×2 组合图：上排为手工/自动分箱图，下排为 KS/ROC 曲线

    4. 当传入日期字段或分组字段时，额外输出手工分箱与自动分箱两张 bin_trend_plot 趋势图

    :param parallel_config: 默认值为 ``None`` 。并行配置字典或 ``None`` 。支持 ``adaptive`` 、 ``prefer`` 、 ``require`` 、
        ``batch_size`` 、 ``pre_dispatch`` 、 ``max_nbytes`` 、 ``mmap_mode`` 、
        ``temp_folder`` 、 ``timeout`` 、 ``verbose`` 、 ``inner_max_num_threads`` 、
        ``backend_kwargs`` ；并行数和后端应分别通过对应公共参数传入。

    :type parallel_config: Optional[Dict[str, Any]]

    :param parallel_backend: joblib 后端名称，默认 ``None`` 由模块选择；常用 ``"threading"`` 、
        ``"loky"`` 、 ``"multiprocessing"`` ，也可使用已注册后端。
        显式后端必须与 ``parallel_config`` 中的共享内存要求兼容。

    :type parallel_backend: Optional[str]

    :param n_jobs: 并行总预算，默认 ``-1`` 自动按物理核与工作量调度； ``1`` 或 ``None`` 为串行，
        正整数为 worker 上限， ``0 < n_jobs < 1`` 为物理核比例（向上取整）。
        不接受布尔值、 ``0`` 或小于 ``-1`` 的值；嵌套任务共享总预算。

    :type n_jobs: Union[int, float]

    :param score_direction: KS/ROC 图的指标方向，支持 auto、higher_risk、higher_safe。
    :param data: 输入数据集
    :type data: pd.DataFrame
    :param feature: 需要分析的特征名，建议为数值型指标/评分
    :type feature: str
    :param rules: 手工分箱边界，支持 list 或 {feature: list}。默认 None，表示自动使用 quantiles 生成分箱边界
    :type rules: Optional[Union[List, Tuple, np.ndarray, Dict[str, List]]]
    :param target: 默认值为 ``None`` 。支持列名、一维 Series/ndarray/list、callable，
        或 ``{标签名: 标签数据或 callable}``；与 ``overdue+dpds`` 互斥。
        callable 接收当前完整 DataFrame；Series 按索引对齐，数组和列表按行位置对应。
        None 且未指定逾期模式时使用数据中的 ``target`` 列。
    :type target: Optional[TargetInput]
    :param overdue: 默认值为 ``None`` 。逾期天数字段名或字段名序列；与 ``dpds`` 必须同时传入，
        与 ``target`` 互斥，标签方向由 ``overdue_operator`` 控制。
    :type overdue: Optional[Union[str, List[str]]]
    :param dpds: 默认值为 ``None`` 。逾期阈值标量或非空序列，支持整数或小数；
        必须与 ``overdue`` 同时传入。按 ``overdue × dpds`` 组合生成标签。
    :param method: 自动分箱方法，默认 mdlp
    :type method: str
    :param desc: 特征中文描述，默认使用 feature
    :type desc: Optional[str]
    :param date: 默认值为 ``None`` 。日期列，传入后生成按时间分组的趋势图
    :type date: Optional[str]
    :param group: 默认值为 ``None`` 。分组字段，支持单列或多列，传入后生成分组趋势图
    :type group: Optional[Union[str, List[str]]]
    :param freq: 日期聚合频率，默认 M
    :type freq: str
    :param max_n_bins: 自动分箱最大箱数，默认 5
    :type max_n_bins: int
    :param min_bin_size: 自动分箱最小箱占比，默认 0.05
    :type min_bin_size: float
    :param missing_separate: 缺失值是否单独分箱，默认 True
    :type missing_separate: bool
    :param prebinning: 预分箱配置，默认 quantile
    :type prebinning: Optional[Union[str, BaseBinning, Dict]]
    :param prebinning_params: 预分箱参数，默认 None
    :type prebinning_params: Optional[Dict[str, Any]]
    :param del_grey: 是否逐标签剔除灰客户。``target`` 模式剔除非 0/1 的非缺失值；缺失由 handle_missing_target 独立处理；
        逾期模式下 ``>`` 剔除 ``(0, DPD]``，``>=`` 剔除 ``(0, DPD)``，
        ``<``、``<=`` 不设置灰区。各标签独立计算有效样本分母。
        默认 False；显式标签中非 0/1 值按 0 计算，逾期标签按比较结果计算。
    :type del_grey: bool
    :param margins: 是否追加合计行，默认 False
    :type margins: bool
    :param amount: 默认值为 ``None`` 。金额字段，传入后输出金额口径分箱表
    :type amount: Optional[str]
    :param figsize: 2×2 组合图尺寸，默认 (15, 10)
    :type figsize: Tuple[float, float]
    :param trend_figsize: 趋势图尺寸，默认 None（由 bin_trend_plot 自动计算）
    :type trend_figsize: Optional[Tuple[float, float]]
    :param comparison_orientation: 两张分箱图的方向，默认 horizontal
    :type comparison_orientation: str
    :param bin_params: 默认值为 ``None`` 。额外传给自动分箱 feature_bin_stats 的参数
    :type bin_params: Optional[Dict[str, Any]]
    :param trend_kwargs: 默认值为 ``None`` 。额外传给 bin_trend_plot 的参数
    :type trend_kwargs: Optional[Dict[str, Any]]
    :param output_dir: 图片保存目录，默认 None（不落盘）
    :type output_dir: Optional[str]
    :param suffix: 保存文件名后缀，默认空字符串
    :type suffix: str
    :param quantiles: 分位数列表，用于自动生成分箱边界。默认 [0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99]
    :type quantiles: Optional[List[float]]
    :param rule_decimals: 分箱边界保留的小数位数，默认 4
    :type rule_decimals: int
    :param save: 比较图片保存路径，如果提供则将生成的比较图保存至指定路径，默认为 None
    :type save: Optional[str]
    :return: dict，包含分箱表、分箱规则、组合图与趋势图

    Example::

        >>> # 自动使用分位数生成手工分箱规则
        >>> result = feature_efficiency_analysis(
        ...     data=df,
        ...     feature='score',
        ...     target='target',
        ...     method='mdlp',
        ...     date='apply_date'
        ... )
        >>> result['manual_table']
        >>> result['comparison_figure']

        >>> # 手动指定分箱规则
        >>> result = feature_efficiency_analysis(
        ...     data=df,
        ...     feature='score',
        ...     rules=[450, 520, 600, 680],
        ...     target='target',
        ...     method='mdlp'
        ... )

    :param overdue_operator: 逾期标签比较符，支持 ``>`` 、 ``>=`` 、 ``<`` 、 ``<=`` ，默认 ``>`` 。
        满足比较条件记为坏样本(1)，否则为好样本(0)。
        ``del_grey=True`` 时， ``>`` 剔除 ``(0, dpds]`` ， ``>=`` 剔除 ``(0, dpds)`` ；
        ``<`` 和 ``<=`` 暂无灰客户，保留参数但不剔除样本。

    :type overdue_operator: str

    :param handle_missing_target: 缺失标签策略，默认 drop 剔除；positive 归为正样本，negative 归为负样本，raise 报错。与 del_grey 独立。
    """
    validate_overdue_operator(overdue_operator)
    call_parameters = dict(locals())
    data, target = bind_targets(
        data,
        target,
        overdue,
        dpds,
        del_grey,
        overdue_operator,
        default_target="target",
        handle_missing_target=handle_missing_target,
    )
    overdue, dpds = None, None
    if len(target) > 1:
        per_target = {}
        for position, name in enumerate(target.names("space")):
            options = dict(call_parameters, data=data, target=target.single(position), overdue=None, dpds=None)
            options["suffix"] = f"{suffix}_target_{position + 1}"
            if save:
                root, ext = os.path.splitext(os.fspath(save))
                options["save"] = f"{root}_target_{position + 1}{ext}"
            per_target[name] = feature_efficiency_analysis(**options)
        tables = {}
        for key in ("manual_table", "auto_table"):
            parts = []
            for name, result in per_target.items():
                table = result[key].copy()
                table.insert(2, "逾期标签", name)
                parts.append(table)
            tables[key] = pd.concat(parts, ignore_index=True)
        return {
            "feature": feature,
            "target": list(per_target),
            "targets": per_target,
            **tables,
            "manual_rules": {name: value["manual_rules"] for name, value in per_target.items()},
            "auto_rules": {name: value["auto_rules"] for name, value in per_target.items()},
            "comparison_figure": None,
            "comparison_figures": {name: value["comparison_figure"] for name, value in per_target.items()},
            "trend_figures": {f"{name}:{key}": fig for name, value in per_target.items() for key, fig in value["trend_figures"].items()},
            "saved_paths": {f"{name}:{key}": path for name, value in per_target.items() for key, path in value["saved_paths"].items()},
        }
    feature_desc = desc or feature
    bin_params = bin_params.copy() if bin_params else {}
    # 自动分箱与手工分箱比较的是同一标签，算法参数不能改写外层明确指定的比较符。
    bin_params["overdue_operator"] = overdue_operator
    bin_params["del_grey"] = del_grey
    bin_params["target"] = target
    bin_params["overdue"] = None
    bin_params["dpds"] = None
    trend_kwargs = trend_kwargs.copy() if trend_kwargs else {}
    for reserved_key in ["data", "feature", "target", "group", "date", "freq", "figsize", "title", "rules", "method"]:
        trend_kwargs.pop(reserved_key, None)

    # 如果未提供 rules，自动根据分位数生成分箱边界
    if rules is None:
        manual_rules_list = _generate_quantile_rules(data, feature, quantiles, rule_decimals)
        manual_rules_dict = {feature: manual_rules_list}
    else:
        manual_rules_list, manual_rules_dict = _normalize_efficiency_rules(feature, rules)

    working_data, plot_data, actual_target = _prepare_efficiency_dataset(
        data=data,
        feature=feature,
        target=target,
        overdue=overdue,
        dpds=dpds,
        del_grey=del_grey,
        overdue_operator=overdue_operator,
        handle_missing_target=handle_missing_target,
    )

    common_bin_params = dict(
        max_n_bins=max_n_bins,
        min_bin_size=min_bin_size,
        missing_separate=missing_separate,
        prebinning=prebinning,
        prebinning_params=prebinning_params,
        del_grey=del_grey,
        overdue_operator=overdue_operator,
        margins=margins,
        amount=amount,
        desc=feature_desc,
        handle_missing_target=handle_missing_target,
    )
    target_params = {"target": target} if overdue is None else {"target": target, "overdue": overdue, "dpds": dpds}

    common_call = dict(
        data=working_data,
        feature=feature,
        n_jobs=-1,
        parallel_backend=parallel_backend,
        parallel_config=parallel_config,
        **target_params,
        **common_bin_params,
    )
    table_tasks = [
        ("manual", {**common_call, "rules": manual_rules_list}),
        ("auto", {**bin_params, **common_call, "method": method, "return_rules": True}),
    ]
    has_parallel_children = _binning_has_parallel_children(method, table_tasks[1][1])
    table_results = dict(
        parallel_execute(
            _feature_efficiency_table_call,
            table_tasks,
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
            parallel_config=parallel_config,
            task_labels=["manual", "auto"],
            default_backend="threading",
            has_parallel_children=has_parallel_children,
            workload=_feature_report_workload(
                working_data,
                len(table_tasks),
                has_parallel_children=has_parallel_children,
                operation="特征效率分箱对比",
                parameters=[task[1] for task in table_tasks],
            ),
        )
    )
    manual_table = table_results["manual"]
    auto_table, auto_rules_map = table_results["auto"]
    auto_rules = auto_rules_map.get(feature, [])

    comparison_fig, comparison_axes = plt.subplots(2, 2, figsize=figsize)
    comparison_axes = np.asarray(comparison_axes).reshape(-1)

    bin_plot(
        manual_table.copy(),
        ax=comparison_axes[0],
        title="手工分箱图",
        desc="",
        orientation=comparison_orientation,
        metric_summary_layout="full_width_center",
    )
    manual_panel_axes = [axis for axis in comparison_fig.axes if np.allclose(axis.get_position().bounds, comparison_axes[0].get_position().bounds)]
    bin_plot(
        auto_table.copy(),
        ax=comparison_axes[1],
        title=f"自动分箱图({method})",
        desc="",
        orientation=comparison_orientation,
        metric_summary_layout="full_width_center",
    )
    ks_plot(plot_data[feature], plot_data[actual_target], score_direction=score_direction, axes=[comparison_axes[2], comparison_axes[3]])
    comparison_axes[2].set_title("KS 曲线")
    comparison_axes[3].set_title("ROC 曲线")
    comparison_fig.suptitle(f"{feature_desc} 分箱效率分析", fontsize=14, fontweight="bold")
    comparison_fig.tight_layout(rect=(0, 0, 1, 0.94))

    bin_legend_entries = {}
    for axis in manual_panel_axes:
        handles, labels = axis.get_legend_handles_labels()
        for handle, label in zip(handles, labels):
            bin_legend_entries.setdefault(label, handle)
    if bin_legend_entries:
        bin_legend = comparison_fig.legend(
            handles=list(bin_legend_entries.values()),
            labels=list(bin_legend_entries),
            loc="upper center",
            ncol=len(bin_legend_entries),
            bbox_to_anchor=(0.5, 0.94),
            frameon=False,
            fontsize=9,
        )
        _layout_top_center_legend(
            comparison_fig,
            bin_legend,
            title=comparison_fig._suptitle,
            axes=list(comparison_axes),
        )

    trend_figures: Dict[str, plt.Figure] = {}
    if date is not None or group is not None:
        common_trend_params = dict(
            data=working_data,
            feature=feature,
            target=actual_target,
            group=group,
            date=date,
            freq=freq,
            figsize=trend_figsize,
            **trend_kwargs,
        )

        trend_figures["manual"] = bin_trend_plot(
            **common_trend_params,
            rules=manual_rules_dict,
            title=f"{feature_desc} 手工分箱趋势图",
        )

        auto_trend_params = common_trend_params.copy()
        auto_trend_params["title"] = f"{feature_desc} 自动分箱趋势图({method})"
        if auto_rules:
            auto_trend_params["rules"] = {feature: auto_rules}
        else:
            auto_trend_params["method"] = method
            auto_trend_params["max_n_bins"] = max_n_bins
            auto_trend_params["min_bin_size"] = min_bin_size
            auto_trend_params.update({key: value for key, value in bin_params.items() if key not in {"target", "overdue", "dpds", "del_grey", "overdue_operator"}})
        trend_figures["auto"] = bin_trend_plot(**auto_trend_params)

    # Save comparison figure if save path is provided
    _save_fig = None  # Will be set when needed
    saved_paths: Dict[str, str] = {}

    if save is not None and save != "":
        # Import save_figure utility for consistency
        from ..core.viz.utils import save_figure

        _save_fig = save_figure
        _save_fig(comparison_fig, save)
        saved_paths["comparison"] = save

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)

        comparison_path = _figure_path(output_dir, f"feature_efficiency_comparison_{feature}{suffix}")
        # Only save comparison figure via output_dir if save parameter wasn't provided
        if save is None or save == "":
            if _save_fig is None:
                from ..core.viz.utils import save_figure

                _save_fig = save_figure
            _save_fig(comparison_fig, comparison_path)
            saved_paths["comparison"] = comparison_path

        for trend_name, trend_fig in trend_figures.items():
            trend_path = _figure_path(output_dir, f"feature_efficiency_trend_{trend_name}_{feature}{suffix}")
            if _save_fig is None:
                from ..core.viz.utils import save_figure

                _save_fig = save_figure
            _save_fig(trend_fig, trend_path)
            saved_paths[f"trend_{trend_name}"] = trend_path

    return {
        "feature": feature,
        "feature_desc": feature_desc,
        "target": target.names("space")[0],
        "manual_table": manual_table,
        "auto_table": auto_table,
        "manual_rules": manual_rules_list,
        "auto_rules": auto_rules,
        "comparison_figure": comparison_fig,
        "trend_figures": trend_figures,
        "saved_paths": saved_paths,
    }


@analysis_inputs("data", roles=("date", "amount"), normalize_frequency=False)
def auto_feature_analysis(
    data: pd.DataFrame,
    features=None,
    target: Optional[TargetInput] = None,
    overdue=None,
    dpds=None,
    date=None,
    data_summary_comment="",
    freq="M",
    save=None,
    sheet="分析报告",
    start_col=2,
    start_row=2,
    dropna=False,
    writer_params=None,
    bin_params=None,
    feature_map=None,
    corr=False,
    pictures=None,
    suffix="",
    output_dir="model_report",
    margins=False,
    amount=None,
    image_table_gap_rows=None,
    n_jobs=-1,
    parallel_backend=None,
    parallel_config=None,
    condition_color=None,
    del_grey: Optional[bool] = None,
    show_progress: bool = True,
    *,
    binning_fallback: bool = False,
    progress_callback=None,
    long_format: Optional[bool] = None,
    overdue_operator: Optional[str] = None,
    mode: Optional[str] = None,
    return_result: bool = False,
    score_direction: Union[str, Dict[str, str]] = "auto",
    handle_missing_target="drop",
):
    """自动特征分析.

    用于三方数据评估或自有评分效果评估。生成包含数据集概况、特征分箱统计、
    KS 曲线、分布图等内容的 Excel 分析结果。

    :param score_direction: KS/ROC 图的指标方向，支持 auto、higher_risk、higher_safe，也可按字段名传入方向字典。未指定的字段沿用 auto。
    :param parallel_config: 默认值为 ``None`` 。并行配置字典或 ``None`` 。支持 ``adaptive`` 、 ``prefer`` 、 ``require`` 、
        ``batch_size`` 、 ``pre_dispatch`` 、 ``max_nbytes`` 、 ``mmap_mode`` 、
        ``temp_folder`` 、 ``timeout`` 、 ``verbose`` 、 ``inner_max_num_threads`` 、
        ``backend_kwargs`` ；并行数和后端应分别通过对应公共参数传入。

    :param parallel_backend: joblib 后端名称，默认 ``None`` 由模块选择；常用 ``"threading"`` 、
        ``"loky"`` 、 ``"multiprocessing"`` ，也可使用已注册后端。
        显式后端必须与 ``parallel_config`` 中的共享内存要求兼容。

    :param n_jobs: 并行总预算，默认 ``-1`` 自动按物理核与工作量调度； ``1`` 或 ``None`` 为串行，
        正整数为 worker 上限， ``0 < n_jobs < 1`` 为物理核比例（向上取整）。
        不接受布尔值、 ``0`` 或小于 ``-1`` 的值；嵌套任务共享总预算。

    :param mode: 执行模式，默认 ``None`` 保留传统异常行为； ``"strict"`` 在必需章节失败时
        抛出携带报告结果的 ``ReportGenerationError`` ； ``"best_effort"`` 记录章节状态。
        ``return_result=True`` 且未指定模式时使用 ``"best_effort"`` 。

    :type mode: Optional[str]
    :param return_result: 默认 ``False`` 返回 ``(end_row, end_col)`` ； ``True`` 返回
        :class:`hscredit.report.result.ReportResult` ，包含表格、状态与结束位置。
        尽力模式下仍须检查章节状态，不可把有失败章节的结果视为完整报告。

    :type return_result: bool

    :param data: 需要评估的数据集，需要包含目标变量
    :type data: pd.DataFrame
    :param features: 默认值为 ``None`` 。需要进行分析的特征名称，支持单个字符串或列表
    :param target: 默认值为 ``None`` 。支持列名、一维 Series/ndarray/list、callable，
        或 ``{标签名: 标签数据或 callable}``；与 ``overdue+dpds`` 互斥。
        callable 接收当前完整 DataFrame；Series 按索引对齐，数组和列表按行位置对应。
        None 且未指定逾期模式时使用数据中的 ``target`` 列。
    :type target: Optional[TargetInput]
    :param overdue: 默认值为 ``None`` 。逾期天数字段名或字段名序列；与 ``dpds`` 必须同时传入，
        与 ``target`` 互斥，标签方向由 ``overdue_operator`` 控制。
    :param dpds: 默认值为 ``None`` 。逾期阈值标量或非空序列，支持整数或小数；
        必须与 ``overdue`` 同时传入。按 ``overdue × dpds`` 组合生成标签。
    :param date: 默认值为 ``None`` 。日期列，用于时间维度分布分析
    :param freq: 日期统计粒度，默认按月 "M"
    :param data_summary_comment: 默认值为 ``''`` 。数据备注信息
    :param save: 默认 None；Excel 文件路径或 hscredit ExcelWriter；传入 writer 时仅写入，不保存或关闭。
    :param sheet: 工作表名称或 openpyxl Worksheet，默认“分析报告”；Worksheet 与 writer 必须属于同一工作簿。
    :param start_col: 默认值为 ``2`` 。起始列
    :param start_row: 默认值为 ``2`` 。起始行
    :param dropna: 默认值为 ``False`` 。是否剔除缺失值
    :param writer_params: 默认值为 ``None`` 。Excel 写入器初始化参数
    :param binning_fallback: 默认 False。启用后，仅对约束无解的字段逐步放宽样本量、箱数、单调性和最低坏率限制，
        必要时改用单个普通箱。报告列出降级明细，其余错误仍由 mode 控制。
    :type binning_fallback: bool
    :param progress_callback: 可选的进度回调，按顺序接收进度百分比、阶段说明和本批变量综合统计表。
        非统计阶段第三个参数为 None。回调在主调线程运行，进度不代表报告已发布。
    :param long_format: 按标签逐行输出分箱表。省略时沿用 bin_params 的设置，默认使用宽表。
    :param bin_params: 默认值为 ``None`` 。分箱统计参数，支持 feature_bin_stats 的参数
    :param feature_map: 默认值为 ``None`` 。特征名称映射字典
    :param corr: 默认值为 ``False`` 。是否计算特征相关性
    :param pictures: 默认值为 ``None`` 。需要生成的图片列表，支持 ["ks", "hist", "bin"]
    :param suffix: 默认值为 ``''`` 。文件名后缀，避免同名文件被覆盖
    :param output_dir: 默认值为 ``'model_report'`` 。图片输出目录
    :param margins: 是否在每个特征分箱表末尾添加合计行，默认 False
    :param amount: 默认值为 ``None`` 。放款金额或余额字段名称。传入后同时生成订单口径和金额口径两张分箱表
    :param image_table_gap_rows: 默认值为 ``None`` 。图片区与分箱表之间的额外空行数
    :param condition_color: 条件格式颜色，默认按指标选色 ；支持颜色字符串、色阶列表或按列配置的字典
    :param del_grey: 是否逐标签剔除灰客户。``target`` 模式剔除非 0/1 的非缺失值；缺失由 handle_missing_target 独立处理；
        逾期模式下 ``>`` 剔除 ``(0, DPD]``，``>=`` 剔除 ``(0, DPD)``，
        ``<``、``<=`` 不设置灰区。各标签独立计算有效样本分母。
        默认 None 表示沿用 ``bin_params`` 配置，未配置时为 False；显式值优先。
    :type del_grey: Optional[bool]
    :param show_progress: 是否实时显示特征处理进度和当前字段，默认 True
    :type show_progress: bool
    :return: (end_row, end_col) 分析结束位置

    **参考样例**

    >>> from hscredit.report.feature_analyzer import auto_feature_analysis
    >>> auto_feature_analysis(data, features=['feature1'], target='target', save='分析结果.xlsx')

    :param overdue_operator: 逾期标签比较符，支持 ``>`` 、 ``>=`` 、 ``<`` 、 ``<=`` ，默认 ``>`` 。
        满足比较条件记为坏样本(1)，否则为好样本(0)。
        ``del_grey=True`` 时， ``>`` 剔除 ``(0, dpd]`` ， ``>=`` 剔除 ``(0, dpd)`` ；
        ``<`` 和 ``<=`` 暂无灰客户，保留参数但不剔除样本。
        默认 None 时沿用 ``bin_params`` 的比较符；显式参数优先。

    :type overdue_operator: Optional[str]

    **参考样例**

    >>> import pandas as pd
    >>> from hscredit.report import auto_feature_analysis
    >>> data = pd.read_excel("examples/hscredit_yyp.xlsx")
    >>> result = auto_feature_analysis(
    ...     data, features=["衡枢鉴真分老客版", "近六个月非银多头机构数", "青云24"],
    ...     target="FPD", date="放款时间", amount="放款金额",
    ...     save="特征分析.xlsx", pictures=["bin"], n_jobs=1,
    ...     mode="strict", return_result=True,
    ... )

    :param handle_missing_target: 缺失标签策略，默认 drop 剔除；positive 归为正样本，negative 归为负样本，raise 报错。与 del_grey 独立。
    """
    parameters = dict(locals())
    parameters.pop("mode")
    parameters.pop("return_result")
    from .result import ReportGenerationError, ReportResult

    result = ReportResult(mode=mode or "best_effort", metadata={"报告类型": "特征报告", "输入行数": len(data)}) if mode is not None or return_result else None
    if result is not None:
        result.plan("输入与分箱计算", input_rows=len(data))
        result.current_section = "输入与分箱计算"
    try:
        position = _auto_feature_analysis_impl(**parameters, _report_result=result)
        if result is not None:
            result.metadata["结束位置"] = position
        return result if return_result else position
    except Exception as exc:
        if result is not None:
            result.failure(getattr(result, "current_section", "报告执行或发布"), f"{type(exc).__name__}: {exc}")
            if result.mode == "strict":
                raise ReportGenerationError(f"特征报告未完成: {exc}", result) from exc
            if return_result:
                return result
        raise


def _auto_feature_analysis_impl(
    data: pd.DataFrame,
    features=None,
    target: Optional[TargetInput] = None,
    overdue=None,
    dpds=None,
    date=None,
    data_summary_comment="",
    freq="M",
    save=None,
    sheet="分析报告",
    start_col=2,
    start_row=2,
    dropna=False,
    writer_params=None,
    bin_params=None,
    feature_map=None,
    corr=False,
    pictures=None,
    suffix="",
    output_dir="model_report",
    margins=False,
    amount=None,
    image_table_gap_rows=None,
    n_jobs=-1,
    parallel_backend=None,
    parallel_config=None,
    condition_color=None,
    del_grey: Optional[bool] = None,
    show_progress: bool = True,
    *,
    binning_fallback: bool = False,
    progress_callback=None,
    long_format: Optional[bool] = None,
    overdue_operator: Optional[str] = None,
    _report_result=None,
    score_direction: Union[str, Dict[str, str]] = "auto",
    handle_missing_target="drop",
):
    """自动特征分析.

    用于三方数据评估或自有评分效果评估。生成包含数据集概况、特征分箱统计、
    KS 曲线、分布图等内容的 Excel 分析结果。

    :param data: 需要评估的数据集，需要包含目标变量
    :param features: 需要进行分析的特征名称，支持单个字符串或列表
    :param target: 目标变量名称
    :param overdue: 逾期天数字段名称，与 target 参数互斥
    :param dpds: 逾期定义方式，默认逾期天数 > DPD 为坏样本（可通过 overdue_operator 调整）
    :param date: 日期列，用于时间维度分布分析
    :param freq: 日期统计粒度，默认按月 "M"
    :param data_summary_comment: 数据备注信息
    :param save: Excel 文件路径或 ExcelWriter 对象
    :param sheet: 工作表名称
    :param start_col: 起始列
    :param start_row: 起始行
    :param dropna: 是否剔除缺失值
    :param writer_params: Excel 写入器初始化参数
    :param binning_fallback: 是否对约束不可行的字段单独降级并记录实际处理方式。
    :param progress_callback: 接收百分比、阶段说明和本批变量综合统计表的回调。
    :param long_format: 按标签逐行输出分箱表。省略时沿用 bin_params 的设置，默认使用宽表。
    :param bin_params: 分箱统计参数，支持 feature_bin_stats 的参数
    :param feature_map: 特征名称映射字典
    :param corr: 是否计算特征相关性
    :param pictures: 需要生成的图片列表，支持 ["ks", "hist", "bin"]
    :param suffix: 文件名后缀，避免同名文件被覆盖
    :param output_dir: 图片输出目录
    :param margins: 是否在每个特征分箱表末尾添加合计行，默认 False
    :param amount: 放款金额或余额字段名称。传入后同时生成订单口径和金额口径两张分箱表
    :param image_table_gap_rows: 图片区与分箱表之间的额外空行数
    :param condition_color: 条件格式颜色，默认按指标选色 ；支持颜色字符串、色阶列表或按列配置的字典
    :param del_grey: 是否按 overdue_operator 对应区间剔除灰样本； ``<`` 、 ``<=`` 下不剔除。
        显式传入时优先于 ``bin_params['del_grey']`` ；默认 None 表示沿用 ``bin_params`` 配置。
        启用后，样本总体分布、样本时间分布及时间分布图也会按各逾期口径剔除灰样本
        变量综合统计和单标签图形使用首个标签剔灰后的样本，包含样本数及 IV/KS。

    :param show_progress: 是否实时显示特征处理进度和当前字段，默认 True
    :return: (end_row, end_col) 分析结束位置

    **参考样例**

    >>> from hscredit.report.feature_analyzer import auto_feature_analysis
    >>> auto_feature_analysis(data, features=['feature1'], target='target', save='分析结果.xlsx')

    :param overdue_operator: 逾期标签比较符，支持 ``>`` 、 ``>=`` 、 ``<`` 、 ``<=`` ，默认 ``>`` 。
        满足比较条件记为坏样本(1)，否则为好样本(0)。
        ``del_grey=True`` 时， ``>`` 剔除 ``(0, dpd]`` ， ``>=`` 剔除 ``(0, dpd)`` ；
        ``<`` 和 ``<=`` 暂无灰客户，保留参数但不剔除样本。
        默认 None 时沿用 ``bin_params`` 的比较符；显式参数优先。

    :param handle_missing_target: 缺失标签策略，默认 drop 剔除；positive 归为正样本，negative 归为负样本，raise 报错。与 del_grey 独立。
    """

    validate_report_output(save, sheet)
    _validate_report_parallel(n_jobs, parallel_backend, parallel_config)
    if _report_result is not None:
        for name, column in (("日期字段", date), ("金额字段", amount)):
            if column is not None and column not in data.columns:
                _report_result.failure(name, f"请求字段不存在: {column}")
        if date is not None and date in data.columns:
            parsed = pd.to_datetime(data[date], errors="coerce")
            if (data[date].notna() & parsed.isna()).any():
                _report_result.failure("日期字段", f"日期字段 {date} 包含无法解析的值")
    if writer_params is None:
        writer_params = {}
    if bin_params is None:
        bin_params = {}
    else:
        bin_params = dict(bin_params)
    if long_format is not None:
        if not isinstance(long_format, (bool, np.bool_)):
            raise ValueError("long_format 必须为布尔值")
        bin_params["long_format"] = bool(long_format)
    if del_grey is not None:
        bin_params["del_grey"] = del_grey
    overdue_operator = bin_params.get("overdue_operator", ">") if overdue_operator is None else overdue_operator
    validate_overdue_operator(overdue_operator)
    bin_params["overdue_operator"] = overdue_operator
    del_grey_enabled = bool(bin_params.get("del_grey", False))
    bin_params["del_grey"] = del_grey_enabled
    bin_params.setdefault("n_jobs", n_jobs)
    bin_params.setdefault("parallel_backend", parallel_backend)
    bin_params.setdefault("parallel_config", parallel_config)
    if feature_map is None:
        feature_map = {}
    if pictures is None:
        pictures = ["bin", "ks", "hist"]

    init_setting()

    data, targets = bind_targets(
        data,
        target,
        overdue,
        dpds,
        del_grey_enabled,
        overdue_operator,
        default_target="target",
        handle_missing_target=handle_missing_target,
    )
    target = targets.columns[0]
    overdue, dpds = None, None
    target_label_names = targets.names("plain")
    target_display_labels = dict(zip(target_label_names, targets.names("at")))
    target_y_map = {name: values.to_numpy() for name, values in targets.y_map(data, "plain").items()}
    del_grey_enabled = targets.needs_filtering(data)
    if features is not None and not isinstance(features, (list, tuple)):
        features = [features]
    if features is None:
        excluded_features = {date, *targets.source_columns, *targets.columns}
        if targets.mode == "overdue":
            excluded_features.add("target")
        features = [column for column in data.columns if column not in excluded_features]

    if date is not None and date in data.columns and not pd.api.types.is_datetime64_any_dtype(data[date]):
        converted_date = pd.to_datetime(data[date], errors="coerce")
        if converted_date.notna().sum() < len(data) * 0.5 and pd.api.types.is_numeric_dtype(data[date]):
            converted_date_excel = pd.to_datetime(data[date], unit="D", errors="coerce")
            if converted_date_excel.notna().sum() > converted_date.notna().sum():
                converted_date = converted_date_excel
        data[date] = converted_date

    if bin_params and "del_grey" in bin_params and bin_params.get("del_grey"):
        merge_columns = ["指标名称", "指标含义", "分箱标签"]
    else:
        merge_columns = ["指标名称", "指标含义", "分箱标签", "样本总数", "样本占比"]

    if bin_params.get("long_format"):
        merge_columns.insert(2, "逾期标签")

    return_cols = []
    if bin_params and bin_params.get("return_cols"):
        return_cols = bin_params.pop("return_cols")
        if not isinstance(return_cols, (list, np.ndarray)):
            return_cols = [return_cols]
        return_cols = list(set(return_cols) - set(merge_columns))

    def notify(percent, message, summary=None):
        if progress_callback is not None:
            progress_callback(percent, message, summary)

    # 纯计算阶段：任何任务失败时，不接触外部 writer，也不创建图片目录。
    total = len(features)
    notify(10, f"正在统计 {len(data):,} 行样本、{total} 个字段的标签分布")
    dataset_labels = ["整体样本"]
    sample_stats, sample_percent_cols = build_sample_stats_table(
        dataset_labels,
        [target_y_map],
        target_label_names,
        display_labels=target_display_labels,
        n_jobs=n_jobs,
        parallel_backend=parallel_backend,
        parallel_config=parallel_config,
        target_specific_totals=del_grey_enabled,
    )
    time_distribution = None
    time_percent_cols = []
    if date is not None and date in data.columns:
        dates = pd.to_datetime(data[date], errors="coerce")
        try:
            period_values = date_groups(dates, freq).to_numpy()
        except Exception as exc:
            if _report_result is not None:
                _report_result.failure("时间频率回退", f"日期频率 {freq} 无效，回退为月频: {exc}")
            period_values = date_groups(dates, "M").to_numpy()
        time_distribution, time_percent_cols = build_group_distribution_table(
            dataset_labels,
            [target_y_map],
            [period_values],
            target_label_names,
            display_labels=target_display_labels,
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
            parallel_config=parallel_config,
            target_specific_totals=del_grey_enabled,
        )

    # 综合统计和单标签图形使用首个标签的有效样本；灰客户不能重新作为好客户参与 IV/KS。
    summarized = 0

    def named_summary(table):
        if feature_map and "特征名" in table:
            table = table.copy(deep=False)
            table.insert(1, "中文名称", table["特征名"].map(feature_map).fillna(""))
        return table

    def summary_ready(batch):
        nonlocal summarized
        summarized += len(batch)
        notify(12 + 23 * summarized // max(1, total), f"已计算变量综合统计（{summarized}/{total}）", named_summary(batch))

    notify(12, f"正在计算变量综合统计（0/{total}）")
    valid = data[target].notna()
    summary_data = data if valid.all() else data.loc[valid, list(dict.fromkeys([*features, target]))]
    feature_summary = summary_data.summary(
        features=list(features),
        y=summary_data[target],
        n_jobs=n_jobs,
        parallel_backend=parallel_backend,
        parallel_config=parallel_config,
        batch_callback=summary_ready if progress_callback is not None else None,
    )
    if "特征名" not in feature_summary.columns:
        index_name = feature_summary.index.name or "index"
        feature_summary = feature_summary.reset_index().rename(columns={index_name: "特征名"})
    feature_summary = named_summary(feature_summary)
    if corr:
        notify(36, f"正在计算 {total} 个字段的相关性")
    corr_table = data[list(features)].select_dtypes(include="number").corr() if corr else None

    use_amount = amount is not None and amount in data.columns

    def iter_feature_tasks():
        for col in features:
            required = [col, *targets.columns]
            if overdue is not None:
                required.extend(overdue)
            if use_amount:
                required.append(amount)
            required = list(dict.fromkeys(required))
            yield (
                data.loc[:, required],
                col,
                targets,
                overdue,
                dpds,
                dropna,
                use_amount,
                amount,
                f"{feature_map.get(col, col)}",
                margins,
                bin_params,
            )

    feature_method = bin_params.get("method", "mdlp")
    has_parallel_children = _binning_has_parallel_children(feature_method, bin_params)
    progress_reporter = _FeatureProgressReporter(show_progress, len(features))
    progress_manager = None
    progress_queue = None
    progress_monitor = None
    progress_stop_event = None
    try:
        task_reporter = progress_reporter if show_progress else None
        if show_progress and parallel_backend not in (None, "threading", "sequential"):
            from joblib.externals.loky.backend.context import get_context

            progress_manager = get_context().Manager()
            progress_queue = progress_manager.Queue()
            progress_stop_event = threading.Event()
            task_reporter = _QueueProgressReporter(progress_queue)
            progress_monitor = threading.Thread(
                target=_monitor_auto_feature_progress,
                args=(progress_queue, progress_reporter, progress_stop_event),
                daemon=True,
            )
            progress_monitor.start()

        notify(40, f"正在计算特征分箱（0/{total}）")
        # 只在外层按窗口消费结果，分箱器内部仍使用原配置，不向子进程传递回调。
        execution_config = {**(parallel_config or {}), "result_retention": "iterator"} if progress_callback is not None else parallel_config
        results = parallel_execute(
            _auto_feature_progress_call,
            ((task, task_reporter, binning_fallback) for task in iter_feature_tasks()),
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
            parallel_config=execution_config,
            task_labels=list(features),
            default_backend="threading",
            has_parallel_children=has_parallel_children,
            workload=_feature_report_workload(
                data,
                len(features),
                has_parallel_children=has_parallel_children,
                operation="自动特征分析",
                parameters=[
                    {
                        **bin_params,
                        "target": targets,
                        "overdue": overdue,
                        "dpds": dpds,
                        "margins": margins,
                        "amount": amount,
                    }
                ],
                table_copies=2 if use_amount else 1,
            ),
        )
        feature_results = []
        for done, result in enumerate(results, 1):
            feature_results.append(result)
            notify(40 + 28 * done // total, f"已完成分箱（{done}/{total}） · {result['feature']}")
    finally:
        _cleanup_auto_feature_progress(
            progress_reporter,
            progress_queue,
            progress_monitor,
            progress_manager,
            progress_stop_event,
        )

    fallback_table = pd.DataFrame([item["fallback"] for item in feature_results if item["fallback"]])
    fallback_table = named_summary(fallback_table)
    if _report_result is not None:
        _report_result.success("输入与分箱计算")
        _report_result.success("样本总体分布", sample_stats)
        _report_result.success("变量综合统计", feature_summary)
        if not fallback_table.empty:
            _report_result.success("分箱降级明细", fallback_table)
        if time_distribution is not None and "时间分布" not in _report_result.sections:
            _report_result.success("时间分布", time_distribution)
        for feature_result in feature_results:
            for label, key in (("特征分箱", "sample_table"), ("金额分箱", "amount_table")):
                if feature_result[key] is not None:
                    section = f"{label}：{feature_result['feature']}"
                    _report_result.success(section, feature_result[key])
                    if feature_result["fallback"]:
                        _report_result.sections[section].reason = feature_result["fallback"]["降级处理"]
        _report_result.ensure_publishable()
        _report_result.current_section = "报告渲染"
    notify(69, "正在写入样本分布与变量综合统计")
    writer, worksheet, save_path, owned = resolve_report_output(save, sheet, writer_params=writer_params)
    os.makedirs(output_dir, exist_ok=True)

    if image_table_gap_rows is None:
        image_table_gap_rows = 2 if getattr(writer, "system", "windows") == "windows" else 1

    section_title_values = {
        "样本总体分布情况",
        "样本时间分布情况",
        "变量综合统计",
        "分箱降级明细",
        "数值类变量相关性",
        "数值类特征 OR 评分效果评估",
    }
    section_number = 0

    def _next_section_title(title: str) -> Tuple[str, int]:
        nonlocal section_number
        section_number += 1
        return f"{section_number}、{title}", section_number

    def _title_level(row_idx: int, value: Any) -> Optional[int]:
        if not isinstance(value, str) or not value:
            return None
        if row_idx == start_row and value == "数据有效性分析报告":
            return 0
        number, separator, title = value.partition("、")
        if separator and number.isdigit() and title in section_title_values:
            return 1
        number_levels = number.split(".")
        if separator and len(number_levels) == 2 and all(level.isdigit() for level in number_levels) and title.startswith("数据字段:"):
            return 2
        return None

    def _adjust_title_merges() -> None:
        # 宽相关性矩阵和长图表区共用一张表。只扫描已写入的单元格，避免 iter_rows
        # 按全表最大宽度补出大量空白单元格，以及每个字段都重新扫描整表。
        widths = {}
        titles = []
        for (row, col), cell in worksheet._cells.items():
            if col < start_col or cell.value is None:
                continue
            widths[row] = max(widths.get(row, start_col), col)
            if col == start_col:
                level = _title_level(row, cell.value)
                if level is not None:
                    titles.append((row, level))
        existing = {}
        for span in worksheet.merged_cells.ranges:
            if span.min_row == span.max_row and span.min_col == start_col:
                existing[span.min_row] = span
            for row in range(span.min_row, span.max_row + 1):
                widths[row] = max(widths.get(row, start_col), span.max_col)

        # 逆序登记后续同级或上级标题，保持章节标题覆盖本节所有子表的宽度。
        end = max(widths, default=start_row) + 1
        boundaries = [end, end, end]
        for row, level in sorted(titles, reverse=True):
            stop = min(boundaries[: level + 1])
            boundaries[level] = row
            last_col = max((widths.get(index, start_col) for index in range(row + 1, stop)), default=start_col)
            previous = existing.get(row)
            if previous is not None:
                if previous.max_col == last_col:
                    continue
                worksheet.unmerge_cells(str(previous))
            if last_col > start_col:
                worksheet.merge_cells(start_row=row, start_column=start_col, end_row=row, end_column=last_col)

    end_row, end_col = writer.insert_value2sheet(worksheet, (start_row, start_col), value="数据有效性分析报告", style="header_middle")

    sample_start_row = end_row + 2
    sample_section_title, _ = _next_section_title("样本总体分布情况")
    if isinstance(sample_stats.columns, pd.MultiIndex):
        end_row, end_col = dataframe2excel(
            sample_stats,
            writer,
            worksheet,
            percent_cols=sample_percent_cols,
            start_row=sample_start_row,
            title=sample_section_title,
            index=True,
        )
    else:
        end_row, end_col = dataframe2excel(
            sample_stats,
            writer,
            worksheet,
            percent_cols=sample_percent_cols,
            start_row=sample_start_row,
            title=sample_section_title,
        )
    end_row += 2

    if date is not None and date in data.columns:
        distribution_data = data
        if del_grey_enabled and overdue:
            distribution_data = data.copy(deep=False)
            distribution_data[target] = target_y_map[target_label_names[0]]
        distribution_figure = distribution_plot(
            distribution_data,
            date=date,
            freq=freq,
            target=targets.single(),
            save=_figure_path(output_dir, f"sample_time_distribution{suffix}"),
            handle_missing_target=handle_missing_target,
        )
        _safe_close_plot_result(distribution_figure)
        time_title_columns_len = len(sample_stats.columns) + sample_stats.index.nlevels if isinstance(sample_stats.columns, pd.MultiIndex) else len(sample_stats.columns)
        time_section_title, _ = _next_section_title("样本时间分布情况")
        end_row, end_col = writer.insert_value2sheet(
            worksheet,
            (end_row, start_col),
            value=time_section_title,
            style="header",
            end_space=(end_row, start_col + time_title_columns_len - 1),
        )
        end_row, end_col = writer.insert_pic2sheet(
            worksheet,
            _figure_path(output_dir, f"sample_time_distribution{suffix}"),
            (end_row + 1, start_col),
            figsize=(720, 370),
        )
        table_start_row = end_row
        end_row, end_col = dataframe2excel(
            time_distribution,
            writer,
            worksheet,
            percent_cols=time_percent_cols,
            **_report_color_styles(time_percent_cols),
            condition_color=condition_color,
            start_row=table_start_row,
            index=not isinstance(time_distribution.columns, pd.MultiIndex),
        )
        end_row += 2

    feature_summary_start_row = end_row
    summary_section_title, _ = _next_section_title("变量综合统计")
    feature_summary_percent_cols = [column for column in feature_summary.columns if column in {"KS", "PSI"} or "占比" in str(column) or str(column).endswith("率")]
    feature_summary_color_cols = [column for column in ("KS", "IV", "AUC", "缺失率", "PSI") if column in feature_summary.columns]
    end_row, end_col = dataframe2excel(
        feature_summary,
        writer,
        worksheet,
        start_row=feature_summary_start_row,
        title=summary_section_title,
        percent_cols=feature_summary_percent_cols,
        color_cols=feature_summary_color_cols,
        condition_color=condition_color,
        left_cols=[0],
    )
    feature_name_col = start_col + feature_summary.columns.get_loc("特征名")
    feature_summary_rows = {str(feat): feature_summary_start_row + 2 + feature_summary.columns.nlevels + position for position, feat in enumerate(feature_summary["特征名"])}
    end_row += 2

    if not fallback_table.empty:
        fallback_title, _ = _next_section_title("分箱降级明细")
        end_row, end_col = dataframe2excel(fallback_table, writer, worksheet, start_row=end_row, title=fallback_title)
        end_row += 2

    if corr:
        notify(70, "正在绘制相关性热力图")
        corr_figure = corr_plot(
            corr_table,
            precomputed=True,
            save=_figure_path(output_dir, f"auto_report_corr_plot{suffix}"),
            annot=len(corr_table.columns) <= 10,
            fontsize=14 if len(corr_table.columns) <= 10 else 12,
        )
        _safe_close_plot_result(corr_figure)
        corr_section_title, _ = _next_section_title("数值类变量相关性")
        end_row, end_col = dataframe2excel(
            corr_table,
            writer,
            worksheet,
            color_cols=list(corr_table.columns),
            condition_color=condition_color,
            start_row=end_row,
            figures=[_figure_path(output_dir, f"auto_report_corr_plot{suffix}")],
            title=corr_section_title,
            figsize=(min(60 * len(corr_table.columns), 1080), min(55 * len(corr_table.columns), 950)),
            index=True,
            custom_cols=list(corr_table.columns),
            custom_format="0.00",
        )
        end_row += 2

    feature_section_title, feature_section_number = _next_section_title("数值类特征 OR 评分效果评估")
    end_row, end_col = writer.insert_value2sheet(
        worksheet,
        (end_row, start_col),
        value=feature_section_title,
        style="header_middle",
        align={"horizontal": "left"},
    )
    feature_detail_number = 0

    for position, feature_result in enumerate(feature_results):
        col = feature_result["feature"]
        notify(71 + 25 * position // total, f"正在写入{'图表与' if pictures else ''}分箱明细（{position + 1}/{total}） · {col}")
        fallback = feature_result["fallback"]
        plot_feature = bool(pictures) and (fallback is None or fallback["普通箱数"] > 0)
        # 计算阶段只保留聚合表，不为每个字段常驻一份完整标签/金额明细。
        # 渲染时一次恢复当前字段所需的两列；所有计算仍已在接触writer前完成。
        required_plot_columns = list(dict.fromkeys([col, target]))
        temp = data.loc[:, required_plot_columns].copy() if plot_feature else None
        if temp is not None:
            if isinstance(dropna, bool) and dropna:
                temp = temp.dropna(subset=col).reset_index(drop=True)
            elif not isinstance(dropna, bool) and isinstance(dropna, (float, int, str)):
                temp = temp[temp[col] != dropna].reset_index(drop=True)
        missing_rate = feature_result["missing_rate"]
        sample_table = feature_result["sample_table"]
        amount_table = feature_result["amount_table"]
        actual_target = feature_result["actual_target"]
        if temp is not None and overdue:
            temp[actual_target] = make_overdue_target(
                temp[overdue[0]],
                dpds[0],
                bin_params.get("del_grey", False),
                overdue_operator,
                handle_missing_target=handle_missing_target,
            )

        if sample_table is not None:
            sample_title_columns_len = len(sample_table.columns)
            amount_title_columns_len = len(amount_table.columns) if (use_amount and amount_table is not None) else 0

            if return_cols:
                if sample_table.columns.nlevels > 1 and not isinstance(merge_columns[0], tuple):
                    _merge_cols_for_title = [("分箱详情", c) for c in merge_columns]
                else:
                    _merge_cols_for_title = merge_columns
                sample_title_columns_len = len(_merge_cols_for_title + [c for c in sample_table.columns if (isinstance(c, (tuple, list)) and c[-1] in return_cols) or (not isinstance(c, (tuple, list)) and c in return_cols) or (isinstance(return_cols[0], (tuple, list)) and isinstance(c, (tuple, list)) and c in return_cols)])

                if use_amount and amount_table is not None:
                    if amount_table.columns.nlevels > 1 and not isinstance(merge_columns[0], tuple):
                        _merge_cols_amt_for_title = [("分箱详情", c) for c in merge_columns]
                    else:
                        _merge_cols_amt_for_title = merge_columns
                    amount_title_columns_len = len(_merge_cols_amt_for_title + [c for c in amount_table.columns if (isinstance(c, (tuple, list)) and c[-1] in return_cols) or (not isinstance(c, (tuple, list)) and c in return_cols) or (isinstance(return_cols[0], (tuple, list)) and isinstance(c, (tuple, list)) and c in return_cols)])

            if plot_feature:
                if "bin" in pictures:
                    if sample_table.columns.nlevels > 1:
                        level1_cols = sample_table.columns.get_level_values(0).unique().tolist()
                        primary_bin_target = targets.names()[0]
                        target_col = primary_bin_target if primary_bin_target in level1_cols else next(name for name in level1_cols if name != "分箱详情")
                        plot_table = sample_table[["分箱详情", target_col]].copy()
                        plot_table.columns = [c[-1] for c in plot_table.columns]
                    elif "逾期标签" in sample_table.columns:
                        # 长表保留全部标签，单标签图与 KS 和分布图共用首个标签。
                        plot_table = sample_table.loc[sample_table["逾期标签"].eq(targets.names()[0])].copy()
                    else:
                        plot_table = sample_table.copy()

                    if "分箱标签" in plot_table.columns:
                        plot_table.rename(columns={"分箱标签": "分箱"}, inplace=True)

                    bin_figure = bin_plot(
                        plot_table,
                        desc=f"{feature_map.get(col, col)}",
                        figsize=(10, 5),
                        save=_figure_path(output_dir, f"feature_bins_plot_{col}{suffix}"),
                    )
                    _safe_close_plot_result(bin_figure)

                has_ks = has_hist = False
                if pd.api.types.is_numeric_dtype(temp[col]):
                    if "ks" in pictures:
                        plot_source = temp[[col, actual_target]].dropna().reset_index(drop=True)
                        has_ks = len(plot_source) > 0 and plot_source[col].nunique() > 1 and plot_source[actual_target].nunique() > 1
                        if has_ks:
                            ks_figure = ks_plot(
                                plot_source[col],
                                plot_source[actual_target],
                                score_direction=score_direction.get(col, "auto") if isinstance(score_direction, dict) else score_direction,
                                figsize=(10, 5),
                                title=f"{feature_map.get(col, col)}",
                                save=_figure_path(output_dir, f"feature_ks_plot_{col}{suffix}"),
                            )
                            _safe_close_plot_result(ks_figure)
                    if "hist" in pictures:
                        plot_source = temp[[col, actual_target]].dropna().reset_index(drop=True)
                        has_hist = len(plot_source) > 0
                        if has_hist:
                            hist_figure = hist_plot(
                                plot_source[col],
                                y_true=plot_source[actual_target],
                                figsize=(10, 6),
                                desc=f"{feature_map.get(col, col)} 好客户 VS 坏客户",
                                bins=30,
                                fontsize=14,
                                labels={0: "好客户", 1: "坏客户"},
                                save=_figure_path(output_dir, f"feature_hist_plot_{col}{suffix}"),
                            )
                            _safe_close_plot_result(hist_figure)

            if use_amount and amount_table is not None:
                title_span = sample_title_columns_len + 1 + amount_title_columns_len
            else:
                title_span = sample_title_columns_len

            feature_title_row = end_row + 2
            feature_detail_number += 1
            end_row, end_col = writer.insert_value2sheet(
                worksheet,
                (feature_title_row, start_col),
                value=f"{feature_section_number}.{feature_detail_number}、数据字段: {feature_map.get(col, col)} (缺失率: {round(missing_rate * 100, 2)}%)" + (f" · 分箱降级：{fallback['降级处理']}" if fallback else ""),
                style="header",
                end_space=(feature_title_row, start_col + title_span - 1),
            )

            summary_row = feature_summary_rows.get(str(col))
            if summary_row is not None:
                writer.insert_hyperlink2sheet(
                    worksheet,
                    (summary_row, feature_name_col),
                    hyperlink=f"#'{worksheet.title}'!{writer.get_cell_space((feature_title_row, start_col))}",
                )
                writer.insert_hyperlink2sheet(
                    worksheet,
                    (feature_title_row, start_col),
                    hyperlink=f"#'{worksheet.title}'!{writer.get_cell_space((summary_row, feature_name_col))}",
                )

            if plot_feature:
                chart_row = end_row + 1
                if "bin" in pictures:
                    end_row, end_col = writer.insert_pic2sheet(
                        worksheet,
                        _figure_path(output_dir, f"feature_bins_plot_{col}{suffix}"),
                        (chart_row, start_col),
                        figsize=(600, 350),
                    )
                if has_ks or has_hist:
                    if has_ks:
                        end_row, end_col = writer.insert_pic2sheet(
                            worksheet,
                            _figure_path(output_dir, f"feature_ks_plot_{col}{suffix}"),
                            (chart_row, end_col - 1),
                            figsize=(600, 350),
                        )
                    if has_hist:
                        end_row, end_col = writer.insert_pic2sheet(
                            worksheet,
                            _figure_path(output_dir, f"feature_hist_plot_{col}{suffix}"),
                            (chart_row, end_col - 1),
                            figsize=(600, 350),
                        )

            has_amount_table = use_amount and amount_table is not None
            effective_gap_rows = max(image_table_gap_rows, 1) if has_amount_table else image_table_gap_rows
            table_start_row = end_row + effective_gap_rows
            if has_amount_table:
                writer.insert_value2sheet(
                    worksheet,
                    (table_start_row - 1, start_col),
                    value="订单口径",
                    style="header",
                    end_space=(table_start_row - 1, start_col + sample_title_columns_len - 1),
                    align={"horizontal": "left"},
                )
            if return_cols:
                if sample_table.columns.nlevels > 1 and not isinstance(merge_columns[0], tuple):
                    sample_merge_cols = [("分箱详情", c) for c in merge_columns]
                else:
                    sample_merge_cols = merge_columns
                end_row, end_col = dataframe2excel(
                    sample_table[sample_merge_cols + [c for c in sample_table.columns if (isinstance(c, (tuple, list)) and c[-1] in return_cols) or (not isinstance(c, (tuple, list)) and c in return_cols) or (isinstance(return_cols[0], (tuple, list)) and isinstance(c, (tuple, list)) and c in return_cols)]],
                    writer,
                    worksheet,
                    percent_cols=[
                        "样本占比",
                        "好样本占比",
                        "坏样本占比",
                        "坏样本率",
                        "LIFT值",
                        "坏账改善",
                        "累积LIFT值",
                        "累积坏账改善",
                    ],
                    **_report_color_styles(["样本占比", "坏样本率", "LIFT值", "坏账改善", "累积坏账改善"]),
                    condition_color=condition_color,
                    merge_column=["指标名称", "指标含义"],
                    merge=True,
                    fill=True,
                    start_row=table_start_row,
                )
            else:
                end_row, end_col = dataframe2excel(
                    sample_table,
                    writer,
                    worksheet,
                    percent_cols=[
                        "样本占比",
                        "好样本占比",
                        "坏样本占比",
                        "坏样本率",
                        "LIFT值",
                        "坏账改善",
                        "累积LIFT值",
                        "累积坏账改善",
                    ],
                    **_report_color_styles(["样本占比", "坏样本率", "LIFT值", "坏账改善", "累积坏账改善"]),
                    condition_color=condition_color,
                    merge_column=["指标名称", "指标含义"],
                    merge=True,
                    fill=True,
                    start_row=table_start_row,
                )

            if has_amount_table:
                amount_start_col = end_col + 1
                writer.insert_value2sheet(
                    worksheet,
                    (table_start_row - 1, amount_start_col),
                    value="金额口径",
                    style="header",
                    end_space=(table_start_row - 1, amount_start_col + amount_title_columns_len - 1),
                    align={"horizontal": "left"},
                )
                if return_cols:
                    if amount_table.columns.nlevels > 1 and not isinstance(merge_columns[0], tuple):
                        amount_merge_cols = [("分箱详情", c) for c in merge_columns]
                    else:
                        amount_merge_cols = merge_columns
                    dataframe2excel(
                        amount_table[amount_merge_cols + [c for c in amount_table.columns if (isinstance(c, (tuple, list)) and c[-1] in return_cols) or (not isinstance(c, (tuple, list)) and c in return_cols) or (isinstance(return_cols[0], (tuple, list)) and isinstance(c, (tuple, list)) and c in return_cols)]],
                        writer,
                        worksheet,
                        percent_cols=[
                            "样本占比",
                            "好样本占比",
                            "坏样本占比",
                            "坏样本率",
                            "LIFT值",
                            "坏账改善",
                            "累积LIFT值",
                            "累积坏账改善",
                        ],
                        **_report_color_styles(["样本占比", "坏样本率", "LIFT值", "坏账改善", "累积坏账改善"]),
                        condition_color=condition_color,
                        merge_column=["指标名称", "指标含义"],
                        merge=True,
                        fill=True,
                        start_row=table_start_row,
                        start_col=amount_start_col,
                    )
                else:
                    dataframe2excel(
                        amount_table,
                        writer,
                        worksheet,
                        percent_cols=[
                            "样本占比",
                            "好样本占比",
                            "坏样本占比",
                            "坏样本率",
                            "LIFT值",
                            "坏账改善",
                            "累积LIFT值",
                            "累积坏账改善",
                        ],
                        **_report_color_styles(["样本占比", "坏样本率", "LIFT值", "坏账改善", "累积坏账改善"]),
                        condition_color=condition_color,
                        merge_column=["指标名称", "指标含义"],
                        merge=True,
                        fill=True,
                        start_row=table_start_row,
                        start_col=amount_start_col,
                    )

    notify(96, "正在整理报告目录和表格格式")
    _adjust_title_merges()

    if _report_result is not None:
        _report_result.success("报告渲染")
        _report_result.ensure_publishable()
    if save_path is not None:
        notify(98, "正在保存 Excel 工作簿")
        if _report_result is not None:
            _report_result.current_section = "工作簿发布"
        save_report_workbook(writer, save_path, close=owned)
        if _report_result is not None:
            _report_result.artifacts.append({"类型": "Excel", "路径": save_path, "完整": _report_result.complete})
    elif owned:
        writer.workbook.close()
    else:
        preserve_report_images(writer)

    return end_row, end_col
