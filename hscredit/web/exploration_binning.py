"""数据探索中的分箱趋势、多标签分箱和二维分箱统计。"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from hscredit.core.binning import OptimalBinning, OptimalBinning2D
from hscredit.core.eda._feature_summary import _binning_config_for_feature

from .storage import records
from .targets import iter_labels

_TARGET_COLUMN = "__hscredit_explore_target__"
BIN_METRICS = ["样本总数", "样本占比", "好样本数", "坏样本数", "坏样本率", "LIFT值", "分档WOE值", "分档IV值", "分档KS值"]
_TREND_OPTIONS = {
    "shared_bins",
    "sort_by",
    "sort_order",
    "max_groups",
    "show_overall",
}


def _json_number(value):
    """把 numpy 标量和非有限值转换成可传给浏览器的值。"""
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def _rows(frame: pd.DataFrame) -> List[Dict[str, Any]]:
    """将分箱表转换为稳定的 JSON 行。"""
    if frame.empty:
        return []
    value = frame.copy()
    for column in value.columns:
        if pd.api.types.is_numeric_dtype(value[column]):
            value[column] = value[column].map(_json_number)
    return records(value)


def _label_items(data: pd.DataFrame, config: Dict[str, Any]) -> List[tuple[str, pd.Series]]:
    """按页面目标配置生成标签向量。"""
    return [(str(name), values) for name, values in iter_labels(data, config)]


def _options(library_params: Optional[Dict[str, Dict[str, Any]]], summary: Dict[str, Any]):
    """解析探索页面共用的一维和二维分箱参数。"""
    library_params = library_params or {}
    trend = dict(library_params.get("trend_plot", {}))
    pair = dict(library_params.get("pair_binning", {}))
    # 与 DataFrame.summary 一致。显式顶层选项优先于嵌套分箱参数。
    bins = {"method": "quantile", "max_n_bins": 10, "min_bin_size": 0.01, "random_state": 42, **(summary.get("bin_params") or {})}
    bins.update({key: summary[key] for key in ("method", "max_n_bins", "min_bin_size", "random_state") if key in summary})
    trend_options = {key: trend[key] for key in _TREND_OPTIONS if key in trend}
    for key in ("method", "max_n_bins", "min_bin_size", "random_state"):
        pair.setdefault(key, bins[key])
    # 交互预览已经由任务队列或请求线程调用，不再嵌套开启并行 worker。
    pair["n_jobs"] = 1
    bins["n_jobs"] = 1
    return bins, trend_options, pair


def _trend_stats(
    data: pd.DataFrame,
    feature: str,
    target: pd.Series,
    *,
    group: Optional[str],
    date: Optional[str],
    freq: str,
    bin_options: Dict[str, Any],
    trend_options: Dict[str, Any],
):
    """调用核心趋势统计准备器并只返回浏览器需要的面板数据。"""
    from hscredit.core.viz.binning_plots import _prepare_bin_trend_panels

    if feature not in data:
        return None, "请选择数据集中存在的分析字段"
    columns = [feature]
    if group:
        columns.append(group)
    if date:
        columns.append(date)
    if trend_options.get("sort_by"):
        columns.append(trend_options["sort_by"])
    columns = list(dict.fromkeys(columns))
    missing = [column for column in columns if column not in data]
    if missing:
        return None, "趋势配置缺少字段：" + "、".join(missing)
    frame = data.loc[:, columns].copy()
    frame[_TARGET_COLUMN] = target.reindex(frame.index)
    options = {
        "group": group,
        "date": date,
        "freq": freq,
        **_binning_config_for_feature(bin_options, feature),
        **trend_options,
    }
    options.pop("verbose", None)  # 趋势图统计器内部已固定 verbose=False。
    try:
        prepared = _prepare_bin_trend_panels(frame, feature, _TARGET_COLUMN, **options)
    except (TypeError, ValueError, KeyError) as exc:
        return None, str(exc)
    panels = []
    for name, stats in prepared["panel_stats"]:
        panels.append({"name": str(name), "rows": _rows(stats)})
    return panels, None


def _one_dimensional_tables(
    data: pd.DataFrame,
    features: Iterable[str],
    labels: List[tuple[str, pd.Series]],
    *,
    bin_options: Dict[str, Any],
):
    """生成每个字段和每个标签的一维分箱表。"""
    result = []
    for feature in features:
        item = {"feature": feature, "labels": []}
        for label_name, target in labels:
            frame = data[[feature]].copy()
            frame[_TARGET_COLUMN] = target.reindex(frame.index)
            try:
                valid = frame[_TARGET_COLUMN].notna()
                binner = OptimalBinning(**_binning_config_for_feature(bin_options, feature))
                binner.fit(frame.loc[valid, [feature]], frame.loc[valid, _TARGET_COLUMN])
                table = binner.get_bin_table(feature)
                item["labels"].append({"name": label_name, "rows": _rows(table)})
            except (TypeError, ValueError, KeyError) as exc:
                item["labels"].append({"name": label_name, "rows": [], "error": str(exc)})
        result.append(item)
    return result


def _matrix(table: pd.DataFrame, x_bins: List[int], y_bins: List[int], column: str):
    """按二维预分箱编号构造热力图矩阵。"""
    values = np.full((len(y_bins), len(x_bins)), np.nan)
    if column not in table:
        return values.tolist()
    x_index = {value: index for index, value in enumerate(x_bins)}
    y_index = {value: index for index, value in enumerate(y_bins)}
    for _, row in table.iterrows():
        x_value, y_value = row.get("特征2分箱"), row.get("特征1分箱")
        if x_value in x_index and y_value in y_index:
            value = row.get(column)
            values[y_index[y_value], x_index[x_value]] = _json_number(value)
    return values.tolist()


def pair_distributions(binner, frame, target):
    """沿用二维模型拟合的轴切点，同时在同一批有效标签行上统计原始取值分布。"""
    from .analysis import explore_charts

    panels = []
    for feature, table in binner.get_marginal_stats().items():
        # 特殊值命中任一轴时二维表会把整行合并，不能由网格反推另一轴的真实分布。
        columns = ["分箱", "分箱标签", *BIN_METRICS]
        rows = records(table[[key for key in columns if key in table]])
        for row in rows:
            if row["分箱"] in (-1, -2, -3):
                row["分箱标签"] = {-1: "缺失值", -2: "特殊值", -3: "未分配"}[row["分箱"]]
        series = frame[feature]
        if pd.api.types.is_bool_dtype(series):
            series = series.astype("string")
        kind = "numeric" if pd.api.types.is_numeric_dtype(series) else "category"
        raw = explore_charts(series.to_frame(), feature, feature_kind=kind, outcomes=target)
        panels.append({"feature": feature, "rows": rows, "unique": int(series.nunique()), **{key: raw[key] for key in ("kind", "valid", "missing", "invalid", "distribution")}})
    return panels


def _two_dimensional_tables(
    data: pd.DataFrame,
    features: List[str],
    labels: List[tuple[str, pd.Series]],
    pair_options: Dict[str, Any],
):
    """生成二维分箱表、坏样本率矩阵和样本数矩阵。"""
    if len(features) != 2 or not labels:
        return []
    result = []
    for label_name, target in labels:
        try:
            valid = target.notna()
            binner = OptimalBinning2D(**pair_options)
            sample, outcomes = data.loc[valid, features], target.loc[valid]
            binner.fit(sample, y=outcomes, features=features)
            table = binner.cross_table_.copy()
            x_values = sorted(table["特征2分箱"].dropna().astype(int).unique().tolist())
            y_values = sorted(table["特征1分箱"].dropna().astype(int).unique().tolist())
            x_labels = []
            y_labels = []
            for value in x_values:
                row = table.loc[table["特征2分箱"] == value, "特征2标签"]
                x_labels.append(str(row.iloc[0]) if len(row) else str(value))
            for value in y_values:
                row = table.loc[table["特征1分箱"] == value, "特征1标签"]
                y_labels.append(str(row.iloc[0]) if len(row) else str(value))
            result.append(
                {
                    "features": features,
                    "name": label_name,
                    "x_labels": x_labels,
                    "y_labels": y_labels,
                    "rows": _rows(table),
                    "merged_rows": _rows(binner.get_bin_table()),
                    "marginals": pair_distributions(binner, sample, outcomes),
                    "metrics": {
                        "bad_rate": _matrix(table, x_values, y_values, "坏样本率"),
                        "sample_count": _matrix(table, x_values, y_values, "样本总数"),
                        "lift": _matrix(table, x_values, y_values, "LIFT值"),
                    },
                    "stats": {
                        "iv": _json_number(getattr(binner, "iv_2d_", None)),
                        "n_bins": int(getattr(binner, "n_bins_2d_", 0)),
                    },
                }
            )
        except (TypeError, ValueError, KeyError) as exc:
            result.append({"features": features, "name": label_name, "x_labels": [], "y_labels": [], "rows": [], "metrics": {}, "error": str(exc)})
    return result


def build_exploration_binning(
    data: pd.DataFrame,
    features: List[str],
    label_config: Dict[str, Any],
    *,
    group: Optional[str] = None,
    group_labels: Optional[pd.Series] = None,
    freq: str = "M",
    library_params: Optional[Dict[str, Dict[str, Any]]] = None,
    only_label: Optional[str] = None,
    label_source: Optional[pd.DataFrame] = None,
):
    """构建探索页面需要的趋势、标签和二维分箱 JSON。"""
    summary = dict((library_params or {}).get("summary", {}))
    date = summary.get("date") or None
    configured_group = summary.get("group") or None
    trend_group = group or configured_group
    effective_freq = summary.get("freq") or freq
    bin_options, trend_options, pair_options = _options(library_params, summary)
    labels = _label_items(label_source if label_source is not None else data, label_config)
    if label_source is not None:
        labels = [(name, values.reindex(data.index)) for name, values in labels]
    if only_label:
        labels = [item for item in labels if item[0] == only_label]

    # 趋势与交叉图共用时间分组。保留原始列供目标标签、排序和独立的日期维度使用。
    trend_data, dimension = data, trend_group
    if labels and group_labels is not None:
        if date == group:
            date = None
        dimension = "__hscredit_time_group__"
        while dimension in data:
            dimension += "_"
        trend_data = data.copy(deep=False)
        trend_data[dimension] = group_labels.reindex(data.index)
    trend = {"date": date, "group": trend_group, "freq": effective_freq, "items": []}
    if labels and (date or trend_group):
        for feature in features:
            labels_for_feature = []
            for label_name, target in labels:
                panels, error = _trend_stats(
                    trend_data,
                    feature,
                    target,
                    group=dimension,
                    date=date,
                    freq=effective_freq,
                    bin_options=bin_options,
                    trend_options=trend_options,
                )
                labels_for_feature.append({"name": label_name, "panels": panels or [], **({"error": error} if error else {})})
            trend["items"].append({"feature": feature, "labels": labels_for_feature})

    multi_label = {"items": []}
    if len(labels) > 1:
        multi_label["items"] = _one_dimensional_tables(
            data,
            features,
            labels,
            bin_options=bin_options,
        )

    two_d = _two_dimensional_tables(data, features, labels, pair_options) if len(features) == 2 else []
    return {"trend": trend, "multi_label": multi_label, "two_d": two_d}
