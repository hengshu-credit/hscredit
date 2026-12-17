"""数据探索中的分箱趋势、多标签分箱和二维分箱统计。"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from hscredit.core.binning import OptimalBinning, OptimalBinning2D

from .storage import records
from .targets import iter_labels


_TARGET_COLUMN = "__hscredit_explore_target__"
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
    method = summary.get("method", "quantile")
    max_n_bins = int(summary.get("max_n_bins", 5) or 5)
    min_bin_size = summary.get("min_bin_size", 0.02)
    trend_options = {key: trend[key] for key in _TREND_OPTIONS if key in trend}
    pair.setdefault("method", method)
    pair.setdefault("max_n_bins", max_n_bins)
    pair.setdefault("min_bin_size", min_bin_size)
    # 交互预览已经由任务队列或请求线程调用，不再嵌套开启并行 worker。
    pair["n_jobs"] = 1
    return method, max_n_bins, min_bin_size, trend_options, pair


def _trend_stats(
    data: pd.DataFrame,
    feature: str,
    target: pd.Series,
    *,
    group: Optional[str],
    date: Optional[str],
    freq: str,
    method: str,
    max_n_bins: int,
    min_bin_size: float,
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
        "method": method,
        "max_n_bins": max_n_bins,
        "min_bin_size": min_bin_size,
        "n_jobs": 1,
        **trend_options,
    }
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
    method: str,
    max_n_bins: int,
    min_bin_size: float,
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
                binner = OptimalBinning(
                    method=method,
                    max_n_bins=max_n_bins,
                    min_bin_size=min_bin_size,
                    n_jobs=1,
                    verbose=False,
                )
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
            binner.fit(data.loc[valid, features], y=target.loc[valid], features=features)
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
    method, max_n_bins, min_bin_size, trend_options, pair_options = _options(library_params, summary)
    labels = _label_items(label_source if label_source is not None else data, label_config)
    if label_source is not None:
        labels = [(name, values.reindex(data.index)) for name, values in labels]
    if only_label:
        labels = [item for item in labels if item[0] == only_label]

    trend = {"date": date, "group": trend_group, "freq": effective_freq, "items": []}
    if labels and (date or trend_group):
        for feature in features:
            labels_for_feature = []
            for label_name, target in labels:
                panels, error = _trend_stats(
                    data,
                    feature,
                    target,
                    group=trend_group,
                    date=date,
                    freq=effective_freq,
                    method=method,
                    max_n_bins=max_n_bins,
                    min_bin_size=min_bin_size,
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
            method=method,
            max_n_bins=max_n_bins,
            min_bin_size=min_bin_size,
        )

    two_d = _two_dimensional_tables(data, features, labels, pair_options) if len(features) == 2 else []
    return {"trend": trend, "multi_label": multi_label, "two_d": two_d}

