"""数据预览的单列摘要与按类型聚合的全量分布，不使用预览分页样本。"""

import numpy as np
import pandas as pd

from hscredit.core.binning import QuantileBinning
from hscredit.core.binning._contracts import MISSING_BIN, SPECIAL_BIN

from .exploration_binning import BIN_METRICS
from .explore_time import _utc_dates
from .storage import records
from .strategy_bins import fixed_bin_statistics


def histogram_interval(left, right):
    """以可还原边界的十进制文本展示直方图区间。"""
    return f"{np.format_float_positional(left, trim='-')} ~ {np.format_float_positional(right, trim='-')}"


def _profile_bins(series, kind, primary, periods, categories):
    """所有标签共用全列的分箱边界，不因某个标签剔除部分样本而改变。"""
    if kind == "numeric":
        values = series.astype(float)
        invalid = values.notna() & ~np.isfinite(values)
        values = values.mask(invalid)
        # 等频切点只依赖字段分布。直接复用切点与落箱逻辑，单类子集也可计算。
        binner = QuantileBinning(min_n_bins=1, max_n_bins=10, n_jobs=1)
        cuts = binner._fit_numerical(values, primary)
        codes = binner._apply_bins(values, cuts)
        codes[invalid.to_numpy()] = SPECIAL_BIN
        bounds = ["-inf", *(np.format_float_positional(x, trim="-") for x in cuts), "+inf"]
        names = [f"[{left}, {right})" for left, right in zip(bounds, bounds[1:])]
    elif kind == "date":
        codes, unique = pd.factorize(periods, sort=True)
        names = [str(period) for period in unique]
        codes[periods.isna() & series.notna()] = SPECIAL_BIN
    elif kind == "boolean":
        names = ["真", "假"]
        codes = np.where(series.fillna(False), 0, 1)
    else:
        # 通过位置而非展示文本区分真实类别和“其余类别”“缺失值”等保留箱。
        codes = categories.get_indexer(series.astype("string"))
        codes[codes < 0] = len(categories)
        reserved = {"合计", "缺失值", "其余类别（合计）", "无效值", "空字符串"}
        names = [f"「{name}」" if name in reserved else name or "空字符串" for name in categories]
        names.append("其余类别（合计）")
    codes[series.isna().to_numpy()] = MISSING_BIN
    lookup = {**dict(enumerate(names)), MISSING_BIN: "缺失值", SPECIAL_BIN: "无效值"}
    present = set(np.unique(codes))
    # 汇总器将“合计”等文本视作保留字，统计完成后再回填原始类别名称。
    layout = pd.DataFrame({"分箱": [code for code in lookup if code in present]})
    layout["分箱标签"] = layout["分箱"].astype(str)
    return codes, layout, lookup


def _target_table(codes, layout, lookup, name, target):
    """按各标签独立的有效样本计算逐箱风险，总坏率用全体有效样本重算。"""
    valid = target.notna().to_numpy()
    if not valid.any():
        return {"name": name, "rows": [], "total": {"样本总数": 0, "好样本数": 0, "坏样本数": 0, "坏样本率": None}}
    stats = fixed_bin_statistics(codes, layout, None, valid, target[valid].to_numpy(dtype=int), amount=None, margins=True)
    rows = [{"分箱标签": lookup[row["分箱"]], **{key: row[key] for key in BIN_METRICS}} for row in stats[:-1]]
    return {"name": name, "rows": rows, "total": {key: stats[-1][key] for key in ("样本总数", "样本占比", "好样本数", "坏样本数", "坏样本率")}}


def column_profile(data, column, kind=None, *, labels=None, primary=0):
    """保留全列基础分布，并为绑定的各目标提供可切换的分箱统计。"""
    series = data[column]
    summary = records(data[[column]].summary(n_jobs=1, show_progress=False))[0]
    missing = int(series.isna().sum())
    invalid = 0
    periods = categories = None
    if pd.api.types.is_bool_dtype(series):
        kind = "boolean"
        points = [{"label": label, "count": int(series.eq(value).sum())} for value, label in [(True, "真"), (False, "假")]]
        points.append({"label": "缺失", "count": missing})
        note = "真、假及缺失值占全部样本的比例。"
    elif kind == "date" or pd.api.types.is_datetime64_any_dtype(series):
        kind = "date"
        dates = _utc_dates(series)
        invalid = int((dates.isna() & series.notna()).sum())
        valid = dates.dropna()
        points = []
        freq, unit = "D", "日"
        if not valid.empty:
            span = (valid.max() - valid.min()).total_seconds() / 86400
            freq, unit = ("h", "小时") if span <= 2 else ("D", "日") if span <= 120 else ("M", "月") if span <= 365 * 6 else ("Y", "年")
        periods = dates.dt.to_period(freq)
        if not valid.empty:
            counts = periods.value_counts().sort_index()
            counts = counts.reindex(pd.period_range(counts.index[0], counts.index[-1], freq=freq), fill_value=0)
            points = [{"label": str(period), "count": int(count)} for period, count in counts.items()]
        note = f"按{unit}统计样本量，空档补零；缺失与无效时间不参与分布。带时区时间统一为 UTC。"
    elif pd.api.types.is_numeric_dtype(series):
        kind = "numeric"
        values = series.dropna().astype(float)
        invalid = int((~np.isfinite(values)).sum())
        values = values[np.isfinite(values)]
        points = []
        if not values.empty:
            hist, edges = np.histogram(values, bins=min(20, values.nunique()))
            points = [{"label": histogram_interval(left, right), "count": int(count), "lower": float(left), "upper": float(right)} for left, right, count in zip(edges[:-1], edges[1:], hist)]
        note = "数值直方图，最多 20 个等宽区间；缺失与无穷值不参与分布，最右区间包含右端点。"
    else:
        kind = "category"
        counts = series.dropna().astype(str).value_counts()
        top = counts.head(12)
        categories = top.index
        points = [{"label": str(value), "count": int(count)} for value, count in top.items()]
        if len(counts) > len(top):
            points.append({"label": "其余类别（合计）", "count": int(counts.iloc[len(top) :].sum())})
        if missing:
            points.append({"label": "缺失值（合计）", "count": missing})
        note = "展示频数最高的 12 类，其余类别合并；缺失值单独计数。"
    result = {"column": column, "kind": kind, "dtype": str(series.dtype), "rows": len(series), "missing": missing, "invalid": invalid, "summary": summary, "distribution": points, "note": note}
    if labels:
        bins = _profile_bins(series, kind, list(labels.values())[primary], periods, categories)
        result["target_index"] = primary
        result["binning"] = [_target_table(*bins, name, target) for name, target in labels.items()]
    return result
