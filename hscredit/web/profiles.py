"""数据预览的单列摘要与按类型聚合的全量分布，不使用预览分页样本。"""

import numpy as np
import pandas as pd

from hscredit.core.binning import KMeansBinning, OptimalBinning, QuantileBinning, UniformBinning
from hscredit.core.binning._contracts import MISSING_BIN, SPECIAL_BIN

from .exploration_binning import BIN_METRICS
from .explore_time import _utc_dates
from .form_catalog import METHOD_NAMES
from .storage import records
from .strategy_bins import fixed_bin_statistics

_NUMERIC_METHODS = ("quantile", "uniform", "kmeans", "tree", "cart", "chi", "best_ks", "best_iv", "mdlp", "monotonic", "best_lift")
_PERIODS = {"hour": "h", "day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}
_OPTIONS = {
    "numeric": (10, {key: METHOD_NAMES[key] for key in _NUMERIC_METHODS}),
    "category": (12, {"top": "高频类别", "frequency": "按出现频次分组"}),
    "date": (100, {"auto": "自动粒度", "hour": "按小时", "day": "按日", "week": "按周", "month": "按月", "quarter": "按季度", "year": "按年"}),
    "boolean": (2, {"boolean": "真 / 假"}),
}


def _bin_options(kind, method, max_n_bins):
    default_count, choices = _OPTIONS[kind]
    method = next(iter(choices)) if method is None else method.strip().lower()
    if method not in choices:
        raise ValueError("当前字段不支持此分箱方法，可选：" + "、".join(choices.values()))
    if max_n_bins is not None and (type(max_n_bins) is not int or not 2 <= max_n_bins <= 100):
        raise ValueError("分箱数必须是 2 到 100 之间的整数")
    fixed = {"auto", "boolean"}
    count = default_count if kind == "boolean" or max_n_bins is None else max_n_bins
    methods = [{"value": key, "label": label, "canSetCount": key not in fixed} for key, label in choices.items()]
    return {"method": method, "max_n_bins": count, "methods": methods, "canSetCount": method not in fixed, "min": 2, "max": 100}


def histogram_interval(left, right):
    """以可还原边界的十进制文本展示直方图区间。"""
    return f"{np.format_float_positional(left, trim='-')} ~ {np.format_float_positional(right, trim='-')}"


def _numeric_bins(values, primary, method, count):
    """无监督方法用全列，监督方法只拟合有效主标签，再按同一切点给全列落箱。"""
    params = dict(max_n_bins=count, min_n_bins=1, n_jobs=1)
    if method == "quantile":
        binner = QuantileBinning(**params)
        cuts = binner._fit_numerical(values, primary)
    elif method == "uniform":
        # 使用全列有限值的极值。即使主标签全部缺失，也不需要虚构标签来拟合。
        binner = UniformBinning(**params)
        cuts, _ = binner._uniform_splits(values.min(), values.max()) if values.notna().any() else (np.array([]), 1)
    elif method == "kmeans":
        # 悬浮预览限定聚类迭代次数，固定种子保证重新打开时切点一致。
        binner = KMeansBinning(**params, n_init=1, max_iter=15, random_state=42)
        cuts = binner._fit_numerical(values, primary)
    else:
        valid = values.notna() & primary.notna()
        target = primary.loc[valid].astype(int)
        if target.nunique() != 2:
            raise ValueError("当前字段有值的主标签样本必须同时包含好坏样本，请改用等频或等距分箱")
        feature = values.loc[valid]
        if feature.min() == feature.max():
            cuts = np.array([])
            binner = QuantileBinning(**params)
        else:
            binner = OptimalBinning(method=method, max_n_bins=count, min_n_bins=2, n_jobs=1, random_state=42)
            binner.fit(feature.to_frame("x"), target)
            cuts = binner.splits_["x"]
    cuts = np.unique(np.asarray(cuts, dtype=float))
    if not np.isfinite(cuts).all():
        raise ValueError("数值范围过大，请先缩放该字段")
    codes = binner._get_feature_bins("x", values, cuts)
    bounds = ["-inf", *(np.format_float_positional(x, trim="-") for x in cuts), "+inf"]
    return codes, [f"[{left}, {right})" for left, right in zip(bounds, bounds[1:])]


def _ordered_bins(values, count=None, suffix=""):
    """按有观测的时间或频次顺序合并相邻组，不展开稀疏时间轴或长尾类别名。"""
    codes, unique = pd.factorize(values, sort=True)
    if count is None or len(unique) <= count:
        return codes, [str(value) + suffix for value in unique]
    boundaries = np.linspace(0, len(unique), count + 1, dtype=int)
    names = []
    for start, end in zip(boundaries, boundaries[1:]):
        label = str(unique[start]) if end == start + 1 else f"{unique[start]} ~ {unique[end - 1]}"
        names.append(label + suffix)
    return np.searchsorted(boundaries[1:-1], codes, side="right"), names


def _profile_bins(series, kind, primary, dates, periods, counts, options):
    """所有标签共用一次计算的分箱边界，不因切换标签而变化。"""
    method, count = options["method"], options["max_n_bins"]
    if kind == "numeric":
        values = series.astype(float)
        invalid = values.notna() & ~np.isfinite(values)
        values = values.mask(invalid)
        try:
            codes, names = _numeric_bins(values, primary, method, count)
        except (ValueError, TypeError, ArithmeticError) as exc:
            raise ValueError(f"{METHOD_NAMES[method].removesuffix('分箱')}分箱失败：{exc}") from exc
        codes[invalid.to_numpy()] = SPECIAL_BIN
    elif kind == "date":
        if method == "auto":
            codes, names = _ordered_bins(periods)
        else:
            codes, names = _ordered_bins(dates.dt.to_period(_PERIODS[method]), count)
        codes[(dates.isna() & series.notna()).to_numpy()] = SPECIAL_BIN
    elif kind == "boolean":
        names = ["真", "假"]
        codes = np.where(series.fillna(False), 0, 1)
    elif method == "frequency":
        frequency = series.astype("string").map(counts).astype("Int64")
        codes, names = _ordered_bins(frequency, count, " 次")
    else:
        categories = counts.head(count).index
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


def column_profile(data, column, kind=None, *, labels=None, primary=0, method=None, max_n_bins=None):
    """保留全列基础分布，并为绑定的各目标提供可切换的分箱统计。"""
    series = data[column]
    summary = records(data[[column]].summary(n_jobs=1, show_progress=False))[0]
    missing = int(series.isna().sum())
    invalid = 0
    dates = periods = counts = None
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
        freq, unit, gaps = "D", "日", "空档补零"
        if not valid.empty:
            span = (valid.max().timestamp() - valid.min().timestamp()) / 86400
            freq, unit = ("h", "小时") if span <= 2 else ("D", "日") if span <= 120 else ("M", "月") if span <= 365 * 6 else ("Y", "年")
        periods = dates.dt.to_period(freq)
        if not valid.empty:
            counts = periods.value_counts().sort_index()
            if counts.index[-1].ordinal - counts.index[0].ordinal < 10_000:
                counts = counts.reindex(pd.period_range(counts.index[0], counts.index[-1], freq=freq), fill_value=0)
            else:
                gaps = "跨度超过 10000 期，仅展示有样本的期间"
            points = [{"label": str(period), "count": int(count)} for period, count in counts.items()]
        note = f"按{unit}统计样本量，{gaps}；缺失与无效时间不参与分布。带时区时间统一为 UTC。"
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
        points = [{"label": str(value), "count": int(count)} for value, count in top.items()]
        if len(counts) > len(top):
            points.append({"label": "其余类别（合计）", "count": int(counts.iloc[len(top) :].sum())})
        if missing:
            points.append({"label": "缺失值（合计）", "count": missing})
        note = "展示频数最高的 12 类，其余类别合并；缺失值单独计数。"
    result = {"column": column, "kind": kind, "dtype": str(series.dtype), "rows": len(series), "missing": missing, "invalid": invalid, "summary": summary, "distribution": points, "note": note}
    if labels:
        options = _bin_options(kind, method, max_n_bins)
        bins = _profile_bins(series, kind, list(labels.values())[primary], dates, periods, counts, options)
        result["bin_options"] = options
        result["target_index"] = primary
        result["binning"] = [_target_table(*bins, name, target) for name, target in labels.items()]
    return result
