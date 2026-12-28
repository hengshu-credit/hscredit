"""数据探索的时间频率校验与全量样本重采样，保留空档及无效值口径。"""

import re

import pandas as pd

from hscredit.utils.dates import date_groups, normalize_freq

MAX_TIME_GROUPS = 100


def exploration_offset(freq):
    """兼容月／季度／年的新旧别名，其余交由 pandas 解析。"""
    if not isinstance(freq, str) or not 1 <= len(freq.strip()) <= 32:
        raise ValueError("时间汇总频率需要为 1 到 32 个字符")
    try:
        # Q / QE 使用自然年；直接构造 QuarterEnd() 默认按 3 月结束的财年编号。
        return normalize_freq(freq)
    except ValueError as exc:
        raise ValueError("时间汇总频率无效，请填写 D、W、M、Q、Y 或 2W、MS、15D 等正向频率") from exc


def _utc_dates(series):
    # pandas 2 支持混合日期格式；旧版逐值解析已接受这些格式。
    options = {"format": "mixed"} if int(pd.__version__.split(".")[0]) >= 2 else {}
    return pd.to_datetime(series, errors="coerce", utc=True, **options).dt.tz_convert(None)


def time_group_labels(data, group, rule, kinds=None):
    """在筛选目标样本前固定时间边界，返回与原始行对齐的标签。未配置时保留原值分组。"""
    if rule is None:
        return None
    if not group or group not in data or (kinds is not None and kinds.get(group) != "date"):
        raise ValueError("时间分组频率或格式只能用于日期时间字段")
    rule = rule.strip()
    series = data[group]
    dates = _utc_dates(series)
    if "%" in rule:
        # 仅允许跨平台一致的数字日期指令，拒绝无效指令和控制字符。
        if not re.fullmatch(r"(?:%[YymdHMSfjwUW]|[- /:._年月日时分秒周第])+", rule):
            raise ValueError("时间分组格式无效，请使用 %Y-%m、%Y年%m月、%m月 或 %H时 等格式")
        values = dates.dt.strftime(rule)
    else:
        values = date_groups(dates, exploration_offset(rule))
    labels = values.astype("string").mask(dates.isna() & series.notna(), "（无效日期）").fillna("（标签缺失）")
    if labels.nunique() > MAX_TIME_GROUPS:
        raise ValueError(f"时间分组最多支持 {MAX_TIME_GROUPS} 组（含缺失和无效日期），请选择更粗的频率或调整时间格式")
    return labels


def time_distribution(series, freq="M", outcomes=None):
    """按 resample 的边界统计样本数，限制时间段数量以免细粒度导致过量分配。"""
    offset = exploration_offset(freq)
    dates = _utc_dates(series)
    valid = dates.dropna()
    missing = int(series.isna().sum())
    invalid = int(dates.isna().sum()) - missing
    points = []
    if not valid.empty:
        first, last = valid.min(), valid.max()
        try:
            if isinstance(offset, pd.offsets.Tick):
                if (last - first).value // offset.nanos > 9999:
                    raise ValueError("当前频率会产生超过 10000 个时间段，请选择更粗的汇总频率")
            else:
                cursor = offset.rollback(first)
                for _ in range(10001):
                    if cursor > last:
                        break
                    cursor += offset
                else:
                    raise ValueError("当前频率会产生超过 10000 个时间段，请选择更粗的汇总频率")
            counts = pd.Series(1, index=pd.DatetimeIndex(valid)).resample(offset).size()
        except (OverflowError, pd.errors.OutOfBoundsDatetime) as exc:
            raise ValueError("当前时间范围或汇总频率超出可计算范围，请调整频率") from exc
        if len(counts) > 10000:
            raise ValueError("当前频率会产生超过 10000 个时间段，请选择更粗的汇总频率")
        if outcomes is not None:
            bad_counts = pd.Series(outcomes.loc[valid.index].to_numpy(dtype=float), index=pd.DatetimeIndex(valid)).resample(offset).sum()
        for stamp, count in counts.items():
            if isinstance(offset, (pd.offsets.MonthEnd, pd.offsets.MonthBegin)):
                label = stamp.strftime("%Y-%m")
            elif isinstance(offset, (pd.offsets.YearEnd, pd.offsets.YearBegin)):
                label = str(stamp.year)
            else:
                label = stamp.isoformat(sep=" ") if isinstance(offset, pd.offsets.Tick) and offset.nanos < pd.Timedelta(days=1).value else stamp.strftime("%Y-%m-%d")
            points.append({"区间": label, "样本数": int(count)})
            if outcomes is not None:
                points[-1]["坏样本"] = int(bad_counts.loc[stamp])
    return {"distribution": points, "valid": len(valid), "missing": missing, "invalid": invalid, "freq": freq, "distribution_note": f"按 {freq} 汇总全量有效日期的样本数，空档补零；缺失 {missing} 行、无效日期 {invalid} 行不参与分布。时间边界使用 pandas resample 默认规则；带时区时间统一为 UTC。"}
