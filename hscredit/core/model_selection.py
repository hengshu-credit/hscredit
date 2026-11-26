"""风控数据集切分工具.

提供按时间、时间外样本（OOT）和业务分组切分数据的统一函数，避免随机切分造成
时间穿越或同一客户、订单组同时进入训练集和测试集。
"""

from hscredit.utils.arguments import analysis_inputs

from typing import Optional, Tuple, Union

import math

from sklearn.model_selection import train_test_split

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def _validate_groups(groups, length):
    """切分器共用的实体标签校验，禁止分组配置静默失效。"""
    if groups is None:
        return None
    values = np.asarray(groups)
    if values.ndim != 1 or len(values) != length or pd.isna(values).any():
        raise ValueError("groups 必须是一维、无缺失且与样本等长的分组标签")
    return values


def _check_group_separation(groups, train, valid):
    """校验自定义和内置切分都遵守实体隔离。"""
    if groups is not None and pd.Index(groups[train]).isin(groups[valid]).any():
        raise ValueError("训练集和验证集包含相同 groups，请使用分组切分器")


def _validate_frame(data: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"data 必须是 DataFrame，实际类型为 {type(data).__name__}")
    if data.empty:
        raise ValueError("data 不能为空")
    return data


def _time_order(data: pd.DataFrame, time_col: str) -> Tuple[pd.DataFrame, pd.Series]:
    _validate_frame(data)
    if time_col not in data.columns:
        raise KeyError(f"时间列 {time_col!r} 不在数据中")
    try:
        time_values = pd.to_datetime(data[time_col], errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"时间列 {time_col!r} 无法转换为日期时间: {exc}") from exc
    if time_values.isna().any():
        raise ValueError(f"时间列 {time_col!r} 包含缺失值")

    order = np.argsort(time_values.to_numpy(), kind="stable")
    ordered = data.iloc[order].copy()
    ordered_time = time_values.iloc[order]
    return ordered, ordered_time


def time_train_test_split(
    data: pd.DataFrame,
    time_col: str,
    test_size: Union[float, int] = 0.2,
    cutoff=None,
    gap: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """按时间顺序切分训练集和测试集.

    :param data: 输入数据
    :type data: pd.DataFrame
    :param time_col: 时间列
    :type time_col: str
    :param test_size: 默认值为 ``0.2`` 。未指定 cutoff 时的测试集比例或样本数
    :type test_size: Union[float, int]
    :param cutoff: 默认值为 ``None`` 。可选切分时间；训练集早于该时间，测试集不早于该时间
    :param gap: 训练集与测试集之间排除的样本行数，默认 0
    :type gap: int
    :return: ``(训练集, 测试集)``
    """
    if not isinstance(gap, (int, np.integer)) or gap < 0:
        raise ValueError("gap 必须是大于等于 0 的整数")

    ordered, ordered_time = _time_order(data, time_col)
    n_samples = len(ordered)

    if cutoff is not None:
        try:
            cutoff_value = pd.Timestamp(cutoff)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"cutoff 无法转换为日期时间: {cutoff}") from exc
        test_mask = ordered_time >= cutoff_value
        if not test_mask.any():
            raise ValueError("cutoff 之后没有测试样本")
        first_test = int(np.flatnonzero(test_mask.to_numpy())[0])
        train_end = first_test - int(gap)
        if train_end <= 0:
            raise ValueError("cutoff 与 gap 设置后训练集为空")
        train = ordered.iloc[:train_end].copy()
        test = ordered.loc[test_mask].copy()
    else:
        if isinstance(test_size, (float, np.floating)):
            if not 0 < float(test_size) < 1:
                raise ValueError("test_size 为浮点数时必须位于 0 和 1 之间")
            n_test = int(np.ceil(n_samples * float(test_size)))
        elif isinstance(test_size, (int, np.integer)):
            n_test = int(test_size)
            if not 0 < n_test < n_samples:
                raise ValueError("test_size 为整数时必须大于 0 且小于总样本数")
        else:
            raise TypeError("test_size 必须是浮点数或整数")

        train_end = n_samples - n_test - int(gap)
        if train_end <= 0:
            raise ValueError("test_size 与 gap 设置后训练集为空")
        train = ordered.iloc[:train_end].copy()
        test = ordered.iloc[n_samples - n_test :].copy()

    if train.empty or test.empty:
        raise ValueError("训练集和测试集都必须包含样本")
    if pd.to_datetime(train[time_col]).max() > pd.to_datetime(test[time_col]).min():
        raise RuntimeError("时间切分结果发生穿越，请检查时间列")
    return train, test


def oot_split(
    data: pd.DataFrame,
    time_col: str,
    oot_start,
    oot_end=None,
    gap: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """按明确时间边界切分开发集和时间外样本集.

    :param data: 输入数据
    :type data: pd.DataFrame
    :param time_col: 时间列
    :type time_col: str
    :param oot_start: OOT 起始时间，包含该边界
    :param oot_end: OOT 结束时间，包含该边界；默认使用全部后续样本
    :param gap: 默认值为 ``0`` 。OOT 前排除的样本行数
    :type gap: int
    :return: ``(开发集, OOT集)``
    """
    development, oot = time_train_test_split(
        data=data,
        time_col=time_col,
        cutoff=oot_start,
        gap=gap,
    )
    if oot_end is not None:
        try:
            end_value = pd.Timestamp(oot_end)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"oot_end 无法转换为日期时间: {oot_end}") from exc
        if end_value < pd.Timestamp(oot_start):
            raise ValueError("oot_end 不能早于 oot_start")
        oot = oot.loc[pd.to_datetime(oot[time_col]) <= end_value].copy()
        if oot.empty:
            raise ValueError("指定 OOT 时间范围内没有样本")
    return development, oot


@analysis_inputs("X", roles=("group",))
def group_train_test_split(
    X,
    y=None,
    *,
    groups=None,
    group: Optional[str] = None,
    test_size: float = 0.2,
    random_state: Optional[int] = None,
):
    """按组随机切分，保证同一组不会同时出现在训练集和测试集.

    :param X: 特征数据
    :param y: 默认值为 ``None`` 。可选目标变量
    :param groups: 默认值为 ``None`` 。与 X 等长的分组数组
    :param group: 默认值为 ``None`` 。X 为 DataFrame 时可直接指定分组列
    :type group: Optional[str]
    :param test_size: 默认值为 ``0.2`` 。测试组比例
    :type test_size: float
    :param random_state: 默认值为 ``None`` 。随机种子
    :type random_state: Optional[int]
    :return: 未传 y 时返回 ``X_train, X_test`` ；传 y 时返回
        ``X_train, X_test, y_train, y_test``
    """
    if groups is not None and group is not None:
        raise ValueError("groups 和 group 只能指定一个")
    if group is not None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("使用 group 时 X 必须是 DataFrame")
        if group not in X.columns:
            raise KeyError(f"分组列 {group!r} 不在 X 中")
        groups = X[group]
    if groups is None:
        raise ValueError("必须提供 groups 或 group")
    if len(X) != len(groups):
        raise ValueError("X 与 groups 的长度必须一致")
    if y is not None and len(X) != len(y):
        raise ValueError("X 与 y 的长度必须一致")
    if pd.isna(np.asarray(groups, dtype=object)).any():
        raise ValueError("groups 不能包含缺失值")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )
    train_idx, test_idx = next(splitter.split(np.zeros(len(X)), groups=groups))

    def _take(values, indices):
        if hasattr(values, "iloc"):
            return values.iloc[indices].copy()
        return np.asarray(values)[indices]

    X_train = _take(X, train_idx)
    X_test = _take(X, test_idx)
    if y is None:
        return X_train, X_test
    return X_train, X_test, _take(y, train_idx), _take(y, test_idx)


def _partition_counts(total, ratios):
    """最大余数法分配整数份额，避免逐次浮点取整放大偏差。"""
    exact = np.asarray(ratios) * total
    counts = np.floor(exact).astype(int)
    order = np.argsort(-(exact - counts), kind="stable")
    counts[order[: total - int(counts.sum())]] += 1
    if (counts < 1).any():
        raise ValueError("样本数或分组数不足，请减少数据集份数或调整比例、间隔")
    return counts


def partition_frame(
    data,
    names,
    *,
    ratios=None,
    method="random",
    random_state=42,
    stratify=None,
    time_col=None,
    group_col=None,
    time_mode="ratio",
    cutoffs=None,
    gap=0,
    oot_start=None,
    oot_end=None,
):
    """按有序名称生成多个分区，复用时间、OOT 和分组切分接口，保留原行索引。

    :param data: 待切分 DataFrame。
    :param names: 从前到后的分区名称，至少两份且名称唯一。
    :param ratios: 与名称等长、和为 1 的比例，边界或 OOT 模式可省略。
    :param method: random、time、group 或 oot。
    :param random_state: 随机或分组抽样的种子。
    :param stratify: 随机切分的分层列名。
    :param time_col: 用于排序和日期边界的列名。
    :param group_col: 不能跨分区的组标识列名。
    :param time_mode: ratio 按比例，cutoff 按日期边界。
    :param cutoffs: 按时间递增的相邻分区边界。
    :param gap: 相邻时间分区间排除的行数。
    :param oot_start: 时间外窗口起点。
    :param oot_end: 可选的窗口终点。
    :return: 按 names 顺序返回 (名称, DataFrame) 列表。
    :example: train, test = partition_frame(data, ["训练", "评估"], ratios=[0.7, 0.3])
    """
    _validate_frame(data)
    if names is None or isinstance(names, str):
        raise ValueError("请使用分区名称列表")
    try:
        names = list(names)
    except TypeError as exc:
        raise ValueError("请使用分区名称列表") from exc
    if not all(isinstance(name, str) for name in names):
        raise ValueError("每个结果数据集名称必须是文本")
    names = [name.strip() for name in names]
    if len(names) < 2 or method not in {"random", "time", "group", "oot"} or time_mode not in {"ratio", "cutoff"} or gap < 0:
        raise ValueError("请检查分区数量、划分方法、时间模式及间隔")
    if any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("每个结果数据集名称必须非空且互不重复")
    field = time_col if method in {"time", "oot"} else group_col if method == "group" else stratify
    if method != "random" and not field:
        raise ValueError("请选择划分所需的时间或分组字段")
    if field:
        if field not in data:
            raise ValueError(f"划分字段不存在：{field}")
        if data[field].isna().any():
            raise ValueError(f"划分字段「{field}」包含缺失值，请先通过字段加工处理")
    # 保留原始日期字段，仅用切分器转换后的时间确定行归属。
    if method in {"time", "oot"} and pd.api.types.is_numeric_dtype(data[field]):
        raise ValueError("时间划分需要日期或日期文本字段，不能直接使用数值字段")
    if stratify and method != "random":
        raise ValueError("分层字段仅适用于随机划分")
    parts = []
    try:
        if method == "oot":
            if len(names) != 2 or not oot_start:
                raise ValueError("时间外划分需要两个结果数据集及时间外起始时间")
            parts = list(oot_split(data, field, oot_start, oot_end=oot_end, gap=gap))
        else:
            boundaries = None
            if method == "time" and time_mode == "cutoff":
                if len(cutoffs or []) != len(names) - 1:
                    raise ValueError("时间边界数量必须比结果数据集数量少一个")
                boundaries = [pd.Timestamp(value) for value in cutoffs]
                if any(pd.isna(value) for value in boundaries) or any(a >= b for a, b in zip(boundaries, boundaries[1:])):
                    raise ValueError("时间边界必须为有效时间，并按从早到晚的顺序填写")
            else:
                if ratios is None or len(ratios) != len(names):
                    raise ValueError("分区比例须与名称逐一对应")
                if any(value is None or not math.isfinite(value) or value <= 0 for value in ratios) or not math.isclose(
                    sum(ratios), 1, rel_tol=0, abs_tol=1e-8
                ):
                    raise ValueError("每份比例必须大于 0，且合计为 100%")
                total = data[field].nunique() if method == "group" else len(data) - (gap * (len(names) - 1) if method == "time" else 0)
                if total < len(names):
                    raise ValueError("样本数或分组数不足，请减少份数或时间间隔")
                counts = _partition_counts(total, ratios)
            remaining = data
            # 从最后一份向前拆分，时间划分天然保持从早到晚的结果顺序。
            for index in range(len(names) - 1, 0, -1):
                if method == "time":
                    kwargs = {"cutoff": boundaries[index - 1]} if boundaries is not None else {"test_size": int(counts[index])}
                    remaining, part = time_train_test_split(remaining, field, gap=gap, **kwargs)
                elif method == "group":
                    remaining, part = group_train_test_split(
                        remaining, groups=remaining[field], test_size=int(counts[index]), random_state=random_state
                    )
                else:
                    remaining, part = train_test_split(
                        remaining,
                        test_size=int(counts[index]),
                        random_state=random_state,
                        stratify=remaining[field] if field else None,
                    )
                parts.insert(0, part)
            parts.insert(0, remaining)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"无法按当前配置划分，请检查比例、时间边界、分层类别样本数或分组数：{exc}") from exc
    if any(part.empty for part in parts):
        raise ValueError("划分后存在空数据集，请调整配置")
    return list(zip(names, parts))


__all__ = [
    "partition_frame",
    "time_train_test_split",
    "oot_split",
    "group_train_test_split",
]
