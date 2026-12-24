"""类别变量分箱的类型安全排序与规则辅助函数。"""

import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ._contracts import HandleUnknown, MISSING_BIN, MISSING_BIN_LABEL, SPECIAL_BIN, UNKNOWN_BIN, is_missing_marker, validate_handle_unknown

CategoryOrder = Optional[
    Union[
        Dict[str, Sequence[Any]],
        Callable[[str, pd.Series, pd.Series], Sequence[Any]],
    ]
]


_EMPTY_LABEL = "空字符串"
_RESERVED_LABELS = {"nan", "NaN", "np.nan", "None", "null", MISSING_BIN_LABEL, "unknown", "special", "合计", _EMPTY_LABEL}


def _category_label(value: Any) -> str:
    """仅为不可见值和可能与展示标签混淆的文本添加标识，保留原始引号和反斜杠。"""
    if is_missing_marker(value):
        return MISSING_BIN_LABEL
    if not isinstance(value, str):
        return str(value)
    if not value:
        return _EMPTY_LABEL
    if not value.strip(" "):
        return f"{len(value)} 个空格"

    # 原文 missing 和 "missing" 也要能区分。只检查成对外引号，不解码值里的任何字符。
    inner = value
    while len(inner) >= 2 and inner[0] == inner[-1] == '"':
        inner = inner[1:-1]
    if inner in _RESERVED_LABELS or re.fullmatch(r"[1-9]\d* 个空格", inner) or (inner.strip(" ") and inner != inner.strip()):
        return f'"{value}"'
    return value


def category_group_label(group: Sequence[Any], separator: str = ",") -> str:
    """按规则中的原始顺序拼接类别展示值。"""
    return separator.join(_category_label(value) for value in group)


def _normalize_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    return value


def typed_equal(left: Any, right: Any) -> bool:
    """按归一化后的原生类型和值比较两个类别。"""
    if is_missing_marker(left) or is_missing_marker(right):
        return is_missing_marker(left) and is_missing_marker(right)
    left = _normalize_scalar(left)
    right = _normalize_scalar(right)
    if type(left) is not type(right):
        return False
    try:
        result = left == right
    except (TypeError, ValueError):
        return False
    return isinstance(result, (bool, np.bool_)) and bool(result)


class _UnhashableCategory:
    """仅对不可哈希类别回退到原有的逐项相等判断。"""

    def __init__(self, value):
        self.value = value

    def __hash__(self):
        return 0

    def __eq__(self, other):
        return isinstance(other, _UnhashableCategory) and typed_equal(self.value, other.value)


def _category_key(value):
    """缺失共享一个键，其他值按原生类型区分，例如 True、1、1.0 分别编码。"""
    if is_missing_marker(value):
        return None
    value = _normalize_scalar(value)
    try:
        hash(value)
    except TypeError:
        return _UnhashableCategory(value)
    return type(value), value


def _category_codes(values, mapping, default):
    return np.fromiter((mapping.get(_category_key(v), default) for v in values.tolist()), dtype=np.intp, count=len(values))


def unique_non_missing_typed(values: pd.Series, special_codes: Optional[Sequence[Any]] = None) -> List[Any]:
    """按首次出现顺序返回非缺失、非特殊的类型安全唯一类别。"""
    unique: List[Any] = []
    seen = {_category_key(value) for value in special_codes or ()}
    seen.add(None)
    for value in values.tolist():
        key = _category_key(value)
        if key not in seen:
            seen.add(key)
            unique.append(_normalize_scalar(value))
    return unique


def _typed_mask(values: pd.Series, category: Any) -> pd.Series:
    # pandas 2.x 的 nullable 整数 Series.map 会把含缺失的整数转成 float；
    # 从扩展数组的原生标量构造掩码，保留类型以及重复索引的行位置。
    mask = np.fromiter((typed_equal(value, category) for value in values.tolist()), dtype=bool, count=len(values))
    return pd.Series(mask, index=values.index)


def _validate_supplied_order(feature: str, supplied: Sequence[Any], observed: Sequence[Any]) -> List[Any]:
    ordered = [_normalize_scalar(value) for value in list(supplied)]
    if any(is_missing_marker(value) for value in ordered):
        raise ValueError(f"特征 '{feature}' 的 category_order 不能包含缺失值")

    seen = set()
    duplicates = []
    for value in ordered:
        key = _category_key(value)
        if key in seen:
            duplicates.append(value)
        seen.add(key)
    if duplicates:
        raise ValueError(f"特征 '{feature}' 的 category_order 包含重复类别: {duplicates}")

    known = {_category_key(value) for value in observed}
    missing = [value for value in observed if _category_key(value) not in seen]
    unknown = [value for value in ordered if _category_key(value) not in known]
    if missing or unknown:
        raise ValueError(f"特征 '{feature}' 的 category_order 必须完整覆盖训练类别；" f"缺少类别: {missing}，未知类别: {unknown}")
    return ordered


def resolve_category_order(
    feature: str,
    x: pd.Series,
    y: pd.Series,
    category_order: CategoryOrder = None,
    special_codes: Optional[Sequence[Any]] = None,
) -> List[Any]:
    """解析用户顺序，未提供时按坏样本率和首次出现顺序排序。"""
    observed = unique_non_missing_typed(x, special_codes)
    supplied = None
    if callable(category_order):
        supplied = category_order(feature, x.copy(), y.copy())
    elif isinstance(category_order, dict) and feature in category_order:
        supplied = category_order[feature]

    if supplied is not None:
        if isinstance(supplied, (str, bytes)) or not isinstance(supplied, Sequence):
            raise ValueError(f"特征 '{feature}' 的 category_order 必须返回类别序列")
        return _validate_supplied_order(feature, supplied, observed)

    if not observed:
        return []
    codes = _category_codes(x, {_category_key(v): i for i, v in enumerate(observed)}, -1)
    target = y if y.index.equals(x.index) else y.reindex(x.index)
    valid = (codes >= 0) & target.notna().to_numpy()
    counts = np.bincount(codes[valid], minlength=len(observed))
    bad = np.bincount(codes[valid], weights=target.to_numpy(dtype=float, na_value=np.nan)[valid], minlength=len(observed))
    rates = np.divide(bad, counts, out=np.full(len(observed), np.nan), where=counts > 0)
    # 相同坏率保持首次出现顺序。按类别汇总一次，不再为每个取值重扫整列。
    return [observed[i] for i in np.argsort(rates, kind="stable")]


def encode_ordered_categories(
    x: pd.Series,
    ordered_categories: Sequence[Any],
    special_codes: Optional[Sequence[Any]] = None,
) -> pd.Series:
    """将普通类别映射为连续浮点编码，缺失值和特殊值保留为 NaN。"""
    lookup = {_category_key(category): code for code, category in enumerate(ordered_categories)}
    for special in special_codes or ():
        lookup.pop(_category_key(special), None)
    codes = _category_codes(x, lookup, -1).astype(float)
    codes[codes < 0] = np.nan
    return pd.Series(codes, index=x.index, name=x.name)


def restore_category_groups(ordered_categories: Sequence[Any], numeric_splits: Sequence[float]) -> List[List[Any]]:
    """将数值切分点还原为按数值箱顺序排列的类别组。"""
    categories = list(ordered_categories)
    if not categories:
        return []
    splits = np.asarray(list(numeric_splits), dtype=float)
    splits = splits[np.isfinite(splits)]
    splits = np.unique(np.sort(splits))
    bin_indices = np.digitize(np.arange(len(categories), dtype=float), splits)
    boundaries = np.flatnonzero(np.diff(bin_indices)) + 1
    return [categories[start:end] for start, end in zip([0, *boundaries], [*boundaries, len(categories)])]


def assign_category_groups(
    feature: str,
    x: pd.Series,
    groups: Sequence[Sequence[Any]],
    special_codes: Optional[Sequence[Any]] = None,
    missing_separate: bool = True,
    handle_unknown: HandleUnknown = UNKNOWN_BIN,
) -> np.ndarray:
    """按类型安全规则应用类别组。"""
    unknown_policy = validate_handle_unknown(handle_unknown)
    unknown_bin = UNKNOWN_BIN if unknown_policy == "raise" else unknown_policy
    lookup = {_category_key(v): SPECIAL_BIN for v in special_codes or ()}
    lookup.setdefault(None, MISSING_BIN if missing_separate else unknown_bin)
    # 用户显式分组覆盖特殊值与缺失值的默认归属。
    for bin_index, group in enumerate(groups):
        for category in group:
            lookup[_category_key(category)] = bin_index
    bins = _category_codes(x, lookup, unknown_bin)
    if unknown_policy == "raise":
        unresolved_unknown = (bins == UNKNOWN_BIN) & x.notna().to_numpy()
        if unresolved_unknown.any():
            unknown_values = unique_non_missing_typed(x.loc[unresolved_unknown])
            raise ValueError(f"特征 '{feature}' 在 transform 中出现训练期未知类别: {unknown_values}")
    return bins


def normalize_user_groups(
    feature: str,
    groups: Sequence[Sequence[Any]],
    observed: Optional[pd.Series] = None,
    special_codes: Optional[Sequence[Any]] = None,
    missing_separate: bool = True,
) -> List[List[Any]]:
    """校验并规范化用户提供的类别分箱规则。"""
    if isinstance(groups, (str, bytes)) or not isinstance(groups, Sequence) or len(groups) == 0:
        raise ValueError(f"特征 '{feature}' 的自定义类别分箱必须是非空 List[List]")

    normalized: List[List[Any]] = []
    ordinary_values: List[Any] = []
    ordinary_keys = set()
    missing_seen = False
    for group_index, group in enumerate(groups):
        if isinstance(group, (str, bytes)) or not isinstance(group, Sequence) or len(group) == 0:
            raise ValueError(f"特征 '{feature}' 的第 {group_index} 个自定义箱不能为空，且必须是列表")
        normalized_group: List[Any] = []
        for value in list(group):
            if is_missing_marker(value):
                if missing_seen:
                    raise ValueError(f"特征 '{feature}' 的缺失值标记只能出现一次")
                missing_seen = True
                normalized_group.append(np.nan)
                continue
            value = _normalize_scalar(value)
            key = _category_key(value)
            if key in ordinary_keys:
                raise ValueError(f"特征 '{feature}' 的类别 {value!r} 出现在多个自定义箱中")
            ordinary_keys.add(key)
            ordinary_values.append(value)
            normalized_group.append(value)
        normalized.append(normalized_group)

    if observed is not None:
        observed_values = unique_non_missing_typed(observed, special_codes)
        observed_keys = {_category_key(value) for value in observed_values}
        uncovered = [value for value in observed_values if _category_key(value) not in ordinary_keys]
        unknown = [value for value in ordinary_values if _category_key(value) not in observed_keys]
        if uncovered or unknown:
            raise ValueError(f"特征 '{feature}' 的自定义分箱必须完整覆盖训练类别；" f"未覆盖类别: {uncovered}，规则外类别: {unknown}")
    return normalized
