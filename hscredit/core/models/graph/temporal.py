"""按放款时间构造订单图和两层用户时序图。构图过程不依赖 PyTorch。"""

import re
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from ....exceptions import ValidationError
from .data import GraphData

# 全连接历史的边数是二次量级。展开 COO、分配消息张量之前先检查规模。
_EDGE_LIMIT = 5_000_000


def _frequency(freq):
    """兼容 pandas 2.x / 3.x 的日期偏移量名和时期名。"""
    if not isinstance(freq, str) or not freq.strip():
        raise ValidationError("freq 需要非空的 pandas 频率字符串")
    name = freq.strip()
    legacy = re.fullmatch(r"(\d*)(H|T|S)", name)
    if legacy:
        name = legacy[1] + {"H": "h", "T": "min", "S": "s"}[legacy[2]]
    try:
        # pandas 3 不再把 M、Q、Y 作为日期偏移量别名，时期仍使用这些名称。
        match = re.fullmatch(r"(\d*)(M|Q|Y)(-[A-Z]{3})?", name)
        if match:
            n, unit, anchor = match.groups()
            offset = {"M": pd.offsets.MonthEnd, "Q": pd.offsets.QuarterEnd, "Y": pd.offsets.YearEnd}[unit]
            if not anchor:
                return _positive_offset(offset(int(n or 1)))
            name = f"{n}{unit}E{anchor}"
        return _positive_offset(pd.tseries.frequencies.to_offset(name))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValidationError(f"freq 必须是正的 pandas 时间频率，收到 {freq!r}") from exc


def _positive_offset(offset):
    if offset is None or offset.n <= 0:
        raise ValueError("时间频率必须大于零")
    return offset


def _periods(times, offset):
    """先取本地日历周期序号，再按频率倍数换算相隔的完整单位数。"""
    dates = times.tz_localize(None)
    base = offset.base
    if isinstance(base, pd.offsets.MonthBegin):
        base = pd.offsets.MonthEnd()
    elif isinstance(base, pd.offsets.QuarterBegin):
        base = pd.offsets.QuarterEnd(startingMonth=(base.startingMonth - 1) or 12)
    elif isinstance(base, pd.offsets.YearBegin):
        base = pd.offsets.YearEnd(month=(base.month - 1) or 12)
    if isinstance(base, pd.offsets.BusinessDay):
        days = dates.to_numpy(dtype="datetime64[D]")
        return np.busday_count(np.datetime64("1970-01-01"), days)
    try:
        return dates.to_period(base).asi8
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValidationError(f"freq={offset.freqstr!r} 无法用于计算时间周期差") from exc


def _dates(values, name):
    try:
        dates = pd.DatetimeIndex(pd.to_datetime(values, format="mixed", errors="raise"))
        # pandas 3 可能使用秒、毫秒或微秒分辨率。统一比较精度并拒绝超界日期，避免有符号溢出。
        dates = dates.as_unit("ns")
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValidationError(f"{name} 必须为有效且时区一致的时间") from exc
    if dates.hasnans:
        raise ValidationError(f"{name} 不能含缺失时间")
    return dates


def _edges(times, upper, periods, stride, neighbors, groups=None):
    """按组计算历史区间 [start, stop)，只展开实际使用的边，不建稠密矩阵。"""
    count = len(times)
    if groups is None:
        order = np.arange(count)
        start = np.zeros(count, dtype=np.int64)
        stop = times.searchsorted(upper, side="left")
    else:
        # 组内保持时间顺序。组合键一次二分定位所有用户的历史上界。
        order = np.argsort(groups, kind="stable")
        sorted_groups = groups[order]
        start = sorted_groups.searchsorted(sorted_groups)
        keys = np.rec.fromarrays([sorted_groups, times[order]], names="用户,时间")
        queries = np.rec.fromarrays([sorted_groups, upper[order]], names="用户,时间")
        stop = keys.searchsorted(queries, side="left")
    if neighbors is not None:
        start = np.maximum(start, stop - neighbors)
    sizes = stop - start
    total = int(sizes.sum())
    if total > _EDGE_LIMIT:
        raise ValidationError(f"时序图预计产生 {total:,} 条边，请设置较小的 max_neighbors 或缩短快照范围")
    dest = np.repeat(np.arange(count), sizes)
    origin = np.arange(total) + (start - sizes.cumsum() + sizes)[dest]
    src, dst = order[origin], order[dest]
    distance = (periods[dst] - periods[src]) // stride
    weight = 1.0 / np.maximum(distance, 1)
    return np.stack([src, dst]), weight.astype(np.float32)


@dataclass
class TemporalGraphData(GraphData):
    """订单节点与可选的用户级有向图。两层边均按源、目的两行保存。

    **参数**

    :param x: 订单节点特征矩阵，形状为 (订单数, 特征数)，行按放款时间升序排列。
    :param edge_index: 形状为 (2, 订单边数) 的整数矩阵，每列从历史订单指向目标订单。
    :param edge_attr: 与订单边逐列对应的一维权重，取相隔周期数（最小为 1）的倒数。
    :param y: 可选的预测标签，按 target_frame 的行顺序排列。用户图取每个用户最后一笔可见订单的标签。
    :param batch: 每笔订单所属的用户图编号，从 0 连续编号。订单节点任务留空。
    :param subgraph_batch: 可选的子图编号向量，每个节点对应一个子图，与 subgraph_index 二选一。
    :param edge_label_index: 可选的候选边索引，每列为一对节点编号，省略时使用 edge_index。
    :param edge_y: 可选的候选边标签，按候选边顺序排列。
    :param edge_label: 兼容 PyG 的边标签，未指定 edge_y 时使用。
    :param train_mask: 可选的训练目标布尔掩码，长度等于预测目标数。
    :param val_mask: 可选的验证目标布尔掩码，与训练掩码按相同目标顺序排列。
    :param test_mask: 可选的测试目标布尔掩码，True 表示选中该目标进行测试。
    :param subgraph_index: 可选的两行整数矩阵，每列为节点编号和子图编号，允许一个节点属于多个子图。
    :param node_positions: 节点对应的原始表行位置，从 0 开始。
    :param target_frame: 与预测逐行对应的源行号、时间及可选用户标识。
    :param feature_names: 与 x 各列一一对应的特征名元组。
    :param temporal_summary: 记录快照截止时间、构图参数、各层边数和预测目标数等信息的字典。
    :param user_edge_index: 以 batch 编号为端点的用户间边，节点任务为空。
    :param user_edge_weight: 用户间时间间隔的倒数。

    **属性**

    :ivar edge_weight: 订单边的一维权重，与 edge_attr 共用数据。
    :ivar task: 对应 GCN 的 node 或 graph 任务。

    **参考样例**

    通过 :class:`TemporalGraphBuilder` 构造，使用 time_masks 划分目标。
    """

    node_positions: object = None
    target_frame: object = None
    feature_names: tuple = ()
    temporal_summary: object = None
    user_edge_index: object = None
    user_edge_weight: object = None

    @property
    def edge_weight(self):
        return self.edge_attr

    @property
    def task(self):
        return "node" if self.batch is None else "graph"

    def time_masks(self, validation_ratio=0.2, test_ratio=0.2):
        """按目标放款时间先后返回训练、验证、测试布尔掩码，同一时间点不拆分。"""
        ratios = (validation_ratio, test_ratio)
        if not all(isinstance(r, Real) and 0 < r < 1 for r in ratios) or sum(ratios) >= 1:
            raise ValidationError("验证、测试比例必须为正且合计小于 1")
        times = self.target_frame["目标时间"]
        starts = np.flatnonzero(~times.duplicated())
        if len(starts) < 3:
            raise ValidationError("时序划分至少需要三个不同的目标时间")
        n = len(times)
        test = 2 + np.argmin(abs(starts[2:] - n * (1 - test_ratio)))
        valid = 1 + np.argmin(abs(starts[1:test] - n * (1 - sum(ratios))))
        pos = np.arange(n)
        return pos < starts[valid], (pos >= starts[valid]) & (pos < starts[test]), pos >= starts[test]


class TemporalGraphBuilder(TransformerMixin, BaseEstimator):
    """将放款流水转为有向加权时序图。只用指定数值特征，缺失特征填零。

    **参数**

    :param features: 数值特征名列表，不得包含标签、放款时间、回溯时间或用户标识。
    :param target: 标签列名。也可通过 fit_transform 的 y 按原表行顺序提供标签。
    :param time_col: 放款时间列名。
    :param cutoff: 快照截止时间，只保留严格早于此时点的订单。
    :param cutoff_col: 每笔订单的回溯时间列。目标本身用于预测，历史还须严格早于目标回溯时间。
    :param user_col: 留空预测每个节点。指定后每个用户一个图，以最后一笔可见订单作为目标。
    :param freq: pandas 时间频率，默认 D。按日历周期差除以频率倍数取整，最低为 1。
    :param max_neighbors: 每个目的最多保留最近多少个历史邻居，默认保留全部，两层分别生效。

    **属性**

    :ivar feature_names_in_: 按输入顺序保存的特征列名。

    **参考样例**

    >>> import pandas as pd
    >>> from hscredit import TemporalGraphBuilder
    >>> df = pd.DataFrame({"放款时间": ["2025-01-01", "2025-01-03"], "评分": [1, 2], "FPD": [0, 1]})
    >>> graph = TemporalGraphBuilder(["评分"], target="FPD").fit_transform(df)
    >>> graph.edge_weight.tolist()
    [0.5]
    """

    def __init__(
        self,
        features,
        *,
        target=None,
        time_col="放款时间",
        cutoff=None,
        cutoff_col=None,
        user_col=None,
        freq="D",
        max_neighbors=None,
    ):
        self.features = features
        self.target = target
        self.time_col = time_col
        self.cutoff = cutoff
        self.cutoff_col = cutoff_col
        self.user_col = user_col
        self.freq = freq
        self.max_neighbors = max_neighbors

    def validate_options(self):
        """只校验配置，可在画布尚未载入数据时调用。"""
        if not isinstance(self.features, (list, tuple)) or not self.features:
            raise ValidationError("features 需要至少一个特征列名")
        names = [self.time_col, *self.features] + [s for s in (self.target, self.cutoff_col, self.user_col) if s is not None]
        if not all(isinstance(s, str) and s.strip() for s in names) or len(set(names)) != len(names):
            raise ValidationError("特征、标签、时间和用户字段须为非空且互不重复的列名")
        k = self.max_neighbors
        if k is not None and (isinstance(k, bool) or not isinstance(k, Integral) or k < 1):
            raise ValidationError("max_neighbors 必须为正整数或 None")
        _periods(pd.DatetimeIndex(["2020-01-01"]), _frequency(self.freq))
        if self.cutoff is not None:
            _dates([self.cutoff], "快照截止时间")
        return self

    def _check_columns(self, X):
        if not isinstance(X, pd.DataFrame) or not X.columns.is_unique or X.empty:
            raise ValidationError("时序构图需要列名唯一的非空数据表")
        fields = [*self.features, self.time_col, self.user_col, self.cutoff_col]
        missing = [s for s in fields if s is not None and s not in X]
        if missing:
            raise ValidationError(f"时序构图缺少字段 {missing}")

    def fit(self, X, y=None):
        """校验构图配置和所需字段，记录特征顺序，不从未来数据拟合填补值或标准化参数。

        :param X: 列名唯一的非空订单表，包含特征、放款时间以及配置的用户和回溯时间字段。
        :param y: 可选的外部标签，兼容 sklearn 接口。fit 不保存标签，构图时请传给 transform 或 fit_transform。
        :return: 已记录特征顺序的构图器。

        **参考样例**

        >>> import pandas as pd
        >>> from hscredit import TemporalGraphBuilder
        >>> orders = pd.DataFrame({"放款时间": ["2025-01-01", "2025-01-03"], "评分": [620, 650]})
        >>> builder = TemporalGraphBuilder(["评分"]).fit(orders)
        >>> builder.feature_names_in_.tolist()
        ['评分']
        """
        self.validate_options()
        self._check_columns(X)
        self.feature_names_in_ = np.asarray(self.features, dtype=object)
        self.n_features_in_ = len(self.features)
        return self

    def fit_transform(self, X, y=None, **fit_params):
        """按原表行位置对齐标签，排序或构造用户图时同步重排。"""
        if self.target is not None and y is None and isinstance(X, pd.DataFrame) and self.target not in X:
            raise ValidationError(f"时序构图缺少目标列 {self.target!r}")
        return self.fit(X, y).transform(X, y=y, **fit_params)

    def transform(self, X, y=None, *, cutoff=None):
        """构造快照。推理可省略标签列，cutoff 可逐次传入不同订单的回溯时点。"""
        check_is_fitted(self, "feature_names_in_")
        self.validate_options()
        self._check_columns(X)
        if tuple(self.features) != tuple(self.feature_names_in_):
            raise ValidationError("特征配置已更改，请重新拟合时序构图器")
        if isinstance(y, pd.Series) and y.name in self.features:
            raise ValidationError("外部标签列不能同时作为节点特征")
        times = _dates(X[self.time_col], self.time_col)
        cutoff = self.cutoff if cutoff is None else cutoff
        positions = np.arange(len(X))
        if cutoff is not None:
            end = _dates([cutoff], "快照截止时间")[0]
            if (times.tz is None) != (end.tz is None):
                raise ValidationError("快照截止时间和放款时间须同时带时区或同时不带时区")
            positions = positions[times < end]
        if not len(positions):
            raise ValidationError("回溯时点之前没有可用的放款样本")
        positions = positions[times[positions].argsort(kind="stable")]
        times = times[positions]
        upper = times.asi8
        cutoffs = None
        if self.cutoff_col:
            cutoffs = _dates(X[self.cutoff_col].iloc[positions], self.cutoff_col)
            if times.tz != cutoffs.tz:
                raise ValidationError("回溯时间和放款时间的时区必须一致")
            upper = np.minimum(upper, cutoffs.asi8)

        batch = user_edges = user_weights = None
        anchors = np.arange(len(times))
        if self.user_col:
            users = X[self.user_col].iloc[positions]
            if users.isna().any():
                raise ValidationError("用户标识不能缺失")
            anchors = np.flatnonzero(~users.duplicated(keep="last"))
            batch = pd.Index(users.iloc[anchors]).get_indexer(users)
            if cutoffs is not None:
                # 目标单自身保留。池化也必须遵守目标单的历史边界，不能只过滤消息边。
                keep = times.asi8 < upper[anchors[batch]]
                keep[anchors] = True
                positions, times, upper, batch = positions[keep], times[keep], upper[keep], batch[keep]
                cutoffs = cutoffs[keep]
                anchors = keep.cumsum()[anchors] - 1

        dates = times.asi8
        frequency = _frequency(self.freq)
        periods = _periods(times, frequency)
        edges, weights = _edges(dates, upper, periods, frequency.n, self.max_neighbors, batch)
        if batch is not None:
            user_edges, user_weights = _edges(dates[anchors], upper[anchors], periods[anchors], frequency.n, self.max_neighbors)

        try:
            features = X[list(self.features)].iloc[positions].to_numpy(dtype=np.float32, na_value=0)
        except (ValueError, TypeError) as exc:
            raise ValidationError("节点特征须可转为数值，请先编码类别字段") from exc
        if not np.isfinite(features).all():
            raise ValidationError("节点特征不能含无穷值")
        targets = positions[anchors]
        frame = pd.DataFrame({"源行号": targets, "目标时间": times[anchors]})
        if batch is not None:
            frame["用户标识"] = X[self.user_col].iloc[targets].to_numpy()
        if cutoffs is not None:
            frame["回溯时间"] = cutoffs[anchors]
        if y is None and self.target is not None and self.target in X:
            y = X[self.target]
        labels = None
        if y is not None:
            if np.shape(y) != (len(X),):
                raise ValidationError("外部标签必须是一维且与原表等长")
            try:
                labels = pd.to_numeric(pd.Series(np.asarray(y)[targets])).to_numpy(dtype=float, na_value=np.nan)
            except (ValueError, TypeError) as exc:
                raise ValidationError("时序图标签必须为数值") from exc
        summary = {
            "目标列": self.target,
            "预测对象": "订单节点" if batch is None else "用户图",
            "放款时间列": self.time_col,
            "快照截止时间": str(cutoff) if cutoff is not None else None,
            "回溯时间列": self.cutoff_col,
            "用户字段": self.user_col,
            "间隔单位": self.freq,
            "邻居上限": self.max_neighbors,
            "原始行数": len(X),
            "订单节点数": len(times),
            "订单边数": len(weights),
            "用户间边数": 0 if user_weights is None else len(user_weights),
            "预测目标数": len(targets),
        }
        return TemporalGraphData(
            x=features,
            edge_index=edges,
            edge_attr=weights,
            y=labels,
            batch=batch,
            node_positions=positions,
            target_frame=frame,
            feature_names=tuple(self.features),
            user_edge_index=user_edges,
            user_edge_weight=user_weights,
            temporal_summary=summary,
        )
