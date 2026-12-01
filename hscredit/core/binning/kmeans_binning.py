"""K-Means聚类分箱算法.

使用K-Means聚类算法将连续变量划分为K个簇，每个簇作为一个分箱。
这是一种无监督分箱方法，适用于发现数据中的自然分组。
"""

import logging
from typing import Union, List, Dict, Optional, Any, Tuple
import numpy as np
import pandas as pd
from scipy.cluster.vq import ClusterError, kmeans2
from ...exceptions import NotFittedError
from .base import BaseBinning

logger = logging.getLogger(__name__)


class KMeansBinning(BaseBinning):
    """K-Means聚类分箱算法.

    使用K-Means算法将特征值聚类成K个簇，每个簇作为一个分箱。
    根据聚类中心排序确定分箱边界（相邻聚类中心的中点）。

    **参数**

    :param constraint_policy: 约束冲突策略，默认 ``"raise"`` 报错；``"legacy"`` 在约束不可行时
        保留原生尽力满足的规则（优化器无可行分区时可回退单箱）。不放宽输入校验或吞掉回调错误。
        实际未满足项记录于 ``constraint_violations_``，不增加业务统计表列。
    :type constraint_policy: str

    :param target: 目标变量列名，默认为'target'。在scorecardpipeline风格中使用，
        当fit时只传入df且y为None时，从df中提取该列作为目标变量。

    :type target: str
    :param cat_cutoff: 数值字段转为类别字段的识别阈值，默认 ``None`` （数值字段保持数值型）。
        ``0 < cat_cutoff < 1`` 时，非缺失唯一值数 / 非缺失样本数不超过该比例即按类别处理；
        ``cat_cutoff >= 1`` 时，唯一值数不超过 ``int(cat_cutoff)`` 即按类别处理。
        字符串、category 和布尔字段本身按类别处理；该参数不用于合并低频类别。

    :type cat_cutoff: Optional[Union[float, int]]
    :param category_order: 类别顺序，默认 ``None`` 按训练集坏样本率升序排列，同率按首次出现顺序。
        可传 ``{字段名: 完整类别序列}`` 或 ``callable(feature, x, y)`` ；
        顺序必须覆盖该字段全部非缺失训练类别，不能重复或包含未知类别。

    :param handle_unknown: 预测期未知类别策略，默认 ``-3`` ； ``"value"`` 等价于 ``-3`` ，
        返回未知箱（标签 ``"unknown"`` ，WOE 为 ``0.0`` ）； ``"raise"`` 抛出错误。
        也可传入已记录的整数箱号，将未知类别归入该箱；不接受布尔值。

    :type handle_unknown: Union[int, str]
    :param decimal: 数值型分箱标签显示精度，默认为4；实际切点不舍入
    :type decimal: int
    :param n_jobs: 并行总预算，默认 ``-1`` 自动按物理核与工作量调度； ``1`` 或 ``None`` 为串行，
        正整数为 worker 上限， ``0 < n_jobs < 1`` 为物理核比例（向上取整）。
        不接受布尔值、 ``0`` 或小于 ``-1`` 的值；嵌套任务共享总预算。

    :type n_jobs: Union[int, float]
    :param parallel_backend: joblib 后端名称，默认 ``None`` 由模块选择；常用 ``"threading"`` 、
        ``"loky"`` 、 ``"multiprocessing"`` ，也可使用已注册后端。
        显式后端必须与 ``parallel_config`` 中的共享内存要求兼容。

    :type parallel_backend: Optional[str]
    :param parallel_config: 默认值为 ``None`` 。并行配置字典或 ``None`` 。支持 ``adaptive`` 、 ``prefer`` 、 ``require`` 、
        ``batch_size`` 、 ``pre_dispatch`` 、 ``max_nbytes`` 、 ``mmap_mode`` 、
        ``temp_folder`` 、 ``timeout`` 、 ``verbose`` 、 ``inner_max_num_threads`` 、
        ``backend_kwargs`` ；并行数和后端应分别通过对应公共参数传入。

    :type parallel_config: Optional[Dict[str, Any]]
    :param user_splits: 自定义规则字典或返回规则的可调用对象，默认 ``None`` 。数值规则为严格递增的
        有限内部切点（不含正负无穷）；类别规则为完整覆盖训练类别的嵌套列表。
        缺失标记最多出现一次，可独立成箱或加入指定箱。

    :type user_splits: Optional[Dict[str, List]]
    :param user_splits_fixed: 固定用户节点，默认 ``None`` 表示不固定；可传全局布尔值或
        ``{字段名: 布尔值或布尔序列}`` 。数值序列长度须等于有限切点数；
        类别序列长度须等于用户分组数。 ``True`` 保留节点， ``False`` 允许合并。

    :type user_splits_fixed: Optional[Union[bool, Dict[str, Union[bool, List[bool]]]]]

    :param max_n_bins: 最大分箱数，默认为5
    :type max_n_bins: int
    :param min_n_bins: 最小分箱数，默认为2
    :type min_n_bins: int
    :param min_bin_size: 每箱最小样本数或占比，默认为0.01
    :type min_bin_size: Union[float, int]
    :param max_bin_size: 每箱最大样本数或占比，默认为None
    :type max_bin_size: Optional[Union[float, int]]
    :param min_bad_rate: 每箱最小坏样本率，默认为0.0
    :type min_bad_rate: float
    :param monotonic: 是否要求坏样本率单调，默认为False
    :type monotonic: Union[bool, str]
    :param special_codes: 特殊值列表，默认为None
    :type special_codes: Optional[List]
    :param missing_separate: 是否将缺失值单独分为一箱，默认为True
    :type missing_separate: bool
    :param random_state: 随机种子，用于K-Means初始化，默认为None
    :type random_state: Optional[int]
    :param force_numerical: 是否强制作为数值型处理，默认为False（自动识别类别型）

        - True: 将所有特征视为数值型进行K-Means聚类分箱

        - False: 自动检测特征类型

    :type force_numerical: bool
    :param n_init: K-Means初始化次数，默认为10
    :type n_init: int
    :param max_iter: K-Means最大迭代次数，默认为300
    :type max_iter: int
    :param verbose: 是否输出详细信息，默认为False
    :type verbose: Union[bool, int]

    **属性**

    - splits_: 每个特征的分箱切分点

    - n_bins_: 每个特征的实际分箱数

    - bin_tables_: 每个特征的分箱统计表

    **参考样例**

    >>> from hscredit.core.binning import KMeansBinning
    >>> # 基础用法
    >>> binner = KMeansBinning(max_n_bins=5, random_state=42)
    >>> binner.fit(X, y)
    >>> X_binned = binner.transform(X)
    >>>
    >>> # 查看分箱统计
    >>> bin_table = binner.get_bin_table('feature_name')

    **注意**

    K-Means 为无监督分箱，依据特征数值的聚类结构切分、不使用标签 ``y`` 决定边界
    （切分点取相邻聚类中心的中点）；对存在自然分组的特征效果好，对均匀分布的特征则
    与等距分箱接近。

    **引用**

    K-Means 聚类：MacQueen, J. (1967) 与 Lloyd, S. (1982)；
    https://en.wikipedia.org/wiki/K-means_clustering
    """

    def __init__(
        self,
        target: str = "target",
        max_n_bins: int = 5,
        min_n_bins: int = 2,
        min_bin_size: Union[float, int] = 0.01,
        max_bin_size: Optional[Union[float, int]] = None,
        min_bad_rate: float = 0.0,
        monotonic: Union[bool, str] = False,
        special_codes: Optional[List] = None,
        missing_separate: bool = True,
        force_numerical: bool = False,
        cat_cutoff: Optional[Union[float, int]] = None,
        category_order=None,
        handle_unknown: Union[int, str] = -3,
        random_state: Optional[int] = None,
        n_init: int = 10,
        max_iter: int = 300,
        verbose: Union[bool, int] = False,
        decimal: int = 4,
        n_jobs: Union[int, float] = -1,
        parallel_backend: Optional[str] = None,
        parallel_config: Optional[Dict[str, Any]] = None,
        user_splits: Optional[Dict[str, List]] = None,
        user_splits_fixed: Optional[Union[bool, Dict[str, Union[bool, List[bool]]]]] = None,
        constraint_policy: str = "raise",
    ):
        super().__init__(
            target=target,
            min_n_bins=min_n_bins,
            max_n_bins=max_n_bins,
            min_bin_size=min_bin_size,
            max_bin_size=max_bin_size,
            min_bad_rate=min_bad_rate,
            monotonic=monotonic,
            special_codes=special_codes,
            missing_separate=missing_separate,
            cat_cutoff=cat_cutoff,
            user_splits=user_splits,
            user_splits_fixed=user_splits_fixed,
            category_order=category_order,
            handle_unknown=handle_unknown,
            random_state=random_state,
            verbose=verbose,
            decimal=decimal,
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
            parallel_config=parallel_config,
            constraint_policy=constraint_policy,
        )
        self.n_init = n_init
        self.max_iter = max_iter
        self.force_numerical = force_numerical

    def fit(self, X: Union[pd.DataFrame, np.ndarray], y: Optional[Union[pd.Series, np.ndarray]] = None, **kwargs) -> "KMeansBinning":
        """拟合 K-Means 分箱。

        对每个数值特征做一维 K-Means 聚类，以相邻聚类中心的中点作为切分点；类别特征按
        类别成箱。支持 sklearn 风格 ``fit(X, y)`` 与 scorecardpipeline 风格 ``fit(df)`` ，
        详见  :meth:`BaseBinning.fit` 。

        :param X: 训练数据，shape ``(n_samples, n_features)`` ，DataFrame 或 ndarray
        :type X: Union[pd.DataFrame, np.ndarray]
        :param y: 默认值为 ``None`` 。二分类目标变量（0=好/1=坏），仅用于生成分箱统计表
            scorecardpipeline 风格下可省略

        :type y: Optional[Union[pd.Series, np.ndarray]]
        :param kwargs: 透传给基类的其他参数
        :return: 拟合后的分箱器自身（便于链式调用）
        """
        # 检查输入数据
        X, y = self._check_input(X, y)

        self._fit_features(X, y, "_fit_feature")

        self._finalize_categorical_fit()
        self._finalize_reserved_bins(X, y)
        self._is_fitted = True
        return self

    def _fit_feature(self, feature: str, X: pd.Series, y: pd.Series) -> None:
        """拟合单个特征。"""
        if self.verbose:
            logger.info(f"处理特征: {feature}")
        feature_type = "numerical" if self.force_numerical else self._detect_feature_type(X)
        self.feature_types_[feature] = feature_type
        if feature_type == "categorical":
            splits = self._fit_categorical(X, y)
            self.splits_[feature] = splits
        else:
            splits = self._round_splits(self._fit_numerical(X, y))
            if self.monotonic not in [False, None, "none"] and len(splits) > 0:
                from .monotonic_binning import MonotonicBinning

                mono = MonotonicBinning(
                    monotonic=self.monotonic,
                    max_n_bins=self.max_n_bins,
                    min_n_bins=self.min_n_bins,
                    min_bin_size=self.min_bin_size,
                    special_codes=self.special_codes,
                    missing_separate=self.missing_separate,
                    random_state=self.random_state,
                    verbose=False,
                )
                clean = X.dropna()
                splits = mono._ensure_monotonic(clean, y.loc[clean.index], splits, mono._detect_monotonic_mode(clean, y.loc[clean.index], splits))
                splits = self._round_splits(splits)
            self.splits_[feature] = splits
        self.n_bins_[feature] = len(splits) + 1
        bins = self._apply_bins(X, self.splits_[feature])
        self.bin_tables_[feature] = self._compute_bin_stats(feature, X, y, bins)

    def _fit_numerical(self, x: pd.Series, y: pd.Series) -> np.ndarray:
        """对数值型特征进行K-Means聚类分箱.

        :param x: 特征数据
        :param y: 目标变量
        :return: 切分点数组
        """
        # 处理缺失值和特殊值
        x_clean = x.copy()
        mask = x_clean.notna()

        if self.special_codes:
            for code in self.special_codes:
                mask = mask & (x_clean != code)

        x_valid = x_clean[mask]
        y_valid = y[mask]

        if len(x_valid) == 0:
            return np.array([])

        # 获取唯一值数量
        unique_values = np.unique(x_valid)
        n_unique = len(unique_values)

        # 如果唯一值数量小于等于最小分箱数，直接使用唯一值作为切分点
        if n_unique <= self.min_n_bins:
            return unique_values[:-1] / 2.0 + unique_values[1:] / 2.0 if n_unique > 1 else np.array([])

        # 确定目标分箱数
        target_n_bins = min(self.max_n_bins, n_unique)
        target_n_bins = max(self.min_n_bins, target_n_bins)

        # 执行K-Means聚类
        splits = self._kmeans_clustering(x_valid, y_valid, target_n_bins)

        # 根据约束调整分箱
        splits = self._adjust_bins(x_valid, y_valid, splits)

        return splits

    def _kmeans_clustering(self, x: pd.Series, y: pd.Series, n_bins: int) -> np.ndarray:
        """执行K-Means聚类并确定切分点.

        :param x: 特征数据（已清洗）
        :param y: 目标变量
        :param n_bins: 目标分箱数
        :return: 切分点数组
        """
        values = x.to_numpy(dtype=np.float64)
        unique_values = np.unique(values)
        n_bins = min(n_bins, len(unique_values))
        rng = np.random.RandomState(self.random_state)
        best_centers = None
        best_inertia = np.inf

        for _ in range(self.n_init):
            # 保留按样本抽取的起点，仅在抽到相同数值时补足互异中心。
            initial = rng.choice(values, size=n_bins, replace=False)
            distinct = np.unique(initial)
            if len(distinct) < n_bins:
                remaining = np.setdiff1d(unique_values, distinct, assume_unique=True)
                initial = np.concatenate([distinct, rng.choice(remaining, n_bins - len(distinct), replace=False)])
            try:
                centers, labels = kmeans2(values, initial, iter=self.max_iter, minit="matrix", missing="raise")
            except ClusterError:
                continue

            inertia = np.sum((values - centers[labels]) ** 2)
            if inertia < best_inertia:
                best_inertia = inertia
                best_centers = centers

        if best_centers is None:
            # 按样本分位数回退，限制切点的唯一值序号，确保每箱都有训练样本。
            quantiles = np.percentile(values, np.arange(1, n_bins) * (100.0 / n_bins))
            ranks = np.searchsorted(unique_values, quantiles)
            previous = 0
            for i, rank in enumerate(ranks):
                last_available = len(unique_values) - len(ranks) + i
                ranks[i] = min(max(previous + 1, rank), last_available)
                previous = ranks[i]
            return unique_values[ranks]

        centers = np.sort(best_centers)
        midpoints = centers[:-1] / 2.0 + centers[1:] / 2.0
        return np.where(midpoints > centers[:-1], midpoints, centers[1:])

    def _fit_categorical(self, x: pd.Series, y: pd.Series) -> np.ndarray:
        """对类别型特征进行分箱.

        :param x: 特征数据
        :param y: 目标变量
        :return: 切分点数组（类别列表）
        """
        # 类别型特征：按坏样本率排序
        x_clean = x.copy()
        mask = x_clean.notna()

        if self.special_codes:
            for code in self.special_codes:
                mask = mask & (x_clean != code)

        x_valid = x_clean[mask]
        y_valid = y[mask]

        # 计算每个类别的坏样本率
        cat_stats = pd.DataFrame({"category": x_valid, "target": y_valid}).groupby("category")["target"].agg(["mean", "count"])

        # 过滤掉样本数过少的类别
        min_samples = self._get_min_samples(len(x_valid))
        cat_stats = cat_stats[cat_stats["count"] >= min_samples]

        # 按坏样本率排序
        cat_stats = cat_stats.sort_values("mean")

        # 返回排序后的类别列表
        return cat_stats.index.tolist()

    def _adjust_bins(self, x: pd.Series, y: pd.Series, splits: np.ndarray) -> np.ndarray:
        """根据约束条件调整分箱.

        :param x: 特征数据
        :param y: 目标变量
        :param splits: 初始切分点
        :return: 调整后的切分点
        """
        if len(splits) == 0:
            return splits

        min_samples = self._get_min_samples(len(x))

        # 迭代调整直到满足约束
        max_iter = 20
        for iteration in range(max_iter):
            bins = pd.cut(x, bins=[-np.inf] + splits.tolist() + [np.inf], labels=False, right=False)

            # 检查每箱样本数
            bin_counts = bins.value_counts().sort_index()

            # 合并样本数过少的箱
            new_splits = []
            skip_next = False

            for i in range(len(splits)):
                if skip_next:
                    skip_next = False
                    continue

                # 当前箱的样本数
                count = bin_counts.get(i, 0)

                # 如果样本数过少且不是最后一个箱，尝试与下一个箱合并
                if count < min_samples and i < len(splits) - 1:
                    skip_next = True
                else:
                    new_splits.append(splits[i])

            new_splits = np.array(new_splits)

            # 如果切分点没有变化，退出循环
            if len(new_splits) == len(splits):
                break

            splits = new_splits

            # 检查分箱数约束
            n_bins = len(splits) + 1
            if n_bins < self.min_n_bins:
                # 需要重新聚类
                if iteration < max_iter - 1:
                    splits = self._kmeans_clustering(x, y, self.min_n_bins)
                break

        # 最终检查分箱数约束
        n_bins = len(splits) + 1

        # 如果分箱数超过最大值，需要减少
        if n_bins > self.max_n_bins:
            # 重新聚类，使用更少的簇数
            splits = self._kmeans_clustering(x, y, self.max_n_bins)

        # 如果分箱数少于最小值，需要增加
        elif n_bins < self.min_n_bins:
            unique_values = np.unique(x)
            if len(unique_values) >= self.min_n_bins:
                splits = self._kmeans_clustering(x, y, self.min_n_bins)

        return splits

    def _get_min_samples(self, n_total: int) -> int:
        """使用统一的最小样本数取整口径。"""
        return super()._get_min_samples(n_total)

    def _apply_bins(self, x: pd.Series, splits: Union[np.ndarray, List]) -> np.ndarray:
        """应用分箱.

        :param x: 特征数据
        :param splits: 切分点
        :return: 分箱索引
        """
        feature = x.name
        if feature in self._cat_bins_ and self.feature_types_.get(feature) == "categorical":
            return self._assign_categorical_bins(feature, x)
        if isinstance(splits, list):
            # 类别型特征
            bins = np.zeros(len(x), dtype=int)
            for i, cat in enumerate(splits):
                bins[x == cat] = i
            bins[x.isna()] = -1  # 缺失值
            if self.special_codes:
                for code in self.special_codes:
                    bins[x == code] = -2  # 特殊值
            return bins
        else:
            # 数值型特征
            bins = np.zeros(len(x), dtype=int)

            # 处理缺失值
            if self.missing_separate:
                bins[x.isna()] = -1

            # 处理特殊值
            if self.special_codes:
                for code in self.special_codes:
                    bins[x == code] = -2

            # 正常值分箱
            mask = x.notna()
            if self.special_codes:
                for code in self.special_codes:
                    mask = mask & (x != code)

            if len(splits) > 0:
                bins[mask] = np.digitize(x[mask], splits)
            else:
                bins[mask] = 0

            return bins

    def transform(self, X: Union[pd.DataFrame, np.ndarray], metric: str = "indices", **kwargs) -> Union[pd.DataFrame, np.ndarray]:
        """应用分箱转换.

        将原始特征值转换为分箱索引、分箱标签或WOE值。

        :param X: 待转换数据, DataFrame或数组格式
        :type X: Union[pd.DataFrame, np.ndarray]
        :param metric: 默认值为 ``'indices'`` 。转换类型, 可选值:

            - 'indices': 返回分箱索引 (0, 1, 2, ...), 用于后续处理

            - 'bins': 返回分箱标签字符串, 用于可视化或报告

            - 'woe': 返回WOE值, 用于逻辑回归建模

        :type metric: str
        :param kwargs: 其他参数
        :return: 转换后的数据, 格式与输入X相同

        **参考样例**

        >>> binner = KMeansBinning()
        >>> binner.fit(X_train, y_train)
        >>>
        >>> # 获取分箱索引
        >>> X_binned = binner.transform(X_test, metric='indices')
        >>>
        >>> # 获取WOE编码 (用于建模)
        >>> X_woe = binner.transform(X_test, metric='woe')
        """
        if not self._is_fitted:
            raise NotFittedError("分箱器尚未拟合，请先调用fit方法")

        # 转换为DataFrame
        if not isinstance(X, pd.DataFrame):
            if isinstance(X, np.ndarray):
                if X.ndim == 1:
                    X = pd.DataFrame(X, columns=["feature"])
                else:
                    X = pd.DataFrame(X)
            else:
                X = pd.DataFrame(X)

        return self._transform_binning_features(
            X,
            metric,
            lambda feature: self._apply_bins(X[feature], self.splits_[feature]),
        )


if __name__ == "__main__":
    # 测试代码
    np.random.seed(42)
    n_samples = 1000

    # 生成测试数据（多峰分布）
    # 创建三个高斯分布的混合
    cluster1 = np.random.normal(20, 3, n_samples // 3)
    cluster2 = np.random.normal(50, 5, n_samples // 3)
    cluster3 = np.random.normal(80, 4, n_samples // 3)
    feature_values = np.concatenate([cluster1, cluster2, cluster3])
    np.random.shuffle(feature_values)

    X = pd.DataFrame({"feature1": feature_values, "feature2": np.random.choice(["A", "B", "C", "D"], n_samples)})
    y = pd.Series(np.random.binomial(1, 0.3, n_samples))

    # 添加一些缺失值
    X.loc[np.random.choice(n_samples, 50, replace=False), "feature1"] = np.nan

    print("=" * 50)
    print("K-Means聚类分箱测试")
    print("=" * 50)

    # 创建分箱器
    binner = KMeansBinning(max_n_bins=5, random_state=42, verbose=True)

    # 拟合
    binner.fit(X, y)

    # 转换
    X_binned = binner.transform(X, metric="indices")
    print("\n分箱索引:")
    print(X_binned.head())

    X_woe = binner.transform(X, metric="woe")
    print("\nWOE值:")
    print(X_woe.head())

    # 查看分箱统计
    print("\n分箱统计表 (feature1):")
    print(binner.get_bin_table("feature1"))

    print("\n分箱统计表 (feature2):")
    print(binner.get_bin_table("feature2"))

    print("\n切分点:")
    for feature, splits in binner.splits_.items():
        print(f"  {feature}: {splits}")

    # 验证聚类效果
    print("\n各箱样本数统计 (feature1):")
    print(X_binned["feature1"].value_counts().sort_index())
