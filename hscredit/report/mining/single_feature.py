"""单特征规则挖掘模块.

基于单个特征的阈值进行规则挖掘，支持hscredit所有分箱方法。

代码风格参考hscredit的binning模块，fit方法兼容scorecardpipeline风格。
"""

from hscredit.utils.arguments import analysis_inputs

import copy

import numpy as np
import pandas as pd
from typing import Union, List, Dict, Optional, Tuple, Any
from sklearn.preprocessing import KBinsDiscretizer

from .base import (
    BaseRuleMiner,
    FeatureNames,
    _binning_has_parallel_children,
    _mining_workload,
    calculate_lift,
    resolve_feature_map,
)
from ...core.rules.rule import Rule
from ...core.binning import OptimalBinning
from ...core.binning.spec import field_expression, value_expression
from ...core.rules.artifact import RuleArtifact


def _single_feature_worker(task):
    """分析一个独立特征并返回临时结果。"""
    miner, feature = task
    result, binner = miner._analyze_feature(feature)
    return feature, result, binner


class SingleFeatureRuleMiner(BaseRuleMiner):
    """单特征规则挖掘器.

    对数据各特征的不同阈值进行效度分布分析，挖掘高区分度的单特征规则。

    代码风格参考hscredit的binning模块，fit方法兼容scorecardpipeline风格。
    支持hscredit中所有分箱方法。

    **参数**

    :param n_jobs: 并行总预算，默认 ``-1`` 自动按物理核与工作量调度； ``1`` 或 ``None`` 为串行，
        正整数为 worker 上限， ``0 < n_jobs < 1`` 为物理核比例（向上取整）。
        不接受布尔值、 ``0`` 或小于 ``-1`` 的值；嵌套任务共享总预算。

    :type n_jobs: Optional[Union[int, float]]
    :param parallel_backend: joblib 后端名称，默认 ``None`` 由模块选择；常用 ``"threading"`` 、
        ``"loky"`` 、 ``"multiprocessing"`` ，也可使用已注册后端。
        显式后端必须与 ``parallel_config`` 中的共享内存要求兼容。

    :type parallel_backend: Optional[str]
    :param parallel_config: 默认值为 ``None`` 。并行配置字典或 ``None`` 。支持 ``adaptive`` 、 ``prefer`` 、 ``require`` 、
        ``batch_size`` 、 ``pre_dispatch`` 、 ``max_nbytes`` 、 ``mmap_mode`` 、
        ``temp_folder`` 、 ``timeout`` 、 ``verbose`` 、 ``inner_max_num_threads`` 、
        ``backend_kwargs`` ；并行数和后端应分别通过对应公共参数传入。

    :type parallel_config: Optional[Dict[str, Any]]

    :param target: 目标变量列名，默认为'target'
    :type target: str
    :param exclude_cols: 默认值为 ``None`` 。需要排除的列名列表
    :type exclude_cols: Optional[List[str]]
    :param features: 参与挖掘的字段名或字段名列表，默认None（使用全部候选字段）
    :type features: FeatureNames
    :param feature_map: 默认值为 ``None`` 。字段名到字段含义的映射，用于规则报告展示
    :type feature_map: Optional[Dict[str, str]]
    :param method: 分箱方法，取值与 `OptimalBinning.VALID_METHODS` 完全一致，不支持别名。
        默认为'mdlp'

    :type method: str
    :param max_n_bins: 最大分箱数，默认20。同binning模块的max_n_bins
    :type max_n_bins: int
    :param min_n_bins: 最小分箱数，默认2。同binning模块的min_n_bins
    :type min_n_bins: int
    :param min_bin_size: 每箱最小样本数或占比，默认0.05

        - 如果 < 1, 表示占比 (如 0.05 表示 5%)

        - 如果 >= 1, 表示绝对数量

    :type min_bin_size: Union[float, int]
    :param max_bin_size: 每箱最大样本数或占比，默认None
    :type max_bin_size: Optional[Union[float, int]]
    :param monotonic: 坏样本率单调性约束，默认False

        - False: 不要求单调性

        - True 或 'auto': 自动检测并应用最佳单调方向

        - 'ascending': 强制坏样本率递增

        - 'descending': 强制坏样本率递减

        - 'peak': 允许单峰形态(先升后降)

        - 'valley': 允许单谷形态(先降后升)

    :type monotonic: Union[bool, str]
    :param min_chi2_threshold: 卡方分箱合并阈值，默认3.841 (p=0.05, df=1)
    :type min_chi2_threshold: float
    :param significance_level: 卡方显著性水平，默认0.05
    :type significance_level: float
    :param min_lift: 最小lift阈值，用于筛选规则，默认1.1
    :type min_lift: float
    :param min_samples: 最小样本数，默认10。同binning模块的约束
    :type min_samples: int
    :param special_codes: 特殊值列表，这些值会被单独处理，默认None
    :type special_codes: Optional[List]
    :param cat_cutoff: 类别型变量处理阈值，默认None
    :type cat_cutoff: Optional[Union[float, int]]
    :param random_state: 随机种子，默认None
    :type random_state: Optional[int]
    :param verbose: 是否输出详细信息，默认False
    :type verbose: Union[bool, int]
    :param binning_kwargs: 分箱方法的其他参数，通过**kwargs传入

    **参考样例**

    >>> miner = SingleFeatureRuleMiner(target='ISBAD', method='quantile', max_n_bins=20)  # 等频分箱：每箱样本数大致相等
    >>> miner.fit(df)
    >>> rules = miner.get_top_rules(top_n=10, metric='lift')  # 获取TOP10规则，按LIFT降序
    >>> miner = SingleFeatureRuleMiner(target='ISBAD', method='chi', max_n_bins=10, min_chi2_threshold=3.841)  # 卡方分箱：相近坏率的箱自动合并
    >>> miner.fit(df)
    >>> miner = SingleFeatureRuleMiner(target='ISBAD', method='best_iv', max_n_bins=5, monotonic=True)  # 最优IV分箱：自动选择IV最大且坏率单调的分箱方案
    >>> miner.fit(df)
    >>> feature_rules = miner.analyze_feature('age', max_n_bins=10)  # 分析单个特征的规则分布
    """

    VALID_METHODS = OptimalBinning.VALID_METHODS

    def __init__(
        self,
        target: str = "target",
        exclude_cols: Optional[List[str]] = None,
        method: str = "mdlp",
        max_n_bins: int = 10,
        min_n_bins: int = 2,
        min_bin_size: Union[float, int] = 0.01,
        max_bin_size: Optional[Union[float, int]] = None,
        monotonic: Union[bool, str] = False,
        min_chi2_threshold: float = 3.841,
        significance_level: float = 0.05,
        min_lift: float = 1.5,
        min_samples: int = 10,
        special_codes: Optional[List] = None,
        cat_cutoff: Optional[Union[float, int]] = None,
        random_state: Optional[int] = None,
        verbose: Union[bool, int] = False,
        n_jobs: Optional[Union[int, float]] = -1,
        parallel_backend: Optional[str] = None,
        parallel_config: Optional[Dict[str, Any]] = None,
        features: FeatureNames = None,
        feature_map: Optional[Dict[str, str]] = None,
        **binning_kwargs,
    ):
        super().__init__(
            target=target,
            exclude_cols=exclude_cols,
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
            parallel_config=parallel_config,
            features=features,
            feature_map=feature_map,
        )

        # 仅校验不归一化：sklearn clone 要求构造参数按对象原样保存，
        # 大小写/空白归一化推迟到 fit 时统一进行
        OptimalBinning.validate_method(method)
        self.method = method
        self.max_n_bins = max_n_bins
        self.min_n_bins = min_n_bins
        self.min_bin_size = min_bin_size
        self.max_bin_size = max_bin_size
        self.monotonic = monotonic
        self.min_chi2_threshold = min_chi2_threshold
        self.significance_level = significance_level
        self.min_lift = min_lift
        self.min_samples = min_samples
        self.special_codes = special_codes
        self.cat_cutoff = cat_cutoff
        self.random_state = random_state
        self.verbose = verbose
        self.binning_kwargs = binning_kwargs

        self.results_ = {}
        self.features_ = []
        self.numerical_features_ = []
        self.categorical_features_ = []
        self.overall_badrate_ = 0.0
        self._binning_instances_ = {}

    @analysis_inputs("X", roles=())
    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Optional[Union[pd.Series, np.ndarray]] = None,
        features: FeatureNames = None,
        **kwargs,
    ) -> "SingleFeatureRuleMiner":
        """拟合挖掘器.

        :param X: 训练数据，DataFrame或numpy数组
        :type X: Union[pd.DataFrame, np.ndarray]
        :param y: 默认值为 ``None`` 。目标变量（可选）
        :type y: Optional[Union[pd.Series, np.ndarray]]
        :param features: 默认值为 ``None`` 。本次拟合使用的字段名或字段名列表，优先于构造参数 ``features``
        :type features: FeatureNames
        :param kwargs: 额外参数，可覆盖初始化参数
        :return: self
        """
        # 在临时副本中完成本轮拟合，全部成功后再一次性提交状态。
        working = copy.copy(self)

        # 更新参数
        for key, value in kwargs.items():
            if hasattr(working, key):
                setattr(working, key, value)

        working.method = OptimalBinning.validate_method(working.method)

        features_explicit = features is not None or working.features is not None
        X, y = working._check_input_data(X, y, features=features)

        if y is None:
            raise ValueError("单特征规则挖掘需要目标变量y")

        working.X_ = X
        working.y_ = y

        # 分类特征
        working.numerical_features_ = working._get_numeric_features(X)
        working.categorical_features_ = working._get_categorical_features(X)
        working.features_ = list(X.columns) if features_explicit else working.numerical_features_ + working.categorical_features_

        # 计算整体坏账率
        working.overall_badrate_ = y.mean()

        # 分析所有特征
        tasks = [(working, feature) for feature in working.features_]
        has_parallel_children = _binning_has_parallel_children(working.method, working.binning_kwargs)
        analyzed = working._parallel_execute(
            _single_feature_worker,
            tasks,
            task_labels=working.features_,
            default_backend="threading",
            has_parallel_children=has_parallel_children,
            workload=_mining_workload(
                working.X_,
                len(tasks),
                operation="单特征规则挖掘",
                cost_per_item=16.0,
                has_parallel_children=has_parallel_children,
            ),
        )
        working.results_ = {feature: result for feature, result, _ in analyzed}
        working._binning_instances_ = {feature: binner for feature, _, binner in analyzed if binner is not None}

        working._is_fitted = True
        self._commit_fitted_state(working)
        return self

    def _analyze_feature(self, feature: str) -> Tuple[pd.DataFrame, Any]:
        """分析单个特征的不同阈值.

        :param feature: 特征名
        :return: (包含各阈值指标的DataFrame, 分箱器实例或None)
        """
        if feature in self.numerical_features_ and not pd.api.types.is_bool_dtype(self.X_[feature]):
            return self._analyze_numerical_feature(feature)
        else:
            return self._analyze_categorical_feature(feature), None

    def _get_binning_instance(self) -> Any:
        """获取分箱器实例.

        :return: hscredit分箱器实例
        """
        # 构建分箱器参数
        bin_params = {
            "target": self.target,
            "max_n_bins": self.max_n_bins,
            "min_n_bins": self.min_n_bins,
            "min_bin_size": self.min_bin_size,
            "max_bin_size": self.max_bin_size,
            "monotonic": self.monotonic,
            "special_codes": self.special_codes,
            "cat_cutoff": self.cat_cutoff,
            "random_state": self.random_state,
            "verbose": self.verbose,
            "n_jobs": -1,
            "parallel_backend": self.parallel_backend,
            "parallel_config": self.parallel_config,
            **self.binning_kwargs,
        }

        # 卡方分箱特殊参数
        if self.method == "chi":
            bin_params["min_chi2_threshold"] = self.min_chi2_threshold
            bin_params["significance_level"] = self.significance_level

        return OptimalBinning(method=self.method, **bin_params)

    def _analyze_numerical_feature(self, feature: str) -> Tuple[pd.DataFrame, Any]:
        """分析数值型特征.

        :param feature: 特征名
        :return: (各阈值指标DataFrame, 分箱器实例)
        """
        feature_values = self.X_[feature]
        valid_values = feature_values[feature_values.notna()]

        if len(valid_values) == 0:
            return pd.DataFrame([self._calculate_metrics(feature, None, "isna")]), None

        binner = self._get_binning_instance()
        X_feature = pd.DataFrame({feature: valid_values})
        y_valid = self.y_.iloc[np.flatnonzero(feature_values.notna().to_numpy())]
        if y_valid.nunique() < 2:
            # 高缺失字段的非缺失部分可能只有一种标签，无法拟合监督分箱。
            # 缺失与非缺失仍是可验证的候选规则，直接用完整样本计算其命中指标。
            candidates = [self._calculate_metrics(feature, None, "notna")]
            if feature_values.isna().any():
                candidates.append(self._calculate_metrics(feature, None, "isna"))
            return pd.DataFrame(candidates), None
        binner.fit(X_feature, y_valid)

        if hasattr(binner, "splits_") and feature in binner.splits_:
            thresholds = binner.splits_[feature]
        elif hasattr(binner, "bin_edges_"):
            thresholds = sorted(set(binner.bin_edges_))[1:-1]
        else:
            thresholds = self._get_quantile_thresholds(valid_values)[1:-1]

        if isinstance(thresholds, np.ndarray):
            thresholds = thresholds.tolist()
        thresholds = sorted({float(value) for value in thresholds if np.isfinite(value)})

        results = []
        for threshold in thresholds:
            results.append(self._calculate_metrics(feature, threshold, ">="))
            results.append(self._calculate_metrics(feature, threshold, "<="))

        if feature_values.isna().any():
            results.append(self._calculate_metrics(feature, None, "isna"))

        return pd.DataFrame(results), binner

    def _analyze_categorical_feature(self, feature: str) -> pd.DataFrame:
        """分析类别型特征.

        :param feature: 特征名
        :return: 各类别指标DataFrame
        """
        results = []

        feature_values = self.X_[feature].copy()

        value_counts = feature_values.value_counts(dropna=False)
        if self.cat_cutoff is not None:
            if self.cat_cutoff < 1:
                min_count = len(feature_values) * self.cat_cutoff
                valid_categories = value_counts[value_counts >= min_count].index
            else:
                valid_categories = value_counts.head(int(self.cat_cutoff)).index
        else:
            valid_categories = value_counts.index

        for category in valid_categories:
            if pd.isna(category):
                metric_row = self._calculate_metrics(feature, None, "isna")
            else:
                metric_row = self._calculate_metrics(feature, category, "==")
            if metric_row["selected_samples"] < self.min_samples:
                continue
            results.append(metric_row)

        return pd.DataFrame(results)

    def _get_quantile_thresholds(self, feature_values: pd.Series) -> List[float]:
        """使用等频分箱获取阈值.

        :param feature_values: 特征值
        :return: 阈值列表
        """
        n_unique = feature_values.nunique()
        n_bins = min(self.max_n_bins, n_unique)

        if n_bins < 2:
            return [feature_values.median()]

        discretizer = KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile")

        try:
            discretizer.fit(feature_values.values.reshape(-1, 1))
            thresholds = sorted(set(discretizer.bin_edges_[0]))
            return thresholds
        except Exception:
            return [feature_values.median()]

    def _calculate_metrics(
        self,
        feature: str,
        threshold: Any,
        operator: str,
    ) -> Dict:
        """计算单个条件的统计指标（支持缺失值规则）."""
        feature_values = self.X_[feature]
        target_values = self.y_

        if operator == ">=":
            mask = feature_values >= threshold
        elif operator == "<=":
            mask = feature_values <= threshold
        elif operator == "==":
            mask = feature_values == threshold
        elif operator == "isna":
            mask = feature_values.isna()
        elif operator == "notna":
            mask = feature_values.notna()
        else:
            raise ValueError(f"不支持的操作符: {operator}")

        total = len(target_values)
        selected_count = int(mask.sum())
        selected_bad = int(target_values[mask].sum())

        badrate = selected_bad / selected_count if selected_count > 0 else 0
        lift = calculate_lift(badrate, self.overall_badrate_)
        recall = selected_bad / target_values.sum() if target_values.sum() > 0 else 0
        precision = selected_bad / selected_count if selected_count > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        try:
            from ...core.metrics.classification import ks as ks_metric

            ks = ks_metric(target_values, mask.astype(int))
        except Exception:
            ks = np.nan

        return {
            "feature": feature,
            "threshold": threshold,
            "operator": operator,
            "total_samples": total,
            "selected_samples": selected_count,
            "命中样本占比": selected_count / total if total > 0 else 0,
            "total_bad": int(target_values.sum()),
            "selected_bad": selected_bad,
            "badrate": badrate,
            "total_badrate": self.overall_badrate_,
            "lift": lift,
            "recall": recall,
            "precision": precision,
            "f1": f1,
            "ks": ks,
        }

    def get_top_rules(
        self,
        top_n: int = 10,
        metric: str = "lift",
        feature: Optional[str] = None,
        min_lift: Optional[float] = None,
        min_samples: Optional[int] = None,
        ascending: bool = False,
        datasets: Optional[pd.DataFrame] = None,
        target: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取Top规则（使用Rule.expr与Rule.report命中结果，支持缺失值规则）.

        :param top_n: 最多选取的候选规则数。 默认 ``10``。
        :param metric: 排序指标，可用 lift、badrate、sample_ratio、selected_samples 等候选表指标。 默认 ``'lift'``。
        :param feature: 限定一个已分析特征；None 汇总所有特征。 默认 ``None``。
        :param min_lift: 候选规则最小 LIFT；None 使用构造参数 min_lift。 默认 ``None``。
        :param min_samples: 候选规则最小命中样本数；None 使用构造参数 min_samples。 默认 ``None``。
        :param ascending: 是否升序排列；False 优先返回指标值较大的规则。 默认 ``False``。
        :param datasets: 用于 Rule.report 重新评估的数据；None 使用拟合时保存的数据和标签。 默认 ``None``。
        :param target: 评估数据中的标签列名；None 使用构造参数 target。 默认 ``None``。
        :return: 规则明细 DataFrame，包含规则表达式、命中指标及规则报告。
        """
        self._check_fitted()

        min_lift = self.min_lift if min_lift is None else min_lift
        min_samples = self.min_samples if min_samples is None else min_samples

        if feature is not None:
            if feature not in self.results_:
                raise ValueError(f"特征 '{feature}' 未被分析")
            all_rules = self.results_[feature].copy()
        else:
            if not self.results_:
                return pd.DataFrame()
            all_rules = pd.concat(self.results_.values(), ignore_index=True)

        if all_rules.empty:
            return pd.DataFrame()

        all_rules = all_rules[all_rules["lift"] >= min_lift]
        all_rules = all_rules[all_rules["selected_samples"] >= min_samples]
        if all_rules.empty:
            return pd.DataFrame()

        if metric in all_rules.columns:
            all_rules = all_rules.sort_values(by=metric, ascending=ascending)

        target_col = target or self.target
        if datasets is None:
            datasets = self.X_.copy()
            datasets[target_col] = self.y_.values

        rows = []
        feature_map = resolve_feature_map(self.feature_map)
        for _, row in all_rules.head(top_n).iterrows():
            feature_name = row["feature"]
            operator = row["operator"]
            threshold = row["threshold"]
            feature_expr = field_expression(feature_name)

            if operator == "isna":
                expr = f"{feature_expr}.isna()"
            elif operator == "notna":
                expr = f"{feature_expr}.notna()"
            else:
                expr = f"{feature_expr} {operator} {value_expression(threshold)}"

            rule = Rule(expr=expr, name=expr, description=expr, weight=1.0)
            report_df = rule.report(datasets=datasets, target=target_col)
            hit_rows = report_df[report_df["分箱"] == "命中"] if "分箱" in report_df.columns else pd.DataFrame()
            hit = hit_rows.iloc[0].to_dict() if not hit_rows.empty else {}

            report_row = {
                "规则表达式": rule.expr,
                "规则名称": rule.name,
                "命中样本数": hit.get("样本总数"),
                "命中样本占比": hit.get("样本占比"),
                "命中坏样本数": hit.get("坏样本数"),
                "命中坏样本率": hit.get("坏样本率"),
                "命中LIFT值": hit.get("LIFT值"),
                "坏账改善": hit.get("坏账改善"),
                "规则报告": report_df,
            }
            if feature_map is not None:
                report_row = {
                    "入参字段": feature_name,
                    "字段含义": feature_map.get(feature_name, ""),
                    **report_row,
                }
            rows.append(report_row)

        result_df = pd.DataFrame(rows)
        if not result_df.empty:
            sort_map = {
                "lift": "命中LIFT值",
                "badrate": "命中坏样本率",
                "sample_ratio": "命中样本占比",
                "selected_samples": "命中样本数",
            }
            sort_col = sort_map.get(metric, metric)
            if sort_col in result_df.columns:
                result_df = result_df.sort_values(sort_col, ascending=ascending).reset_index(drop=True)
        return result_df

    def get_rules(
        self,
        min_lift: Optional[float] = None,
        min_samples: Optional[int] = None,
        target: Optional[str] = None,
        datasets: Optional[pd.DataFrame] = None,
        sort_by: str = "lift",
        ascending: bool = False,
        top_n: int = 10000,
    ) -> List[Rule]:
        """获取挖掘规则（只使用Rule.expr，并基于Rule.report命中结果）.

        :param min_lift: 候选规则最小 LIFT；None 使用构造参数 min_lift。 默认 ``None``。
        :param min_samples: 候选规则最小命中样本数；None 使用构造参数 min_samples。 默认 ``None``。
        :param target: 评估数据中的标签列名；None 使用构造参数 target。 默认 ``None``。
        :param datasets: 用于 Rule.report 重新评估的数据；None 使用拟合时保存的数据和标签。 默认 ``None``。
        :param sort_by: 排序指标，可用 lift、badrate、sample_ratio、selected_samples 等候选表指标。 默认 ``'lift'``。
        :param ascending: 是否升序排列；False 优先返回指标值较大的规则。 默认 ``False``。
        :param top_n: 最多选取的候选规则数。 默认 ``10000``。
        :return: Rule 对象列表，每个对象的 metadata_ 包含命中指标及规则报告；无符合条件规则时为空列表。
        """
        rules_df = self.get_top_rules(
            top_n=top_n,
            metric=sort_by,
            min_lift=min_lift,
            min_samples=min_samples,
            ascending=ascending,
            datasets=datasets,
            target=target,
        )

        if rules_df.empty:
            return []

        target_col = target or self.target
        if datasets is None:
            datasets = self.X_.copy()
            datasets[target_col] = self.y_.values

        rule_objects = []
        for _, row in rules_df.iterrows():
            expr = row["规则表达式"]
            rule = Rule(expr=expr, name=row.get("规则名称", expr), description=expr, weight=1.0)
            rule.artifact_ = RuleArtifact(expr, target_spec={"目标列": target_col})
            report_df = row["规则报告"]
            hit_rows = report_df[report_df["分箱"] == "命中"] if "分箱" in report_df.columns else pd.DataFrame()
            hit = hit_rows.iloc[0].to_dict() if not hit_rows.empty else {}
            metadata = {
                "规则表达式": rule.expr,
                "规则报告": report_df,
                "命中样本数": hit.get("样本总数"),
                "命中样本占比": hit.get("样本占比"),
                "命中坏样本数": hit.get("坏样本数"),
                "命中坏样本率": hit.get("坏样本率"),
                "命中LIFT值": hit.get("LIFT值"),
                "坏账改善": hit.get("坏账改善"),
            }
            if "入参字段" in row:
                metadata.update({"入参字段": row["入参字段"], "字段含义": row["字段含义"]})
            rule.metadata_ = metadata
            rule.metric_score_ = metadata.get("命中LIFT值", 0)
            rule_objects.append(rule)

        return rule_objects

    def get_rule_objects(
        self,
        min_lift: Optional[float] = None,
        min_samples: Optional[int] = None,
        target: Optional[str] = None,
        datasets: Optional[pd.DataFrame] = None,
        sort_by: str = "lift",
        ascending: bool = False,
        top_n: int = 10000,
    ) -> List[Rule]:
        """获取Rule对象列表（与get_rules保持一致）.

        :param min_lift: 候选规则最小 LIFT；None 使用构造参数 min_lift。 默认 ``None``。
        :param min_samples: 候选规则最小命中样本数；None 使用构造参数 min_samples。 默认 ``None``。
        :param target: 评估数据中的标签列名；None 使用构造参数 target。 默认 ``None``。
        :param datasets: 用于 Rule.report 重新评估的数据；None 使用拟合时保存的数据和标签。 默认 ``None``。
        :param sort_by: 排序指标，可用 lift、badrate、sample_ratio、selected_samples 等候选表指标。 默认 ``'lift'``。
        :param ascending: 是否升序排列；False 优先返回指标值较大的规则。 默认 ``False``。
        :param top_n: 最多选取的候选规则数。 默认 ``10000``。
        :return: Rule 对象列表，每个对象的 metadata_ 包含命中指标及规则报告；无符合条件规则时为空列表。
        """
        return self.get_rules(
            min_lift=min_lift,
            min_samples=min_samples,
            target=target,
            datasets=datasets,
            sort_by=sort_by,
            ascending=ascending,
            top_n=top_n,
        )

    def analyze_feature(self, feature: str, max_n_bins: Optional[int] = None, **kwargs) -> pd.DataFrame:
        """分析单个特征.

        :param feature: 特征名
        :type feature: str
        :param max_n_bins: 默认值为 ``None`` 。分箱数量（None则使用初始化参数）
        :type max_n_bins: Optional[int]
        :param kwargs: 其他覆盖参数
        :return: 各阈值指标DataFrame
        """
        self._check_fitted()

        if feature not in self.X_.columns:
            raise ValueError(f"特征 '{feature}' 不存在")

        # 临时修改参数
        orig_max_n_bins = self.max_n_bins
        if max_n_bins is not None:
            self.max_n_bins = max_n_bins

        # 应用其他覆盖参数
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, f"_{key}_backup", getattr(self, key))
                setattr(self, key, value)

        result, _ = self._analyze_feature(feature)

        # 恢复参数
        self.max_n_bins = orig_max_n_bins
        for key in kwargs.keys():
            backup_key = f"_{key}_backup"
            if hasattr(self, backup_key):
                setattr(self, key, getattr(self, backup_key))
                delattr(self, backup_key)

        return result

    def get_feature_summary(self) -> pd.DataFrame:
        """获取特征分析摘要.

        :return: 各特征的统计摘要
        """
        self._check_fitted()

        summaries = []
        feature_map = resolve_feature_map(self.feature_map)
        for feature, df in self.results_.items():
            if df.empty:
                continue

            best_idx = df["lift"].idxmax()
            best = df.loc[best_idx]

            summary = {
                "feature": feature,
                "max_lift": df["lift"].max(),
                "max_ks": df["ks"].max() if "ks" in df.columns else np.nan,
                "best_threshold": best["threshold"],
                "best_operator": best["operator"],
                "best_badrate": best["badrate"],
                "n_candidates": len(df),
            }
            if feature_map is not None:
                summary = {
                    "feature": summary.pop("feature"),
                    "入参字段": feature,
                    "字段含义": feature_map.get(feature, ""),
                    **summary,
                }
            summaries.append(summary)

        return pd.DataFrame(summaries).sort_values("max_lift", ascending=False)

    def _check_fitted(self):
        """检查是否已拟合."""
        if not self._is_fitted:
            raise RuntimeError("请先调用fit()方法")

    def get_binning_table(self, feature: str) -> Optional[pd.DataFrame]:
        """获取特征的分箱统计表（如果使用了hscredit分箱方法）.

        :param feature: 特征名
        :type feature: str
        :return: 分箱统计表或None
        """
        self._check_fitted()

        if feature not in self._binning_instances_:
            return None

        binner = self._binning_instances_[feature]
        if hasattr(binner, "get_bin_table"):
            return binner.get_bin_table(feature)
        elif hasattr(binner, "bin_tables_") and feature in binner.bin_tables_:
            return binner.bin_tables_[feature]

        return None

    def plot_feature_analysis(
        self,
        feature: str,
        metric: str = "lift",
        figsize: Tuple[int, int] = (12, 6),
        title: Optional[str] = None,
        save: Optional[str] = None,
        *,
        dpi: int = 240,
    ):
        """绘制特征分析图.

        :param dpi: 默认值为 ``240`` 。保存图片的分辨率（每英寸点数）；仅在保存图片时影响输出文件的像素尺寸
        :type dpi: int

        :param feature: 特征名
        :type feature: str
        :param metric: 默认值为 ``'lift'`` 。可视化指标
        :type metric: str
        :param figsize: 默认值为 ``(12, 6)`` 。图大小
        :type figsize: Tuple[int, int]
        :param title: 默认值为 ``None`` 。自定义标题
        :type title: Optional[str]
        :param save: 默认值为 ``None`` 。保存路径
        :type save: Optional[str]
        :return: matplotlib.pyplot对象
        """
        from ...core.viz.style import apply_axis_grid

        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError("需要安装matplotlib: pip install matplotlib")

        from ...core.viz.utils import DEFAULT_COLORS, setup_axis_style

        self._check_fitted()

        df = self.analyze_feature(feature)
        if df.empty:
            raise ValueError(f"特征 '{feature}' 无有效分析结果")

        fig, ax = plt.subplots(figsize=figsize)

        # 分别绘制>=和<=两种情况
        colors = DEFAULT_COLORS[:2]
        for i, operator in enumerate([">=", "<="]):
            subset = df[df["operator"] == operator]
            if not subset.empty:
                ax.plot(
                    subset["threshold"],
                    subset[metric],
                    label=f"{operator}",
                    marker="o",
                    markersize=5,
                    color=colors[i % len(colors)],
                )

        # 设置样式
        setup_axis_style(ax)

        plot_title = title or f"特征 {feature} - {metric.upper()} 分析"
        ax.set_title(plot_title)
        ax.set_xlabel(f"{feature} 阈值")
        ax.set_ylabel(metric.upper())
        apply_axis_grid(ax, alpha=0.3)
        ax.legend()

        plt.tight_layout()

        if save:
            fig.savefig(save, dpi=dpi, bbox_inches="tight")

        return fig
