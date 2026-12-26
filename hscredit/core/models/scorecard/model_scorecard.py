# -*- coding: utf-8 -*-
"""通用模型评分卡模块.

将**任意输出概率的模型**（逻辑回归、sklearn 分类器、LightGBM、XGBoost、
CatBoost、NGBoost、TabNet/Net 等）转换为评分卡式的信用/欺诈评分。

**与 ScoreCard 的区别**

| 维度 | ScoreCard | ProbabilityScoreCard |
|------|-----------|----------------------|
| 输入模型 | 仅逻辑回归（WOE 线性） | 任意含 ``predict_proba`` 的模型 |
| 评分方式 | 分箱 + WOE 线性加权（可输出分箱分数表） | 概率 → 标准评分卡/线性/分位数/BoxCox 映射 |
| 适用 | 监管报送、可解释评分卡 | 树模型/神经网络等黑盒模型评分落地 |

**核心能力**

- 任意概率转评分（复用 :class:`ScoreTransformer`，支持 standard/linear/quantile/boxcox）
- 支持 LR / sklearn / LightGBM / XGBoost / CatBoost / NGBoost / Net 等模型
- 模型报告输出（report 为评分-坏率对照表；model_report 为当前评分卡的完整模型报告）
- 评分转换、基础参数信息留存、输出转换公式
- 持久化与离线模型加载（复用 ``hscredit.utils.io``）

**使用示例**

    >>> from hscredit.core.models import LightGBM
    >>> from hscredit.core.models.scorecard import ProbabilityScoreCard
    >>>
    >>> model = LightGBM()
    >>> card = ProbabilityScoreCard(
    ...     model=model, method='standard',
    ...     base_odds=0.05, base_score=600, pdo=20,
    ... )
    >>> card.fit(X_train, y_train)        # 自动训练底层模型并拟合评分映射
    >>> scores = card.predict_score(X_test)
    >>> card.score_formula()              # 输出转换公式
    >>> card.report(X_test, y_test)       # 评分-坏率对照表
    >>> card.save('model_scorecard.pkl')  # 持久化
    >>> card2 = ProbabilityScoreCard.load('model_scorecard.pkl')
"""

import logging
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from ....exceptions import NotFittedError, ValidationError
from ....utils.serialization import ArtifactSerializableMixin
from .._contracts import (
    ExtraParamsMixin,
    align_model_features,
    extract_target,
    is_model_fitted,
    positive_class_index,
    positive_probability,
    record_feature_schema,
    route_sample_weight,
    validate_labels,
    validate_probability_matrix,
    validate_sample_weight,
)
from .._lifecycle import record_training
from .._workflow import ModelWorkflowMixin, prepare_eval_sets, record_eval_results
from .score_transformer import ScoreTransformer

logger = logging.getLogger(__name__)


def _score_bad_rate_table(scores, y, *, max_n_bins=10, method="quantile", score_decimal=4, numeric=False, return_codes=False, classes=(0, 1), positive_class=1):
    """两类评分卡共用的分档统计。codes 是每条原始记录对应的表行位置。"""
    from ...binning import QuantileBinning, UniformBinning
    from ...metrics import compute_bin_stats

    if method not in ("quantile", "uniform"):
        raise ValueError("评分分箱 method 只支持 quantile 或 uniform")
    if isinstance(max_n_bins, (bool, np.bool_)) or not isinstance(max_n_bins, (int, np.integer)) or max_n_bins < 1:
        raise ValueError("max_n_bins 必须为正整数")
    if isinstance(score_decimal, (bool, np.bool_)) or not isinstance(score_decimal, (int, np.integer)) or score_decimal < 0:
        raise ValueError("score_decimal 必须为非负整数")
    if np.iscomplexobj(scores):
        raise ValueError("评分必须是有限实数")
    try:
        scores = np.asarray(scores, dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError("评分必须是有限实数") from exc
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("评分必须是一维有限实数数组")
    columns = ["评分区间", "样本数"]
    if y is not None:
        if np.ndim(y) != 1 or len(y) != len(scores):
            raise ValueError("标签必须是一维且与评分等长")
        columns.extend(["坏样本数", "坏样本率", "好样本数", "Odds", "累计好样本占比", "累计坏样本占比", "KS"])
    if not len(scores):
        table = pd.DataFrame(columns=columns)
        return (table, np.array([], dtype=int)) if return_codes else table
    if y is not None:
        labels = validate_labels(y, classes=classes, require_both=False)
        positive = classes[positive_class_index(classes, positive_class)]
        y = (labels == positive).astype(int)
    if scores.min() == scores.max():
        codes = np.zeros(len(scores), dtype=int)
        captions = [f"[{scores[0]:.{score_decimal}f}, {scores[0]:.{score_decimal}f}]"]
    else:
        binner_type = QuantileBinning if method == "quantile" else UniformBinning
        binner = binner_type(max_n_bins=int(max_n_bins), min_n_bins=1, min_bin_size=None, force_numerical=True, n_jobs=1)
        frame = pd.DataFrame({"评分": scores})
        # 两种无监督分箱均不依赖标签。无标签或单类时，交替标签只满足 fit 的二分类输入约定；
        # 丢弃辅助统计，所有展示指标均按真实标签重算。
        fit_labels = y if y is not None and np.unique(y).size == 2 else np.arange(len(scores)) % 2
        indices = binner.fit_transform(frame, fit_labels)["评分"].to_numpy()
        occupied, codes = np.unique(indices, return_inverse=True)
        cuts = [f"{value:.{score_decimal}f}" for value in binner.splits_["评分"]]
        bounds = ["-inf", *cuts, "+inf"]
        captions = [f"{'(' if code == 0 else '['}{bounds[code]}, {bounds[code + 1]})" for code in occupied]
    if y is None:
        table = pd.DataFrame({"评分区间": captions, "样本数": np.bincount(codes)})
    else:
        table = compute_bin_stats(codes, y, round_digits=False).rename(columns={"样本总数": "样本数", "分档KS值": "KS"})
        table["评分区间"] = captions
        table["Odds"] = table["好样本数"] / table["坏样本数"].replace(0, np.nan)
        for label in ("好", "坏"):
            total = table[f"{label}样本数"].sum()
            table[f"累计{label}样本占比"] = table[f"累积{label}样本数"] / total if total else 0.0
        if not numeric:
            table["坏样本率"] = table["坏样本率"].map("{:.2%}".format)
            table["Odds"] = table["Odds"].fillna(np.inf).map("{:.2f}".format)
            table["KS"] = table["KS"].map("{:.4f}".format)
        table = table[columns]
    return (table, codes) if return_codes else table


class ProbabilityScoreCard(ExtraParamsMixin, ModelWorkflowMixin, ArtifactSerializableMixin, BaseEstimator):
    """通用模型评分卡（概率 → 评分）.

    将任意含 ``predict_proba`` 的模型输出的概率，通过  :class:`ScoreTransformer`
    转换为评分。兼容 sklearn 与 scorecardpipeline 双 API 风格。

    **参数**

    :param model: 默认值为 ``None`` 。含 ``predict_proba`` 的模型实例，可选

        - 若为已训练模型， ``fit`` 时不会重复训练（除非 ``prefit=False`` ）

        - 若为未训练模型， ``fit`` 时会先用 ``(X, y)`` 训练底层模型

        - 若为 None， ``fit`` 时必须通过 ``proba`` 直接传入概率（纯概率转评分）

    :type model: Optional[Any]
    :param method: 概率转评分方法，默认 'standard'，可选 'standard'/'linear'/'quantile'/'boxcox'
    :type method: str
    :param lower: 评分下界，默认 None
    :type lower: Optional[float]
    :param upper: 评分上界，默认 None
    :type upper: Optional[float]
    :param direction: 评分方向，默认 'descending'（信用分：概率越高分越低）
    :type direction: str
    :param base_odds: 基准坏好比 p/(1-p)（standard 方法），默认0.05，不是坏样本率；
        5%坏样本率应传 0.05/0.95。

    :type base_odds: float
    :param base_score: 基准分数（standard 方法），默认 600
    :type base_score: float
    :param pdo: Point of Double Odds（standard 方法），默认 20
    :type pdo: float
    :param rate: 倍率（standard 方法），默认 2
    :type rate: float
    :param decimal: 评分精度（小数位数），默认 0
    :type decimal: int
    :param clip: 是否截断到 [lower, upper]，默认 True
    :type clip: bool
    :param prefit: 是否将 model 视为已训练（跳过训练），默认 None（直接 fit 自动检测；ModelTuner 搜索时重训底层模型，只有显式 True 冻结）
    :type prefit: Optional[bool]
    :param target: 目标列名，默认 'target'（用于从 DataFrame 提取 y）
    :type target: str
    :param verbose: 是否输出详细信息，默认 False
    :type verbose: bool
    :param positive_class: 坏样本类别，默认 1；None 时沿用基础模型第 2 列的类别。
    :type positive_class: Optional[Any]
    :param kwargs: 透传给 ScoreTransformer 的其他参数（如 n_quantiles、lmbda）

    **属性**

    :ivar model_: 实际使用的（已训练）模型
    :ivar transformer_: 已拟合的 ScoreTransformer
    :ivar A_/B_: 标准评分卡刻度参数（method='standard' 时可用）
    :ivar feature_names_in_: 训练特征名（DataFrame 输入时）

    **参数补充**

    :param history_policy: summary/diagnostics/full，默认 summary；控制原始参数保留范围，数值学习曲线均完整保留。
    :type history_policy: str
    :param max_history: 最多保留的拟合历史条数，默认20；被移除的训练修订不能再查询。
    :type max_history: int
    """

    artifact_kind = "评分卡"

    def __init__(
        self,
        model: Optional[Any] = None,
        method: str = "standard",
        lower: Optional[float] = None,
        upper: Optional[float] = None,
        direction: str = "descending",
        base_odds: float = 0.05,
        base_score: float = 600,
        pdo: float = 20,
        rate: float = 2,
        decimal: int = 0,
        clip: bool = True,
        prefit: Optional[bool] = None,
        target: str = "target",
        verbose: bool = False,
        positive_class: Optional[Any] = 1,
        history_policy: str = "summary",
        max_history: int = 20,
        **kwargs,
    ):
        self.model = model
        self.method = method
        self.lower = lower
        self.upper = upper
        self.direction = direction
        self.base_odds = base_odds
        self.base_score = base_score
        self.pdo = pdo
        self.rate = rate
        self.decimal = decimal
        self.clip = clip
        self.prefit = prefit
        self.target = target
        self.verbose = verbose
        self.positive_class = positive_class
        self.history_policy = history_policy
        self.max_history = max_history
        self.kwargs = kwargs

        self._is_fitted = False

    # ==================== 内部工具 ====================

    @staticmethod
    def _is_model_fitted(model: Any) -> bool:
        """判断模型是否已训练."""
        return is_model_fitted(model)

    def _positive_proba(self, proba: np.ndarray) -> np.ndarray:
        """从 predict_proba 输出中提取正类（坏样本）概率."""
        model = getattr(self, "model_", None)
        if model is None:
            model = self.model
        return positive_probability(proba, getattr(model, "classes_", None), getattr(self, "positive_class", None))

    def _model_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """通过底层模型计算正类概率."""
        model = self.model_ if getattr(self, "model_", None) is not None else self.model
        if model is None:
            raise NotFittedError("未配置 model，无法从 X 计算概率，请改用 proba 参数")
        if not hasattr(model, "predict_proba"):
            raise ValidationError(f"模型 {type(model).__name__} 不含 predict_proba 方法，无法转换为评分")
        X = align_model_features(self, X)
        return positive_probability(model.predict_proba(X), getattr(model, "classes_", [0, 1]), getattr(self, "positive_class", None), n_samples=np.shape(X)[0])

    def _build_transformer(self) -> ScoreTransformer:
        """根据当前参数构建 ScoreTransformer."""
        params: Dict[str, Any] = {}
        # standard 方法透传刻度参数
        if self.method == "standard":
            params.update(
                base_odds=self.base_odds,
                base_score=self.base_score,
                pdo=self.pdo,
                rate=self.rate,
            )
        params.update(self.kwargs)
        return ScoreTransformer(
            method=self.method,
            lower=self.lower,
            upper=self.upper,
            direction=self.direction,
            decimal=self.decimal,
            clip=self.clip,
            target=self.target,
            **params,
        )

    def _check_fitted(self) -> None:
        """检查评分卡是否已拟合."""
        if not getattr(self, "_is_fitted", False):
            raise NotFittedError("ProbabilityScoreCard 尚未拟合，请先调用 fit()")

    # ==================== 训练 ====================

    def __sklearn_is_fitted__(self):
        return bool(getattr(self, "_is_fitted", False))

    @record_training
    def fit(
        self,
        X: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        y: Optional[Union[pd.Series, np.ndarray]] = None,
        sample_weight: Optional[np.ndarray] = None,
        proba: Optional[Union[np.ndarray, pd.Series]] = None,
        eval_set=None,
        eval_metric=None,
        eval_sample_weight=None,
    ) -> "ProbabilityScoreCard":
        """拟合通用模型评分卡.

        三种使用方式:

        1. 训练底层模型并拟合评分映射::

            card = ProbabilityScoreCard(model=LightGBM())
            card.fit(X_train, y_train)

        2. 复用已训练模型，仅拟合评分映射::

            card = ProbabilityScoreCard(model=trained_model, prefit=True)
            card.fit(X_train, y_train)

        3. 纯概率转评分（无模型）::

            card = ProbabilityScoreCard(model=None)
            card.fit(proba=train_proba)

        :param X: 默认值为 ``None`` 。特征矩阵；若 y 为 None 且 init 指定了 target，则从 X 提取 y
        :type X: Optional[Union[pd.DataFrame, np.ndarray]]
        :param y: 默认值为 ``None`` 。目标变量，可选
        :type y: Optional[Union[pd.Series, np.ndarray]]
        :param sample_weight: 默认值为 ``None`` 。样本权重，可选（训练底层模型时使用）
        :type sample_weight: Optional[np.ndarray]
        :param proba: 默认值为 ``None`` 。直接传入训练集正类概率（无模型时使用），可选
        :type proba: Optional[Union[np.ndarray, pd.Series]]
        :param eval_set: 默认值为 ``None`` 。评估集，可传 (X, y)、[(X, y)]、具名字典、单个含 target 的 DataFrame 或 DataFrame 列表；名称与顺序保留
        :param eval_metric: 默认值为 ``None`` 。最终验证指标，支持名称、get_metric(...) / loss.metric(...) 对象或列表；不会替换模型训练目标
        :param eval_sample_weight: 默认值为 ``None`` 。评估权重；单集可传一维数组，多集使用 {数据集名称: 权重} 字典。None 为等权
        :return: self

        **参考样例**

        >>> from hscredit import ProbabilityScoreCard
        >>> card = ProbabilityScoreCard(model=model, prefit=True).fit(X_train, y_train,
        ...     eval_set={'测试': (X_test, y_test)}, eval_metric=['auc', 'ks'])
        >>> scores = card.predict_score(X_test)
        """
        eval_set = prepare_eval_sets(self, eval_set)
        if eval_set and self.model is None:
            raise ValidationError("纯概率评分转换没有特征模型；请对输入概率使用 get_metric(...)(y, proba)")
        if X is not None:
            X, y = extract_target(X, y, self.target, require_y=False)
            record_feature_schema(self, X)
            sample_weight = validate_sample_weight(sample_weight, X.shape[0])

        # 1. 确定训练概率
        if proba is not None:
            train_proba = self._positive_proba(np.asarray(proba))
            self.model_ = self.model  # 可能为 None
        else:
            if self.model is None:
                raise ValidationError("model 为 None 时必须通过 proba 参数传入训练概率")
            if X is None:
                raise ValidationError("必须提供 X（用于模型预测概率）或 proba")

            prefit = self.prefit
            if prefit is None:
                prefit = self._is_model_fitted(self.model)

            self.model_ = self.model
            if not prefit:
                if y is None:
                    raise ValidationError("底层模型未训练，fit 需要提供 y 进行训练")
                if self.verbose:
                    logger.info("训练底层模型: %s", type(self.model_).__name__)
                fit_params = route_sample_weight(self.model_, {}, sample_weight)
                self.model_.fit(X, y, **fit_params)
            elif self.verbose:
                logger.info("复用已训练模型: %s", type(self.model_).__name__)

            train_proba = self._model_proba(X)

        # 2. 拟合评分转换器
        self.transformer_ = self._build_transformer()
        self.transformer_.fit(train_proba)

        # 3. 留存刻度参数
        self.A_ = getattr(self.transformer_.transformer_, "A_", None)
        self.B_ = getattr(self.transformer_.transformer_, "B_", None)
        self.direction_ = self.transformer_.direction_

        self._is_fitted = True
        if self.model_ is not None:
            self.classes_ = np.asarray(getattr(self.model_, "classes_", [0, 1]))
            self.positive_class_ = self.classes_[positive_class_index(self.classes_, self.positive_class)]
        self.transformation_summary_ = self.get_params_info()
        record_eval_results(self, eval_set, metrics=eval_metric, eval_sample_weight=eval_sample_weight)
        return self

    # ==================== 预测 ====================

    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """预测概率（透传底层模型的 predict_proba，返回二维概率矩阵）."""
        self._check_fitted()
        model = self.model_ if getattr(self, "model_", None) is not None else self.model
        if model is None or not hasattr(model, "predict_proba"):
            raise NotFittedError("当前评分卡无底层模型，无法 predict_proba，请使用 predict_score(proba=...)")
        X = align_model_features(self, X)
        return validate_probability_matrix(model.predict_proba(X), classes=getattr(self, "classes_", None), n_samples=np.shape(X)[0])

    def predict_score(
        self,
        X: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        proba: Optional[Union[np.ndarray, pd.Series]] = None,
    ) -> np.ndarray:
        """预测评分.

        :param X: 默认值为 ``None`` 。特征矩阵（通过底层模型计算概率）
        :type X: Optional[Union[pd.DataFrame, np.ndarray]]
        :param proba: 默认值为 ``None`` 。直接传入正类概率
        :type proba: Optional[Union[np.ndarray, pd.Series]]
        :return: 评分数组（已截断、四舍五入）
        """
        self._check_fitted()

        if proba is None:
            if X is None:
                raise ValidationError("必须提供 X 或 proba 参数之一")
            proba = self._model_proba(X)
        else:
            proba = self._positive_proba(np.asarray(proba))

        return self.transformer_.predict(proba)

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """预测评分（与 predict_score 一致，保持评分卡模块语义）."""
        return self.predict_score(X)

    def transform(self, proba: Union[np.ndarray, pd.Series]) -> np.ndarray:
        """将概率转换为评分（原始值，不截断/四舍五入）."""
        self._check_fitted()
        return self.transformer_.transform(self._positive_proba(np.asarray(proba)))

    def inverse_transform(self, scores: Union[np.ndarray, pd.Series]) -> np.ndarray:
        """将评分反向转换为概率（近似）."""
        self._check_fitted()
        return self.transformer_.inverse_transform(scores)

    # ==================== 公式 / 参数 / 报告 ====================

    def score_formula(self, decimal: int = 4) -> Dict[str, Any]:
        """输出概率→评分的转换公式."""
        self._check_fitted()
        formula = self.transformer_.score_formula(decimal=decimal)
        formula["模型"] = type(self.model_).__name__ if getattr(self, "model_", None) is not None else None
        return formula

    def get_params_info(self) -> Dict[str, Any]:
        """获取评分卡基础参数信息（用于留存/复核）."""
        self._check_fitted()
        return {
            "模型类型": type(self.model_).__name__ if getattr(self, "model_", None) is not None else None,
            "转换方法": self.method,
            "评分方向": getattr(self, "direction_", self.direction),
            "lower": self.lower,
            "upper": self.upper,
            "base_odds": self.base_odds,
            "base_score": self.base_score,
            "pdo": self.pdo,
            "rate": self.rate,
            "A": None if self.A_ is None else round(float(self.A_), 4),
            "B": None if self.B_ is None else round(float(self.B_), 4),
            "特征数": len(getattr(self, "feature_names_in_", []) or []) or None,
        }

    def score_to_bad_rate_table(
        self,
        scores: Optional[np.ndarray] = None,
        y: Optional[Union[np.ndarray, pd.Series]] = None,
        X: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        max_n_bins: int = 10,
        method: str = "quantile",
        *,
        numeric: bool = False,
    ) -> pd.DataFrame:
        """生成评分区间与坏样本率/odds/KS 的对照表.

        :param scores: 默认值为 ``None`` 。评分数组；为 None 时通过 X 计算
        :type scores: Optional[np.ndarray]
        :param y: 默认值为 ``None`` 。真实标签；显式标签优先，未传时从 X 提取 target。坏样本由 positive_class 指定。
        :type y: Optional[Union[np.ndarray, pd.Series]]
        :param X: 默认值为 ``None`` 。特征矩阵（scores 为 None 时用于计算评分）
        :type X: Optional[Union[pd.DataFrame, np.ndarray]]
        :param max_n_bins: 分箱数，默认 10
        :type max_n_bins: int
        :param method: 默认值为 ``'quantile'`` 。分箱方式，'quantile'（等频）或 'uniform'（等宽）
        :type method: str
        :param numeric: True 保留原始数值精度；默认 False 保留百分比和 Odds 的展示格式。
        :return: 中文列名的评分-坏率对照表
        """
        self._check_fitted()
        if X is not None:
            X, y = extract_target(X, y, self.target, require_y=False)
        if scores is None:
            if X is None:
                raise ValidationError("必须提供 scores 或 X 参数之一")
            scores = self.predict_score(X)
        table = _score_bad_rate_table(
            scores,
            y,
            max_n_bins=max_n_bins,
            method=method,
            score_decimal=2,
            numeric=numeric,
            classes=getattr(self, "classes_", [0, 1]),
            positive_class=getattr(self, "positive_class", None),
        )
        if y is None:
            return table
        table = table.rename(columns={"Odds": "Odds(好:坏)"})
        if not numeric:
            table["KS"] = table["KS"].astype(float)
        return table[["评分区间", "样本数", "坏样本数", "好样本数", "坏样本率", "Odds(好:坏)", "KS"]]

    def report(
        self,
        X: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        y: Optional[Union[np.ndarray, pd.Series]] = None,
        scores: Optional[np.ndarray] = None,
        max_n_bins: int = 10,
        method: str = "quantile",
    ) -> pd.DataFrame:
        """生成评分维度报告（评分-坏率对照表）.

        统一返回评分区间与坏样本率/odds/KS 的对照表。如需底层模型的多 Sheet
        风控报告，请使用  :meth:`model_report` 。

        :param X: 默认值为 ``None`` 。特征矩阵（scores 为 None 时用于计算评分）
        :type X: Optional[Union[pd.DataFrame, np.ndarray]]
        :param y: 默认值为 ``None`` 。真实标签；显式标签优先，未传时从 X 提取 target。坏样本由 positive_class 指定。
        :type y: Optional[Union[np.ndarray, pd.Series]]
        :param scores: 默认值为 ``None`` 。评分数组，可选
        :type scores: Optional[np.ndarray]
        :param max_n_bins: 分箱数，默认 10
        :type max_n_bins: int
        :param method: 默认值为 ``'quantile'`` 。分箱方式，'quantile' 或 'uniform'
        :type method: str
        :return: 评分-坏率对照表 DataFrame

        **参考样例**

        >>> score_bins = card.report(X_test, y_test, max_n_bins=5)
        >>> complete = card.model_report(datasets={'测试': (X_test, y_test)}, verbose=False)
        """
        return self.score_to_bad_rate_table(scores=scores, y=y, X=X, max_n_bins=max_n_bins, method=method)

    def model_report(self, *args, **kwargs):
        """为当前评分卡生成完整模型报告，包含评分转换配置与底层预测。

        **参数补充**

        :param args: 兼容位置参数；第一个位置参数为 datasets，建议其他配置使用明确的关键字参数。
        :param kwargs: 扩展关键字参数，具体含义见本方法说明及对应底层接口；不参与超参数搜索。

        **参考样例**

        >>> report = model.model_report(datasets={'独立测试': (X_test, y_test)},
        ...                           metrics=['auc', 'ks'], verbose=False)
        >>> effects = report.get_metrics()
        """
        self._check_fitted()
        return ModelWorkflowMixin.model_report(self, *args, **kwargs)

    # ==================== 持久化（复用 utils.io） ====================

    def save(self, file: str, engine: str = "joblib", **kwargs) -> str:
        """保存评分卡到文件（复用 ``hscredit.utils.io.save_pickle`` ）.

        :param file: 文件路径
        :type file: str
        :param engine: 序列化引擎，默认 'joblib'
        :type engine: str
        :param kwargs: 透传给 save_pickle 的参数（如 compression）
        :return: 保存的文件路径
        """
        from .._lifecycle import atomic_save_pickle

        self._check_fitted()
        atomic_save_pickle(self, file, engine=engine, **kwargs)
        logger.info("通用模型评分卡已保存至: %s", file)
        return file

    @classmethod
    def load(cls, file: str, engine: str = "auto", **kwargs) -> "ProbabilityScoreCard":
        """从文件加载评分卡（离线模型加载，复用 ``hscredit.utils.io.load_pickle`` ）.

        :param file: 文件路径
        :type file: str
        :param engine: 序列化引擎，默认 'auto'
        :type engine: str
        :param kwargs: 透传给 load_pickle 的参数
        :return: 加载的 ProbabilityScoreCard 实例
        """
        from ....utils.io import load_pickle as _load_pickle

        obj = _load_pickle(file, engine=engine, **kwargs)
        if not isinstance(obj, ProbabilityScoreCard):
            raise TypeError(f"加载的对象类型为 {type(obj).__name__}，不是 ProbabilityScoreCard")
        return obj
