"""概率校准模型包装、便捷入口与兼容评估。"""

import copy
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin, BaseEstimator, clone
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted

from ....utils.serialization import ArtifactSerializableMixin
from .._contracts import (
    align_model_features,
    extract_target,
    positive_class_index,
    positive_probability,
    record_feature_schema,
    route_sample_weight,
    split_sample_params,
    take_rows,
    validate_labels,
    validate_probability_matrix,
    validate_sample_weight,
)
from .._lifecycle import record_training
from .._workflow import ModelWorkflowMixin, prepare_eval_sets, record_eval_results
from .base import BaseCalibrator
from .methods import BetaCalibrator, HistogramCalibrator, IsotonicCalibrator, PlattCalibrator

if TYPE_CHECKING:
    import matplotlib


def _class_index(classes: np.ndarray, label: Any) -> int:
    """返回二分类标签的唯一概率列位置。"""
    return positive_class_index(classes, label)


def _assemble_binary_probabilities(positive: np.ndarray, classes: np.ndarray, positive_class: Any) -> np.ndarray:
    """按 ``classes_`` 的真实顺序组装二分类概率矩阵。"""
    positive_index = _class_index(classes, positive_class)
    result = np.empty((len(positive), 2), dtype=float)
    result[:, positive_index] = positive
    result[:, 1 - positive_index] = 1.0 - positive
    return result


class ProbabilityCalibrator(ModelWorkflowMixin, ArtifactSerializableMixin, ClassifierMixin, BaseEstimator):
    """概率校准器 - 统一入口.

    提供统一的概率校准接口，支持多种校准方法。

    **参数**

    :param method: 校准方法，默认'platt'

        - 'platt': Platt Scaling (Sigmoid校准)

        - 'isotonic': 保序回归校准

        - 'beta': Beta分布校准

        - 'histogram': 直方图分箱校准

    :type method: str
    :param calib_ratio: 用于校准的数据比例，默认0.2

        - 从训练集中划分出calib_ratio的数据用于校准

        - 如果为None，需要使用独立的校准集

    :type calib_ratio: Optional[float]
    :param n_bins: 可靠性曲线的分箱数，默认10
    :type n_bins: int
    :param random_state: 随机种子，默认None
    :type random_state: Optional[int]
    :param target: 目标列名，默认'target'

        - 用于从DataFrame中提取目标变量

    :type target: str
    :param positive_class: 默认值为 ``None`` 。正类标签；None 时使用基础模型 ``classes_[1]``
    :type positive_class: Optional[Any]
    :param calibrator_params: 默认值为 ``None`` 。传递给具体校准算法的可克隆参数字典
    :type calibrator_params: Optional[Dict[str, Any]]

    **属性**

    :ivar calibrator_: 底层校准器实例
    :ivar is_fitted_: 是否已拟合
    :ivar calib_metrics_: 校准前后的指标对比

    **参考样例**

    >>> # 方式1：使用独立校准集
    >>> calibrator = ProbabilityCalibrator(method='isotonic', model=model, calib_ratio=None)
    >>> calibrator.fit(X_calib, y_calib)
    >>> proba_calib = calibrator.predict_proba(X_test)

    >>> # 方式2：自动划分校准集
    >>> calibrator = ProbabilityCalibrator(method='platt', model=model, calib_ratio=0.2)
    >>> calibrator.fit(X_train, y_train)  # 自动划分20%用于校准
    >>> proba_calib = calibrator.predict_proba(X_test)

    >>> # 方式3：scorecardpipeline风格
    >>> calibrator = ProbabilityCalibrator(method='platt', model=model, calib_ratio=None)
    >>> calibrator.fit(df_calib)  # df_calib包含target列
    >>> proba_calib = calibrator.predict_proba(df_test)

    >>> # 评估校准效果
    >>> calibrator.plot_reliability_diagram(X_test, y_test)
    >>> metrics = calibrator.get_calibration_metrics()

    **参数补充**

    :param model: 默认值为 ``None`` 。基础模型实例；校准器使用其概率输出，calib_ratio=None 时要求基础模型已拟合
    :type model: Optional[Any]
    :param history_policy: summary/diagnostics/full，默认 summary；控制原始参数保留范围，数值学习曲线均完整保留。
    :type history_policy: str
    :param max_history: 最多保留的拟合历史条数，默认20；被移除的训练修订不能再查询。
    :type max_history: int
    """

    CALIB_METHODS = {
        "platt": PlattCalibrator,
        "sigmoid": PlattCalibrator,
        "isotonic": IsotonicCalibrator,
        "beta": BetaCalibrator,
        "histogram": HistogramCalibrator,
    }
    artifact_kind = "概率校准模型"

    def __init__(
        self,
        method: str = "platt",
        calib_ratio: Optional[float] = 0.2,
        n_bins: int = 10,
        random_state: Optional[int] = None,
        target: str = "target",
        model: Optional[Any] = None,
        positive_class: Optional[Any] = None,
        calibrator_params: Optional[Dict[str, Any]] = None,
        history_policy: str = "summary",
        max_history: int = 20,
    ):
        self.method = method
        self.calib_ratio = calib_ratio
        self.n_bins = n_bins
        self.random_state = random_state
        self.target = target
        self.model = model
        self.positive_class = positive_class
        self.calibrator_params = calibrator_params
        self.history_policy = history_policy
        self.max_history = max_history
        self._validate_parameters()

    def _validate_parameters(self) -> None:
        """校验构造参数和经 ``set_params`` 修改后的状态。"""
        if self.method not in self.CALIB_METHODS:
            raise ValueError(f"不支持的校准方法: {self.method}，可选: {list(self.CALIB_METHODS.keys())}")
        if not isinstance(self.n_bins, int) or isinstance(self.n_bins, bool) or self.n_bins < 1:
            raise ValueError("n_bins必须是大于等于1的整数")
        if self.calib_ratio is not None:
            if isinstance(self.calib_ratio, bool) or not np.isscalar(self.calib_ratio) or not np.isfinite(self.calib_ratio) or not 0 < float(self.calib_ratio) < 1:
                raise ValueError("calib_ratio必须在(0, 1)范围内，或设为None使用独立校准集")
        if not isinstance(self.target, str) or not self.target:
            raise ValueError("target必须是非空字符串")
        if self.calibrator_params is not None and not isinstance(self.calibrator_params, dict):
            raise ValueError("calibrator_params必须是字典或None")

    def _make_calibrator(self) -> BaseCalibrator:
        """根据当前参数创建全新的底层校准算法。"""
        calibrator_class = self.CALIB_METHODS[self.method]
        return calibrator_class(n_bins=self.n_bins, **dict(self.calibrator_params or {}))

    def __sklearn_is_fitted__(self):
        """失败的重复拟合不能继续使用上一次的校准状态。"""
        return bool(getattr(self, "_is_fitted", getattr(self, "is_fitted_", False)))

    @record_training
    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Optional[Union[np.ndarray, pd.Series]] = None,
        model=None,
        target: Optional[str] = None,
        eval_set=None,
        eval_metric=None,
        eval_sample_weight=None,
        sample_weight=None,
        **fit_params,
    ) -> "ProbabilityCalibrator":
        """拟合校准器.

        支持两种传参风格：

        **sklearn风格** ::

            calibrator = ProbabilityCalibrator(model=model, calib_ratio=None)
            calibrator.fit(X_calib, y_calib)

        **scorecardpipeline风格** ::

            calibrator = ProbabilityCalibrator(model=model, calib_ratio=None)
            calibrator.fit(df_calib)  # df_calib包含target列

        :param model: 默认值为 ``None`` 。已训练的基础模型
        :param X: 特征矩阵或包含target的DataFrame
        :type X: Union[np.ndarray, pd.DataFrame]
        :param y: 默认值为 ``None`` 。目标变量，可选
        :type y: Optional[Union[np.ndarray, pd.Series]]
        :param target: 目标列名，默认使用初始化时设置的target
        :type target: Optional[str]
        :param fit_params: 其他参数
        :param eval_set: 默认值为 ``None`` 。评估集，可传 (X, y)、[(X, y)]、具名字典、单个含 target 的 DataFrame 或 DataFrame 列表；名称与顺序保留
        :param eval_metric: 默认值为 ``None`` 。最终验证指标，支持名称、get_metric(...) / loss.metric(...) 对象或列表；不会替换模型训练目标
        :param eval_sample_weight: 默认值为 ``None`` 。评估权重；单集可传一维数组，多集使用 {数据集名称: 权重} 字典。None 为等权
        :return: self

        **参考样例**

        >>> from hscredit import ProbabilityCalibrator
        >>> calibrator = ProbabilityCalibrator(model=model, calib_ratio=None).fit(X_valid, y_valid,
        ...     eval_set={'独立测试': (X_test, y_test)}, eval_metric=['auc', 'brier'])
        >>> values = calibrator.get_eval_results()

        :param sample_weight: 校准拟合样本权重，非负有限且与标签等长；默认 None 为等权。
            自动划分时按位置分别用于训练和校准，Pipeline 权重传至末端模型。
        """
        self._validate_parameters()
        if self.calib_ratio is None and fit_params:
            raise TypeError(f"基础模型不重训时不接受训练参数: {sorted(fit_params)}")

        # 兼容旧调用 ``fit(model, X, y)``。在该调用中，参数会映射为
        # X=模型、y=特征、model=标签。
        if hasattr(X, "predict_proba"):
            legacy_model = X
            legacy_X = y
            legacy_y = model
            X, y, model = legacy_X, legacy_y, legacy_model

        model = model if model is not None else self.model
        if model is None or not hasattr(model, "predict_proba"):
            raise ValueError("必须提供实现 predict_proba 方法的基础模型")

        # 使用初始化时设置的target
        target = target or self.target
        self.target_ = target
        eval_set = prepare_eval_sets(self, eval_set, target=target)

        # 处理两种传参风格
        X, y = self._prepare_data(X, y, target)
        sample_weight = validate_sample_weight(sample_weight, len(y))
        calibration_weight = sample_weight
        record_feature_schema(self, X)

        self.classes_ = np.asarray(getattr(model, "classes_", np.unique(y)))
        if len(self.classes_) != 2:
            raise ValueError("概率校准目前仅支持二分类模型")
        validate_labels(y, classes=self.classes_)
        self.positive_class_ = self.classes_[1] if self.positive_class is None else self.positive_class
        if not np.any(self.classes_ == self.positive_class_):
            raise ValueError(f"positive_class={self.positive_class_!r} 不在模型类别 {self.classes_.tolist()!r} 中")

        # 如果需要划分校准集
        if self.calib_ratio is not None:
            indices = np.arange(len(y))
            train_indices, calib_indices = train_test_split(indices, test_size=self.calib_ratio, random_state=self.random_state, stratify=y)

            X_train, y_train = take_rows(X, train_indices), take_rows(y, train_indices)
            X, y = take_rows(X, calib_indices), take_rows(y, calib_indices)
            try:
                fitted_model = clone(model)
            except (TypeError, RuntimeError):
                fitted_model = copy.deepcopy(model)

            model_fit_params = split_sample_params(fit_params, train_indices, len(indices))
            if sample_weight is not None:
                train_weight = validate_sample_weight(take_rows(sample_weight, train_indices), len(train_indices))
                calibration_weight = validate_sample_weight(take_rows(sample_weight, calib_indices), len(calib_indices))
                route_sample_weight(fitted_model, model_fit_params, train_weight)
            fitted_model.fit(X_train, y_train, **model_fit_params)
            self.model_ = fitted_model
        else:
            self.model_ = model

        y_binary = (np.asarray(y) == self.positive_class_).astype(int)

        # 获取模型预测概率
        y_prob = self._get_model_proba(X)

        # 每次 fit 都按当前参数重建底层校准器，避免 set_params 后复用旧算法或拟合状态。
        self.calibrator_ = self._make_calibrator()
        self.calibrator_.fit(y_prob, y_binary, sample_weight=calibration_weight)

        # 计算校准前后的指标
        self.calib_metrics_ = {}
        self.calib_metrics_["original"] = self.calibrator_.compute_calibration_metrics(y_binary, y_prob, sample_weight=calibration_weight)
        y_prob_calib = self.calibrator_.calibrate(y_prob)
        self.calib_metrics_["calibrated"] = self.calibrator_.compute_calibration_metrics(y_binary, y_prob_calib, sample_weight=calibration_weight)

        self.is_fitted_ = True
        self._is_fitted = True
        if hasattr(X, "shape") and len(X.shape) == 2:
            self.n_features_in_ = X.shape[1]
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)

        self.transformation_summary_ = {
            "校准方法": self.method,
            "校准样本数": len(y),
            "基础模型是否重训": self.calib_ratio is not None,
            "校准前后指标": copy.deepcopy(self.calib_metrics_),
        }
        record_eval_results(self, eval_set, metrics=eval_metric, eval_sample_weight=eval_sample_weight)

        return self

    def predict_proba(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """预测校准后的概率.

        :param X: 特征矩阵
        :type X: Union[np.ndarray, pd.DataFrame]
        :return: 两列概率数组，shape ``(n_samples, 2)``
        """
        check_is_fitted(self)

        # 获取原始概率
        y_prob = self._get_model_proba(X)

        # 校准
        positive = np.clip(self.calibrator_.calibrate(y_prob), 0.0, 1.0)
        return _assemble_binary_probabilities(positive, self.classes_, self.positive_class_)

    def predict(self, X: Union[np.ndarray, pd.DataFrame], threshold: float = 0.5) -> np.ndarray:
        """预测类别标签.

        :param X: 特征矩阵
        :type X: Union[np.ndarray, pd.DataFrame]
        :param threshold: 分类阈值，默认0.5
        :type threshold: float
        :return: 预测类别
        """
        check_is_fitted(self)
        if not 0 <= threshold <= 1:
            raise ValueError("threshold必须在[0, 1]范围内")
        positive_index = _class_index(self.classes_, self.positive_class_)
        proba = self.predict_proba(X)[:, positive_index]
        negative_class = self.classes_[1 - positive_index]
        return np.where(proba >= threshold, self.positive_class_, negative_class)

    def _get_model_proba(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """获取模型预测概率."""
        if hasattr(self.model_, "predict_proba"):
            X = align_model_features(self, X)
            proba = self.model_.predict_proba(X)
            return positive_probability(proba, getattr(self.model_, "classes_", self.classes_), self.positive_class_, n_samples=np.shape(X)[0])
        else:
            raise ValueError("模型必须实现predict_proba方法")

    def _prepare_data(self, X: Union[np.ndarray, pd.DataFrame], y: Optional[Union[np.ndarray, pd.Series]], target: str):
        """准备数据，支持两种传参风格."""
        X, y = extract_target(X, y, target)
        return X, np.asarray(y)

    def get_calibration_metrics(self) -> Dict[str, Dict[str, float]]:
        """获取校准前后的指标对比.

        :return: 包含校准前后指标的字典
        """
        check_is_fitted(self)
        return self.calib_metrics_

    def calibration_report(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Optional[Union[np.ndarray, pd.Series]] = None,
        target: Optional[str] = None,
        *,
        sample_weight=None,
    ) -> pd.DataFrame:
        """生成校准前后指标对比报告.

        :return: 包含指标、校准前、校准后、改善值和改善率的中文 DataFrame

        :param X: 待评估特征数据，用于计算原始及校准后的概率。
        :param y: 与 X 对齐的真实 0/1 标签；可省略并通过 target 指定目标列。 默认 ``None``。
        :param target: X 中的标签列名；显式 y 优先。 默认 ``None``。
        :param sample_weight: 校准前后共同的样本权重，按位置对应；默认 None 为等权。
        """
        check_is_fitted(self)
        X, y = self._prepare_data(X, y, target or self.target_)
        validate_labels(y, classes=self.classes_, require_both=False)
        y_binary = (np.asarray(y) == self.positive_class_).astype(int)
        raw_probability = self._get_model_proba(X)
        calibrated_probability = self.calibrate_proba(raw_probability)
        original = self.calibrator_.compute_calibration_metrics(y_binary, raw_probability, sample_weight=sample_weight)
        calibrated = self.calibrator_.compute_calibration_metrics(y_binary, calibrated_probability, sample_weight=sample_weight)
        labels = {
            "brier_score": "Brier分数",
            "expected_calibration_error": "期望校准误差(ECE)",
            "max_calibration_error": "最大校准误差(MCE)",
        }
        rows = []
        for key, label in labels.items():
            before = float(original[key])
            after = float(calibrated[key])
            improvement = before - after
            rows.append(
                {
                    "指标": label,
                    "校准前": before,
                    "校准后": after,
                    "改善值": improvement,
                    "改善率": improvement / before if before != 0 else np.nan,
                }
            )
        return pd.DataFrame(rows)

    def report(self, X, y=None, target: Optional[str] = None, *, sample_weight=None) -> pd.DataFrame:
        """``calibration_report`` 的统一报告入口.

        **参数补充**

        :param X: 二维特征或包含目标列的 DataFrame；与训练阶段使用相同字段和输入表示。
        :param y: 默认值为 ``None`` 。一维真实标签；None 时按模型 target 从 X 提取；显式 y 优先，目标列不进入特征
        :param target: 默认值为 ``None`` 。校准对照表的单个目标列名，None 使用校准器配置；显式 y 优先
        :type target: Optional[str]
        :param sample_weight: 校准前后共同的样本权重，按位置对应；默认 None 为等权。

        **参考样例**

        >>> comparison = calibrator.report(X_valid, y_valid)  # 校准前后对照表
        >>> complete = calibrator.model_report(datasets={'验证': (X_valid, y_valid)}, verbose=False)
        """
        return self.calibration_report(X, y=y, target=target, sample_weight=sample_weight)

    def plot_reliability_diagram(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Optional[Union[np.ndarray, pd.Series]] = None,
        target: Optional[str] = None,
        figsize: Tuple[int, int] = (10, 8),
        title: Optional[str] = None,
        show: bool = True,
        colors: Optional[List[str]] = None,
    ) -> "matplotlib.figure.Figure":
        """绘制可靠性曲线.

        :param X: 特征矩阵或包含target的DataFrame
        :type X: Union[np.ndarray, pd.DataFrame]
        :param y: 默认值为 ``None`` 。目标变量，可选
        :type y: Optional[Union[np.ndarray, pd.Series]]
        :param target: 默认值为 ``None`` 。目标列名（scorecardpipeline风格使用）
        :type target: Optional[str]
        :param figsize: 图表大小，默认(10, 8)
        :type figsize: Tuple[int, int]
        :param title: 默认值为 ``None`` 。图表标题，可选
        :type title: Optional[str]
        :param show: 是否显示图表，默认True
        :type show: bool
        :return: matplotlib Figure对象

        :param colors: 绘图颜色序列；None 使用项目默认配色。
        """
        check_is_fitted(self)

        # 处理两种传参风格
        X, y = self._prepare_data(X, y, target or self.target_)
        validate_labels(y, classes=self.classes_, require_both=False)
        y_binary = (np.asarray(y) == self.positive_class_).astype(int)

        # 获取原始和校准后的概率
        y_prob_orig = self._get_model_proba(X)
        y_prob_calib = self.calibrate_proba(y_prob_orig)

        return self.calibrator_.plot_reliability_diagram(y_binary, y_prob_orig, y_prob_calib, figsize=figsize, title=title, show=show, colors=colors)

    def calibrate_proba(self, y_prob: Union[np.ndarray, pd.Series]) -> np.ndarray:
        """直接校准概率（不通过模型）.

        :param y_prob: 原始概率
        :type y_prob: Union[np.ndarray, pd.Series]
        :return: 校准后的概率
        """
        check_is_fitted(self)
        return self.calibrator_.calibrate(y_prob)


class CalibratedModel(ModelWorkflowMixin, ArtifactSerializableMixin, ClassifierMixin, BaseEstimator):
    """已校准模型包装器.

    将基础模型和校准器组合在一起，提供统一的预测接口。

    **参数**

    :param base_model: 基础模型
    :param calibrator: 概率校准器实例
    :type calibrator: ProbabilityCalibrator

    **参考样例**

    >>> from hscredit.core.models import XGBoost
    >>> from hscredit.core.models.calibration import ProbabilityCalibrator, CalibratedModel
    >>>
    >>> # 训练基础模型
    >>> model = XGBoost()
    >>> model.fit(X_train, y_train)
    >>>
    >>> # 创建校准器并拟合
    >>> calibrator = ProbabilityCalibrator(method='platt', model=model, calib_ratio=None)
    >>> calibrator.fit(X_calib, y_calib)
    >>>
    >>> # 包装为已校准模型
    >>> calibrated_model = CalibratedModel(model, calibrator)
    >>> proba = calibrated_model.predict_proba(X_test)
    """

    artifact_kind = "概率校准模型"

    def __init__(self, base_model, calibrator: ProbabilityCalibrator):
        self.base_model = base_model
        self.calibrator = calibrator
        check_is_fitted(calibrator, ["classes_", "positive_class_", "calibrator_"])
        self.classes_ = np.asarray(getattr(base_model, "classes_", []))
        if self.classes_.shape != (2,):
            raise ValueError("基础模型必须提供两个类别的classes_")
        if not np.any(self.classes_ == calibrator.positive_class_):
            raise ValueError(f"基础模型类别与校准器正类 {calibrator.positive_class_!r} 不兼容")
        self.positive_class_ = calibrator.positive_class_
        for attribute in ("feature_names_in_", "n_features_in_", "feature_schema_"):
            if getattr(base_model, attribute, None) is not None:
                setattr(self, attribute, copy.deepcopy(getattr(base_model, attribute)))

    def fit(self, X, y=None, **kwargs):
        """明确拒绝重新训练；保留 sklearn 对推理估计器的 fit 接口识别。

        CalibratedModel 组合两个已拟合对象，训练和调参应使用 ProbabilityCalibrator。
        此入口不会忽略新数据并假装完成训练。

        :param X: 待训练数据；此推理组合不接受重新训练。
        :param y: 可选标签；此入口不读取标签。
        :param kwargs: 其他训练参数；此入口不接受训练配置。
        :return: 不返回，始终抛出明确的 ValueError。

        >>> prediction = model.predict_proba(X_test)
        """
        raise ValueError("CalibratedModel 是已拟合模型的推理组合；训练或调参请使用 ProbabilityCalibrator")

    def predict_proba(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """预测校准后的正类（坏样本）概率。

        将基础模型输出的原始概率经已拟合的校准器映射为更准确的概率。

        :param X: 特征矩阵，DataFrame 或 ndarray
        :type X: Union[np.ndarray, pd.DataFrame]
        :return: 两列校准概率数组，shape ``(n_samples, 2)``
        """
        X = align_model_features(self, X)
        base_classes = np.asarray(getattr(self.base_model, "classes_", self.classes_))
        if base_classes.shape != (2,):
            raise ValueError("基础模型必须返回两列二分类概率")
        raw = validate_probability_matrix(self.base_model.predict_proba(X), classes=base_classes, n_samples=np.shape(X)[0])
        positive_index = _class_index(base_classes, self.positive_class_)
        positive = np.clip(self.calibrator.calibrate_proba(raw[:, positive_index]), 0.0, 1.0)
        return _assemble_binary_probabilities(positive, self.classes_, self.positive_class_)

    def predict(self, X: Union[np.ndarray, pd.DataFrame], threshold: float = 0.5) -> np.ndarray:
        """基于校准后概率预测类别标签。

        :param X: 特征矩阵，DataFrame 或 ndarray
        :type X: Union[np.ndarray, pd.DataFrame]
        :param threshold: 判正阈值，校准概率 ``>= threshold`` 记为 1，默认为 ``0.5``
        :type threshold: float
        :return: 0/1 类别数组
        """
        if not 0 <= threshold <= 1:
            raise ValueError("threshold必须在[0, 1]范围内")
        positive_index = _class_index(self.classes_, self.positive_class_)
        positive = self.predict_proba(X)[:, positive_index]
        return np.where(positive >= threshold, self.positive_class_, self.classes_[1 - positive_index])

    def predict_score(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """将校准后概率线性映射为 0–1000 的风险评分（概率越低分越高）。

        采用 ``score = (1 - p) * 1000`` 的简易映射；若需标准 log-odds 评分卡刻度，
        请改用  :class:`~hscredit.core.models.scorecard.ScoreCard`  或
        :class:`~hscredit.core.models.scorecard.score_transformer.StandardScoreTransformer` 。

        :param X: 特征矩阵，DataFrame 或 ndarray
        :type X: Union[np.ndarray, pd.DataFrame]
        :return: 0–1000 区间的风险评分数组
        """
        proba = self.predict_proba(X)[:, _class_index(self.classes_, self.positive_class_)]
        return (1 - proba) * 1000

    def evaluate(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Optional[Union[np.ndarray, pd.Series]] = None,
        sample_weight: Optional[np.ndarray] = None,
        metrics: Optional[List[str]] = None,
        score_direction: str = "higher_risk",
        *,
        positive_class=None,
    ) -> Dict[str, float]:
        """评估校准后模型的区分度与校准度。

        :param X: 特征矩阵，DataFrame 或 ndarray
        :type X: Union[np.ndarray, pd.DataFrame]
        :param y: 默认值为 ``None`` 。真实标签（0/1）
        :type y: Optional[Union[np.ndarray, pd.Series]]
        :param sample_weight: 默认值为 ``None`` 。样本权重；按评估样本位置对应
        :type sample_weight: Optional[np.ndarray]
        :param metrics: 默认值为 ``None`` 。指标名列表；None 时返回 AUC、KS 和 Brier
        :type metrics: Optional[List[str]]
        :param score_direction: higher_risk 表示值越大风险越高（概率默认）；higher_safe 表示值越大越安全；auto 仅显式指定时自动判断。
        :type score_direction: str
        :param positive_class: 正类标签，默认沿用校准器指定的正类。
        :return: 含 ``AUC`` / ``KS`` （区分度）与 ``Brier`` （校准度）的指标字典

        **参考样例**

        >>> calibrated.evaluate(X_test, y_test)
        {'AUC': ..., 'KS': ..., 'Brier': ...}
        """
        from .._workflow import evaluate_probability_model

        return evaluate_probability_model(
            self,
            X,
            y,
            metrics=["auc", "ks", "brier"] if metrics is None else metrics,
            sample_weight=sample_weight,
            positive_class=positive_class,
            score_direction=score_direction,
        )


from .plots import plot_calibration_comparison


def calibrate_model(
    model,
    X_calib: Union[np.ndarray, pd.DataFrame],
    y_calib: Optional[Union[np.ndarray, pd.Series]] = None,
    method: str = "platt",
    target: str = "target",
    *,
    sample_weight=None,
    eval_set=None,
    eval_metric=None,
    eval_sample_weight=None,
    **kwargs,
) -> ProbabilityCalibrator:
    """便捷函数：创建并拟合概率校准器.

    :param model: 已训练的基础模型
    :param X_calib: 校准集特征或包含target的DataFrame
    :type X_calib: Union[np.ndarray, pd.DataFrame]
    :param y_calib: 默认值为 ``None`` 。校准集标签，可选
    :type y_calib: Optional[Union[np.ndarray, pd.Series]]
    :param method: 校准方法，默认'platt'
    :type method: str
    :param target: 默认值为 ``'target'`` 。目标列名（scorecardpipeline风格使用）
    :type target: str
    :param sample_weight: 校准权重，自动划分时也按位置用于基础模型训练；默认 None 为等权。
    :param eval_set: 拟合后评估集，接受具名数据集或 (X, y)，默认 None。
    :param eval_metric: 拟合后评估指标，默认 None 使用模型默认指标。
    :param eval_sample_weight: 拟合后评估集的样本权重，默认 None 为等权。
    :param kwargs: 其他 ProbabilityCalibrator 构造参数。
    :return: 拟合好的ProbabilityCalibrator

    **参考样例**

    >>> calibrator = calibrate_model(model, X_calib, y_calib, method='isotonic')
    >>> proba_calib = calibrator.predict_proba(X_test)
    """
    kwargs.setdefault("calib_ratio", None)
    calibrator = ProbabilityCalibrator(method=method, model=model, target=target, **kwargs)
    calibrator.fit(X_calib, y_calib, sample_weight=sample_weight, eval_set=eval_set, eval_metric=eval_metric, eval_sample_weight=eval_sample_weight)
    return calibrator
