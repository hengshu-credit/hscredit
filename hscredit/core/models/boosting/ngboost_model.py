"""NGBoost风控模型.

基于NGBoost实现的风控模型，支持概率预测和不确定性估计。
NGBoost(Natural Gradient Boosting)使用自然梯度来提升概率预测的质量，
能够同时输出预测值和预测不确定性。

**依赖**
pip install ngboost

**参考样例**
>>> from hscredit.core.models import NGBoost
>>> model = NGBoost(
...     n_estimators=500,
...     learning_rate=0.01,
...     eval_metric=['auc', 'ks']
... )
>>> model.fit(X_train, y_train)
>>> proba = model.predict_proba(X_test)
>>> # 获取概率分布对象
>>> dist = model.pred_dist(X_test)
"""

import inspect
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple, Union

from .._lifecycle import record_training

import numpy as np
import pandas as pd
from packaging.version import InvalidVersion, Version
from threadpoolctl import threadpool_limits

from ....exceptions import ValidationError

try:
    import ngboost
    from ngboost import NGBClassifier
    from ngboost.distns import Bernoulli
    from ngboost.scores import LogScore

    NGBOOST_AVAILABLE = True
except ImportError:
    NGBOOST_AVAILABLE = False
    ngboost = None
    NGBClassifier = None
    Bernoulli = None
    LogScore = None

from ..base import BaseRiskModel

_NGB_CLASSIFIER_INIT_EARLY_STOPPING_MIN_VERSION = Version("0.5.11")


class _NGBoostConfig(dict):
    """在写入 pickle 时按值保存动态生成的分布和评分规则。"""

    def __reduce__(self):
        import cloudpickle

        native = self.get("_model")
        options = (vars(native) if native is not None else {}, self.get("native_params_"), self.get("params"), self.get("kwargs"), self.get("_constructor_kwargs"))
        names = {}
        for params in filter(None, options):
            for key in ("Score", "Dist"):
                cls = params.get(key)
                if isinstance(cls, type) and "<locals>" in cls.__qualname__:
                    names[cls] = cls.__qualname__
        return _restore_ngboost_config, (cloudpickle.dumps((dict(self), names)),)


def _restore_ngboost_config(payload):
    import cloudpickle

    config, names = cloudpickle.loads(payload)
    # 新进程中 cloudpickle 可能只恢复短类名；续训按完整类名校验分布和损失。
    for cls, name in names.items():
        cls.__qualname__ = name
    return config


def _classifier_init_supports_early_stopping() -> bool:
    """判断当前 NGBClassifier 是否在构造器中接收早停配置。"""
    raw_version = getattr(ngboost, "__version__", "")
    try:
        if Version(str(raw_version)) >= _NGB_CLASSIFIER_INIT_EARLY_STOPPING_MIN_VERSION:
            return True
    except InvalidVersion:
        pass

    try:
        parameters = inspect.signature(NGBClassifier.__init__).parameters
    except (TypeError, ValueError, AttributeError):
        return False
    return {"validation_fraction", "early_stopping_rounds"}.issubset(parameters)


class NGBoost(BaseRiskModel):
    """NGBoost风控模型.

    基于NGBoost的二分类模型，针对风控场景优化。
    NGBoost通过自然梯度提升进行概率预测，能够输出预测不确定性，
    适合风控中需要概率校准和不确定性量化的场景。

    **参数**

    :param n_estimators: 提升迭代次数（基学习器数量），默认500
    :type n_estimators: int
    :param learning_rate: 学习率，默认0.01

        - NGBoost对学习率较敏感，通常使用较小的值

    :type learning_rate: float
    :param minibatch_frac: 每次迭代使用的样本比例，默认1.0

        - 设为<1.0可进行随机梯度提升，加速训练

    :type minibatch_frac: float
    :param col_sample: 每次迭代使用的特征比例，默认1.0

        - 类似XGBoost的colsample_bytree

    :type col_sample: float
    :param base_max_depth: 基学习器（决策树）最大深度，默认3

        - NGBoost使用回归树作为基学习器

    :type base_max_depth: int
    :param base_criterion: 基学习器分裂准则，默认'friedman_mse'
    :type base_criterion: str
    :param base_min_samples_split: 基学习器节点分裂最小样本数，默认2
    :type base_min_samples_split: int
    :param base_min_samples_leaf: 基学习器叶子节点最小样本数，默认1
    :type base_min_samples_leaf: int
    :param natural_gradient: 是否使用自然梯度，默认True

        - True: 使用自然梯度（推荐）

        - False: 使用普通梯度

    :type natural_gradient: bool
    :param objective: 目标函数，默认'binary'
    :type objective: str
    :param eval_metric: 默认值为 ``None`` 。评估指标，可选列表
    :type eval_metric: Union[str, List[str], None]
    :param early_stopping_rounds: 早停轮数，默认None

        - 连续N轮验证集loss没有改善则停止训练

    :type early_stopping_rounds: Optional[int]
    :param validation_fraction: 验证集比例，默认0.2
    :type validation_fraction: float
    :param random_state: 随机种子，默认None
    :type random_state: Optional[int]
    :param n_jobs: 并行任务数，默认-1（NGBoost基学习器内部使用）
    :type n_jobs: int
    :param verbose: 是否输出详细信息，默认False
    :type verbose: bool
    :param params: NGBoost原生参数字典，默认None

        - 如果传入，将覆盖其他参数设置

    :type params: Optional[Dict[str, Any]]
    :param kwargs: 其他NGBoost参数

    **属性**

    :ivar feature_importances_: 特征重要性（基于loc参数的基学习器）
    :ivar evals_result_: 训练过程评估结果
    :ivar best_iteration_: 最佳迭代次数（验证集最优时的迭代轮数）
    :ivar best_score_: 最佳得分

    **参考样例**

    >>> # 基础使用
    >>> model = NGBoost(n_estimators=500, learning_rate=0.01)
    >>> model.fit(X_train, y_train)

    >>> # 使用验证集早停
    >>> model = NGBoost(
    ...     n_estimators=1000,
    ...     learning_rate=0.01,
    ...     early_stopping_rounds=50
    ... )
    >>> model.fit(X_train, y_train)

    >>> # 使用原生NGBoost参数
    >>> params = {'n_estimators': 500, 'learning_rate': 0.01, 'minibatch_frac': 0.8}
    >>> model = NGBoost(params=params)
    >>> model.fit(X_train, y_train)

    >>> # 获取概率分布（不确定性估计）
    >>> dist = model.pred_dist(X_test)
    >>> print(dist.params)

    **引用**

    基于 NGBoost（自然梯度提升，输出概率分布以量化预测不确定性），见
    Duan, T. et al. (2020). *NGBoost: Natural Gradient Boosting for
    Probabilistic Prediction.* ICML；文档 https://stanfordmlgroup.github.io/projects/ngboost/ 。

    **参数补充**

    :param scorecard_params: 默认值为 ``None`` 。概率评分刻度的覆盖参数，如 pdo、base_score、lower、upper、base_bad_rate；只影响 predict_score，不修改 predict_proba
    :type scorecard_params: Optional[Dict[str, Any]]
    """

    def __init__(
        self,
        n_estimators: int = 500,
        learning_rate: float = 0.01,
        minibatch_frac: float = 1.0,
        col_sample: float = 1.0,
        base_max_depth: int = 3,
        base_criterion: str = "friedman_mse",
        base_min_samples_split: int = 2,
        base_min_samples_leaf: int = 1,
        natural_gradient: bool = True,
        objective: str = "binary",
        eval_metric: Union[str, List[str], None] = None,
        early_stopping_rounds: Optional[int] = None,
        validation_fraction: float = 0.2,
        random_state: Optional[int] = None,
        n_jobs: int = -1,
        verbose: bool = False,
        params: Optional[Dict[str, Any]] = None,
        scorecard_params: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        if not NGBOOST_AVAILABLE:
            raise ImportError("NGBoost未安装，请使用 pip install ngboost 安装")

        # sklearn clone 必须能够原样往返构造输入，原生覆盖值只用于实际训练。
        self._constructor_params = {name: value for name, value in locals().items() if name not in {"self", "kwargs", "__class__"}}
        self._constructor_kwargs = dict(kwargs)
        # 保存原生params参数
        self.params = params  # 用于sklearn get_params兼容性
        self._native_params = dict(params or {})

        # 从params中提取参数（如果提供了原生参数）
        n_estimators = self._native_params.get("n_estimators", n_estimators)
        learning_rate = self._native_params.get("learning_rate", learning_rate)
        minibatch_frac = self._native_params.get("minibatch_frac", minibatch_frac)
        col_sample = self._native_params.get("col_sample", col_sample)
        base_max_depth = self._native_params.get("base_max_depth", base_max_depth)
        base_criterion = self._native_params.get("base_criterion", base_criterion)
        base_min_samples_split = self._native_params.get("base_min_samples_split", base_min_samples_split)
        base_min_samples_leaf = self._native_params.get("base_min_samples_leaf", base_min_samples_leaf)
        natural_gradient = self._native_params.get("natural_gradient", natural_gradient)
        objective = self._native_params.get("objective", objective)
        random_state = self._native_params.get("random_state", random_state)
        validation_fraction = self._native_params.get("validation_fraction", validation_fraction)
        early_stopping_rounds = self._native_params.get("early_stopping_rounds", early_stopping_rounds)

        super().__init__(
            objective=objective,
            eval_metric=eval_metric,
            early_stopping_rounds=early_stopping_rounds,
            validation_fraction=validation_fraction,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=verbose,
            scorecard_params=scorecard_params,
            **kwargs,
        )

        # NGBoost特有参数
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.minibatch_frac = minibatch_frac
        self.col_sample = col_sample
        self.base_max_depth = base_max_depth
        self.base_criterion = base_criterion
        self.base_min_samples_split = base_min_samples_split
        self.base_min_samples_leaf = base_min_samples_leaf
        self.natural_gradient = natural_gradient

    def __getstate__(self):
        state = super().__getstate__().copy()
        native = state.get("_model")
        constructor = state.get("_constructor_params", {})
        native_options = (state.get("params"), state.get("kwargs"), state.get("_native_params"), state.get("_constructor_kwargs"), constructor.get("params"))
        explicit_classes = any(options and ("Dist" in options or "Score" in options) for options in native_options)
        custom_backend = native is not None and (getattr(native, "Score", None) is not LogScore or getattr(getattr(native, "Dist", None), "__name__", "") != "Categorical")
        params = state.get("native_params_", {})
        full_history = any(record.get("历史策略") == "full" for record in state.get("training_history_", ()))
        if explicit_classes or custom_backend or full_history or params.get("Dist", Bernoulli) is not Bernoulli:
            # Score 与 Dist 可能在原生模型、构造参数和损失闭包中相互引用。
            keys = ("_model", "native_params_", "params", "kwargs", "_native_params", "_constructor_params", "_constructor_kwargs", "_boost_objective_", "_continuation_objective_", *constructor)
            if full_history:
                keys += ("training_history_", "training_summary_")
            state["_ngboost_config"] = _NGBoostConfig((key, state.pop(key)) for key in keys if key in state)
        elif "Dist" in params:
            # 默认分类器自行重建 Bernoulli，参数快照在加载时用公开入口还原。
            state["native_params_"] = {key: value for key, value in params.items() if key != "Dist"}
            state["_ngboost_default_dist"] = True
        return state

    def __setstate__(self, state):
        state = state.copy()
        if state.pop("_ngboost_default_dist", False):
            state["native_params_"] = {**state["native_params_"], "Dist": Bernoulli}
        state.update(state.pop("_ngboost_config", {}))
        super().__setstate__(state)

    @record_training
    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Optional[Union[np.ndarray, pd.Series]] = None,
        sample_weight: Optional[np.ndarray] = None,
        eval_set: Optional[List[Tuple]] = None,
        init_model=None,
        continue_training: bool = False,
        **fit_params,
    ) -> "NGBoost":
        """训练NGBoost模型.

        支持两种调用方式:

        1. 常规方式: fit(X, y)

        2. scorecardpipeline风格: fit(X) 在init中指定target

        :param X: 特征矩阵
        :type X: Union[np.ndarray, pd.DataFrame]
        :param y: 默认值为 ``None`` 。目标变量，可选
        :type y: Optional[Union[np.ndarray, pd.Series]]
        :param sample_weight: 默认值为 ``None`` 。样本权重
        :type sample_weight: Optional[np.ndarray]
        :param eval_set: 默认值为 ``None`` 。[(X_val, y_val)]、具名字典、DataFrame列表或单个数据集
            含标签的 DataFrame 通过 target 提取标签。原生早停使用最后一集，所有集合均记录评估。

        :type eval_set: Optional[List[Tuple]]
        :param init_model: 已训练的同类 HSCredit/原生模型或后端支持的模型文件。
        :param continue_training: True 基于当前已拟合模型追加训练；默认 False 重新训练。
            n_estimators/iterations 表示本次追加轮数；不能与 init_model 同时使用。
        :param fit_params: 其他fit参数
        :return: self

        **参考样例**

        >>> from hscredit import get_metric
        >>> metric = get_metric('classification_cost', fn_cost=5, fp_cost=1)
        >>> _ = model.fit(X_train, y_train, eval_set={'验证': (X_valid, y_valid)}, eval_metric=metric)
        >>> final_values = model.get_eval_results()
        """
        from ._continuation import prepare_continuation

        X, y, continuation = prepare_continuation(self, X, y, init_model, continue_training, fit_params, "partial_fit")

        from sklearn.tree import DecisionTreeRegressor

        from ..losses import BaseLoss, get_metric
        from .._workflow import record_eval_results

        eval_metric = fit_params.pop("eval_metric", self._native_params.get("eval_metric", self.eval_metric))
        requested_metrics = list(eval_metric) if isinstance(eval_metric, (list, tuple)) else [eval_metric] if eval_metric is not None else []
        monitor_metric = get_metric(requested_metrics[0]) if requested_metrics else None
        # 准备数据（支持从X中提取target）
        X, y, sample_weight = self._prepare_data(X, y, sample_weight, extract_target=True, training=True)
        scorecard_sample_weight = sample_weight
        self._validate_probability_scorecard_labels(y)
        eval_set = self._prepare_eval_set(eval_set)
        all_eval_set = eval_set
        all_eval_names = list(self.eval_names_)
        from ..losses._sample_params import has_bound_sample_params

        if eval_set and len(eval_set) > 1 and has_bound_sample_params(requested_metrics):
            raise ValueError("绑定逐行金融参数的 eval_metric 只能对应一个 eval_set，多个数据集不能共用同一金额数组")
        fit_kwargs = dict(fit_params)
        effective_early_stopping_rounds = fit_kwargs.pop("early_stopping_rounds", self.early_stopping_rounds)
        has_native_x_val = "X_val" in fit_kwargs
        has_native_y_val = "Y_val" in fit_kwargs
        native_x_val = fit_kwargs.pop("X_val", None)
        native_y_val = fit_kwargs.pop("Y_val", None)
        if has_native_x_val != has_native_y_val or (native_x_val is None) != (native_y_val is None):
            raise ValidationError("NGBoost原生验证集参数 X_val 和 Y_val 必须同时提供")
        native_validation_provided = native_x_val is not None and native_y_val is not None
        if eval_set is not None and len(eval_set) > 0 and native_validation_provided:
            raise ValidationError("验证集参数冲突：eval_set 与 X_val/Y_val 不能同时提供")

        # 保存特征信息
        self.n_features_in_ = X.shape[1]
        self.classes_ = np.unique(y)

        # 创建验证集
        X_val, y_val = None, None
        sw_val = None
        if eval_set is not None and len(eval_set) > 0:
            X_val, y_val = eval_set[-1]
            if isinstance(X_val, pd.DataFrame):
                X_val = X_val.values
            if isinstance(y_val, pd.Series):
                y_val = y_val.values
            X_train, y_train = X, y
        elif native_validation_provided:
            X_val, y_val = native_x_val, native_y_val
            if isinstance(X_val, pd.DataFrame):
                X_val = X_val.values
            if isinstance(y_val, pd.Series):
                y_val = y_val.values
            X_train, y_train = X, y
        elif self.validation_fraction > 0 and effective_early_stopping_rounds is not None:
            X_train, X_val, y_train, y_val, sw_train, sw_val = self._create_eval_set(X, y, sample_weight)
            sample_weight = sw_train
        else:
            X_train, y_train = X, y

        native_early_stopping_rounds = effective_early_stopping_rounds if X_val is not None and y_val is not None else None

        # 构建基学习器
        base_learner = DecisionTreeRegressor(
            criterion=self.base_criterion,
            max_depth=self.base_max_depth,
            min_samples_split=self.base_min_samples_split,
            min_samples_leaf=self.base_min_samples_leaf,
            random_state=self.random_state,
        )

        # 构建NGBoost参数
        ngb_params = {
            "Dist": Bernoulli,
            "Score": LogScore,
            "Base": base_learner,
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "minibatch_frac": self.minibatch_frac,
            "col_sample": self.col_sample,
            "natural_gradient": self.natural_gradient,
            "verbose": self.verbose,
            "random_state": self.random_state,
        }
        constructor_handles_early_stopping = _classifier_init_supports_early_stopping()
        if constructor_handles_early_stopping:
            ngb_params.update(
                validation_fraction=self.validation_fraction,
                early_stopping_rounds=native_early_stopping_rounds,
            )

        # 更新kwargs参数
        ngb_params.update(self.kwargs)

        # 最后更新原生params（优先级最高，但排除已处理的base参数）
        for k, v in self._native_params.items():
            if not k.startswith("base_") and k not in {
                "validation_fraction",
                "early_stopping_rounds",
                "objective",
                "eval_metric",
            }:
                ngb_params[k] = v

        objective = self._native_params.get("objective", self.objective)
        if isinstance(objective, BaseLoss):
            if "Score" in self.kwargs or "Dist" in self.kwargs or "Score" in self._native_params or "Dist" in self._native_params:
                raise ValueError("NGBoost 自定义 objective 与原生 Score/Dist 不能同时设置")
            ngb_params.update(objective.ngboost_params())
        elif objective not in ("binary", "binary:logistic", None):
            raise ValueError("NGBoost objective 需为 binary 或 BaseLoss；原生损失请使用配套 Score/Dist")

        # 创建模型
        self.native_params_ = dict(ngb_params)
        from ._continuation import continue_ngboost, fit_ngboost, validate_ngboost_objective

        if continuation is not None:
            validate_ngboost_objective(self, objective)
        self._model = NGBClassifier(**ngb_params) if continuation is None else continue_ngboost(continuation, ngb_params)

        # 训练
        weight_routing = {}
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = sample_weight
        if X_val is not None and y_val is not None:
            fit_kwargs["X_val"] = X_val
            fit_kwargs["Y_val"] = y_val
            if sw_val is not None:
                fit_kwargs.setdefault("val_sample_weight", sw_val)
            from .._contracts import validate_sample_weight

            val_weight = validate_sample_weight(fit_kwargs.get("val_sample_weight"), len(y_val))
            if val_weight is not None:
                fit_kwargs["val_sample_weight"] = val_weight
                if sample_weight is None:
                    fit_kwargs["sample_weight"] = np.ones(len(y_train))
                    weight_routing["训练权重"] = "原生接口要求成对提供；未配置的训练权重以全1表达等权"
            elif sample_weight is not None:
                fit_kwargs["val_sample_weight"] = np.ones(len(y_val))
                weight_routing["验证权重"] = "原生接口要求成对提供；未配置的验证权重以全1表达等权"
            if effective_early_stopping_rounds is not None and not constructor_handles_early_stopping:
                fit_kwargs["early_stopping_rounds"] = effective_early_stopping_rounds
            if monitor_metric is not None:
                if "val_loss_monitor" in fit_kwargs:
                    raise ValueError("eval_metric 与 val_loss_monitor 不能同时设置")
                from ..losses._sample_params import slice_sample_loss

                if hasattr(self, "_eval_val_indices_"):
                    monitor_metric = slice_sample_loss(monitor_metric, self._eval_val_indices_, len(y))
                    requested_metrics = [slice_sample_loss(item, self._eval_val_indices_, len(y)) for item in requested_metrics]
                weight = fit_kwargs.get("val_sample_weight")
                sign = -1 if monitor_metric.direction == "maximize" else 1
                fit_kwargs["val_loss_monitor"] = lambda distribution, labels: sign * monitor_metric.evaluate(labels, distribution.probs[1], sample_weight=weight)

        # NGBoost 的提升轮次存在顺序依赖，不能安全地在轮次层并行；其
        # 决策树/NumPy 原生计算仍会使用 OpenMP/BLAS。统一 n_jobs 在这里
        # 约束原生线程池，也防止调参或报告外层并行时发生线程超订阅。
        try:
            with threadpool_limits(limits=max(1, int(self.n_jobs or 1))):
                fit_ngboost(self._model, X_train, y_train, fit_kwargs, continuation is not None)
        except np.linalg.LinAlgError as exc:
            if not self.natural_gradient or "singular" not in str(exc).lower():
                raise
            raise ValidationError("NGBoost训练失败：自然梯度计算出现奇异矩阵，通常由预测概率饱和到0或1导致。" "请降低学习率或基学习器深度，并增大叶节点最小样本数后重试。") from exc

        # 保存结果
        self._best_iteration = getattr(self._model, "best_val_loss_itr", None)
        self._best_score = None
        self._evals_result = deepcopy(getattr(self._model, "evals_result", {}))
        if monitor_metric is not None and "val" in self._evals_result:
            values = next(iter(self._evals_result["val"].values()))
            self._evals_result["val"] = {monitor_metric.name: [sign * value for value in values]}
        self._boost_objective_ = deepcopy(objective)
        self._is_fitted = True
        self._fit_probability_scorecard(X, y, sample_weight=scorecard_sample_weight)

        if not all_eval_set and X_val is not None:
            all_eval_set = [(X_val, y_val)]
            all_eval_names = self.eval_names_ or ["验证集"]
        self.eval_names_ = all_eval_names
        self.transformation_summary_.update(
            {
                "训练目标": type(objective).__name__ if isinstance(objective, BaseLoss) else "Bernoulli LogScore",
                "早停评估集": all_eval_names[-1] if all_eval_names else None,
                "早停指标": monitor_metric.name if monitor_metric else "训练损失",
                "原生权重适配": weight_routing,
            }
        )
        record_eval_results(
            self,
            all_eval_set,
            metrics=requested_metrics or None,
            staged=True,
            eval_sample_weight=({name: fit_kwargs.get("val_sample_weight") if i == len(all_eval_names) - 1 else None for i, name in enumerate(all_eval_names)} if all_eval_names else None),
        )

        return self

    @property
    def best_iteration_(self):
        """最佳迭代次数."""
        return self._best_iteration

    @property
    def best_score_(self):
        """最佳得分."""
        return self._best_score

    def predict(self, X: Union[np.ndarray, pd.DataFrame], **predict_params) -> np.ndarray:
        """预测类别标签.

        支持传入包含target列的数据框（scorecardpipeline风格）。

        :param X: 待预测的二维特征数据；字段名称、顺序及预处理方式应与训练输入一致。
        """
        self._require_fitted()
        if predict_params:
            return self._model.predict(self._prepare_data(X)[0], **predict_params)
        X, _, _ = self._prepare_data(X, extract_target=True)
        return self._model.predict(X)

    def predict_proba(self, X: Union[np.ndarray, pd.DataFrame], **predict_params) -> np.ndarray:
        """预测概率.

        支持传入包含target列的数据框（scorecardpipeline风格）。

        :param X: 特征矩阵
        :type X: Union[np.ndarray, pd.DataFrame]
        :return: 预测概率，形状 (n_samples, 2)
        """
        self._require_fitted()
        X, _, _ = self._prepare_data(X, extract_target=True)
        return self._model.predict_proba(X, **predict_params)

    def pred_dist(self, X: Union[np.ndarray, pd.DataFrame]):
        """预测概率分布.

        返回NGBoost分布对象，可用于获取预测不确定性。

        :param X: 特征矩阵
        :type X: Union[np.ndarray, pd.DataFrame]
        :return: NGBoost分布对象

        **参考样例**

        >>> model = NGBoost()
        >>> model.fit(X_train, y_train)
        >>> dist = model.pred_dist(X_test)
        >>> print(dist.params)
        """
        self._require_fitted()
        X, _, _ = self._prepare_data(X, extract_target=True)
        return self._model.pred_dist(X)

    def get_feature_importances(self, importance_type: str = "gain") -> pd.Series:
        """获取特征重要性.

        NGBoost为每个分布参数维护独立的基学习器序列。
        对于二分类(Bernoulli)，使用第一个参数(p)的特征重要性。

        :param importance_type: 重要性类型（保留参数，NGBoost使用基学习器默认重要性）
        :type importance_type: str
        :return: 特征重要性Series
        """
        self._require_fitted()

        # NGBoost feature_importances_ 返回 (n_params, n_features) 数组
        # 对于Bernoulli二分类，取第一个参数(p)的重要性
        raw_importances = self._model.feature_importances_
        if isinstance(raw_importances, np.ndarray) and raw_importances.ndim == 2:
            importances = raw_importances[0]
        elif isinstance(raw_importances, list):
            importances = np.asarray(raw_importances[0])
        else:
            importances = np.asarray(raw_importances).ravel()

        # 创建Series
        importance_series = pd.Series(importances, index=self.feature_names_in_, name="importance").sort_values(ascending=False)

        self._feature_importances = importance_series

        return importance_series

    @property
    def feature_importances_(self) -> np.ndarray:
        """特征重要性属性 (兼容sklearn风格).

        返回一维numpy数组，与其他RiskModel保持一致。
        """
        self._require_fitted()
        raw_importances = self._model.feature_importances_
        if isinstance(raw_importances, np.ndarray) and raw_importances.ndim == 2:
            return raw_importances[0].astype(float)
        elif isinstance(raw_importances, list):
            return np.asarray(raw_importances[0], dtype=float)
        return np.asarray(raw_importances, dtype=float).ravel()

    def staged_predict(self, X: Union[np.ndarray, pd.DataFrame]) -> List[np.ndarray]:
        """阶段预测.

        返回每个迭代阶段的预测结果列表。

        :param X: 特征矩阵
        :type X: Union[np.ndarray, pd.DataFrame]
        :return: 预测结果列表，长度为n_estimators
        """
        self._require_fitted()
        X, _, _ = self._prepare_data(X, extract_target=True)
        return self._model.staged_predict(X)

    def staged_pred_dist(self, X: Union[np.ndarray, pd.DataFrame]) -> list:
        """阶段分布预测.

        返回每个迭代阶段的完整分布预测。

        :param X: 特征矩阵
        :type X: Union[np.ndarray, pd.DataFrame]
        :return: 分布对象列表
        """
        self._require_fitted()
        X, _, _ = self._prepare_data(X, extract_target=True)
        return self._model.staged_pred_dist(X)

    def plot_importance(self, max_num_features: int = 10, figsize: Tuple = (10, 6), **kwargs):
        """绘制特征重要性.

        :param max_num_features: 默认值为 ``10`` 。显示的最大特征数
        :type max_num_features: int
        :param figsize: 默认值为 ``(10, 6)`` 。图像大小
        :type figsize: Tuple
        :param kwargs: 其他绘图参数
        """
        import matplotlib.pyplot as plt

        self._require_fitted()
        importances = self.get_feature_importances()
        top_features = importances.head(max_num_features)

        fig, ax = plt.subplots(figsize=figsize)
        top_features.iloc[::-1].plot.barh(ax=ax, **kwargs)
        ax.set_title("NGBoost Feature Importance")
        ax.set_xlabel("Importance")
        return fig

    def save_model(self, path: str):
        """保存底层NGBoost模型（pickle格式）.

        :param path: 保存路径（.pkl格式）
        :type path: str
        """
        from ....utils import save_pickle

        self._require_fitted()
        save_pickle(self._model, path)
        self._save_score_transformer_sidecar(path)

    def load_model(self, path: str) -> "NGBoost":
        """加载底层NGBoost模型（pickle格式）.

        :param path: 模型路径（.pkl格式）
        :type path: str
        :return: self
        """
        from ....utils import load_pickle

        self._model = load_pickle(path)
        self._is_fitted = True
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = self._model.n_features
        self.feature_names_in_ = [f"feature_{i}" for i in range(self.n_features_in_)]
        self._feature_names_known_ = False
        self._evals_result = getattr(self._model, "evals_result", {})
        self._load_score_transformer_sidecar(path)
        return self

    def _convert_metrics(self, metrics: Union[str, List[str]]) -> Union[str, List[str]]:
        """转换评估指标名称.

        :param metrics: 指标名称或列表
        :return: 转换后的指标名称
        """
        # NGBoost使用NLL作为内部损失，评估指标通过evaluate方法处理
        metric_map = {
            "auc": "auc",
            "logloss": "logloss",
            "nll": "nll",
        }

        if isinstance(metrics, str):
            return metric_map.get(metrics.lower(), metrics)

        return [metric_map.get(m.lower(), m) for m in metrics]
