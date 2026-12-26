"""业务页与画布共用模型的参数绑定、逐折特征处理和 hscredit 超参数搜索。"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.pipeline import Pipeline

from hscredit.core.models._contracts import FeatureSchema
from hscredit.core.models._workflow import ModelWorkflowMixin
from .analysis import estimator_pipeline
from .flow_regressors import REGRESSORS, make_regressor
from .models import canonical_model_params, make_model


def transform_training(X, y, pending, fitted=()):
    """复用已拟合步骤，在训练折克隆和拟合待执行的变换器。

    **参数**

    :param X: 与标签逐行对应的特征矩阵。
    :param y: 与训练特征逐行对应的目标序列。
    :param pending: 需在当前训练折内克隆和拟合的步骤。
    :param fitted: 已拟合的变换步骤或筛选器。

    **输出结果**

    已拟合步骤列表与保留列名的训练 DataFrame。

    **演示样例**

    .. code-block:: python

        steps, transformed = transform_training(X, y, pending)
    """
    steps = list(fitted)
    for step in steps:
        X = step.transform(X)
    for pending_step in pending:
        if hasattr(pending_step, "build_for_fold"):
            step, labels = pending_step.build_for_fold(steps, y)
        else:
            step, labels = clone(pending_step), y
        X = step.fit_transform(X, labels)
        steps.append(step)
    if not isinstance(X, pd.DataFrame) or not X.shape[1]:
        raise ValueError("特征处理后须保留至少一个有名称的字段")
    return steps, X


def training_arguments(params, frame, original=None):
    """从字段名或逐行向量解析拟合参数，并调用原生样本参数长度校验。

    **参数**

    :param params: 当前节点的有效参数。
    :param frame: 当前上游输入的数据表。
    :param original: 筛选前的训练表，仅索引一致时用于解析参数列。

    **输出结果**

    可直接传给 fit 的参数字典。

    **演示样例**

    .. code-block:: python

        options = training_arguments({"sample_weight":"权重"}, train)
    """
    from hscredit.core.models._contracts import SAMPLE_PARAMETER_NAMES, split_sample_params

    result = dict(params or {})
    for name in SAMPLE_PARAMETER_NAMES & result.keys():
        value = result[name]
        if value is None:
            continue
        if isinstance(value, str):
            source = frame
            if value not in source and original is not None and original.index.equals(frame.index):
                source = original
            if value not in source:
                raise ValueError(f"训练参数 {name} 的字段不存在：{value}")
            value = source[value]
        result[name] = np.asarray(value)
    return split_sample_params(result, None, len(frame))


def fit_estimator(X, y, *, model, settings, seed, regression, pending, fitted, unlabeled, pretraining, fit_params, selector=None):
    """构造当前折的变换与估计器，可先用独立无标签分区预训练。

    **参数**

    :param X: 与标签逐行对应的特征矩阵。
    :param y: 与训练特征逐行对应的目标序列。
    :param model: 已登记的模型标识或 hscredit 原生模型类。
    :param settings: 底层估计器的构造参数。
    :param seed: 抽样、搜索或估计器使用的随机种子。
    :param regression: 为真时使用连续目标与回归指标。
    :param pending: 需在当前训练折内克隆和拟合的步骤。
    :param fitted: 已拟合的变换步骤或筛选器。
    :param unlabeled: 独立无标签训练表，仅供预训练使用。
    :param pretraining: 网络预训练的参数字典。
    :param fit_params: 传给估计器 fit 的参数，可包含逐样本数组。
    :param selector: 可选的编码后折内筛选器。

    **输出结果**

    已拟合的估计器或封装变换的 sklearn Pipeline。

    **演示样例**

    .. code-block:: python

        model = fit_estimator(X, y, fit_params={}, **recipe)
    """
    steps, transformed = transform_training(X, y, pending, fitted)
    if regression and model in REGRESSORS:
        estimator, native = make_regressor(model, settings, seed), False
    else:
        estimator, native = make_model(model, settings, seed)
        if regression:
            estimator.set_params(objective="regression")
    runtime = dict(fit_params)
    if unlabeled is not None:
        pretrain_X = unlabeled.loc[:, X.columns]
        for step in steps:
            pretrain_X = step.transform(pretrain_X)
        estimator.pretrain(pretrain_X, **pretraining)
        runtime["from_pretrained"] = True
    if regression and native and not steps:
        estimator.fit(transformed, y, **runtime)
        return estimator
    numeric = transformed.select_dtypes(include="number").columns.tolist()
    pipeline = estimator_pipeline(estimator, native, numeric, [c for c in transformed if c not in numeric])
    if selector is not None:
        # 页面筛选作用于编码后的输入，画布上游筛选则在 pending 中逐折重建。
        pipeline.steps.insert(-1, ("selection", clone(selector)))
    pipeline.fit(transformed, y, **{"model__" + key: value for key, value in runtime.items()})
    if model == "NGBRegressor" and not hasattr(estimator, "n_features_in_"):
        estimator.n_features_in_ = estimator.n_features
    if steps:
        pipeline = Pipeline([*((f"step_{i}", step) for i, step in enumerate(steps)), *pipeline.steps])
    pipeline.feature_schema_ = FeatureSchema.from_data(X)
    return pipeline


class _FoldModel(ModelWorkflowMixin, BaseEstimator):
    """原生 ModelTuner 使用的可克隆折内估计器，按每折数据重建预处理。

    **参数**

    :param recipe: 当前折的估计器、预处理与预训练配方。
    :param candidates: 当前试验覆盖的模型构造参数。

    **输出结果**

    返回 _FoldModel 实例。

    **演示样例**

    .. code-block:: python

        model = FoldClassifier(recipe, C=0.5)
    """

    def __init__(self, recipe, **candidates):
        """记录可由 sklearn 克隆的训练配方和搜索候选参数。

        **参数**

        :param recipe: 当前折的估计器、预处理与预训练配方。
        :param candidates: 当前试验覆盖的模型构造参数。

        **输出结果**

        None；配置保存在当前估计器实例。

        **演示样例**

        .. code-block:: python

            estimator = FoldClassifier(recipe, C=0.5)
        """
        self.recipe = recipe
        self.candidates = candidates

    def get_params(self, deep=True):
        """导出配方及平铺的候选参数以支持逐折克隆。

        **参数**

        :param deep: sklearn get_params 的兼容参数。

        **输出结果**

        sklearn 兼容的参数字典。

        **演示样例**

        .. code-block:: python

            params = estimator.get_params()
        """
        return {"recipe": self.recipe, **self.candidates}

    def fit(self, X, y, **fit_params):
        """用候选参数覆盖配方后，在当前折内构造并拟合预测器。

        **参数**

        :param X: 与标签逐行对应的特征矩阵。
        :param y: 与训练特征逐行对应的目标序列。
        :param fit_params: 传给估计器 fit 的参数，可包含逐样本数组。

        **输出结果**

        已保存 model_ 的当前实例。

        **演示样例**

        .. code-block:: python

            fitted = estimator.fit(X_train, y_train)
        """
        config = dict(self.recipe)
        # 固定参数与搜索候选先分别解析别名，避免固定 eta 覆盖本轮候选 learning_rate。
        model = config["model"]
        config["settings"] = {**canonical_model_params(model, config["settings"]), **canonical_model_params(model, self.candidates)}
        self.model_ = fit_estimator(X, y, **config, fit_params=fit_params)
        return self

    def predict(self, X):
        """调用已拟合预测器生成类别或连续值。

        **参数**

        :param X: 与标签逐行对应的特征矩阵。

        **输出结果**

        按输入行顺序的预测数组。

        **演示样例**

        .. code-block:: python

            prediction = estimator.predict(X_test)
        """
        return self.model_.predict(X)


class FoldClassifier(ClassifierMixin, _FoldModel):
    """通过分类估计器协议暴露逐折预测和正类概率。

    **参数**

    :param recipe: 当前折的估计器、预处理与预训练配方。
    :param candidates: 当前试验覆盖的模型构造参数。

    **输出结果**

    返回 FoldClassifier 实例。

    **演示样例**

    .. code-block:: python

        model = FoldClassifier(recipe, C=0.5)
    """

    @property
    def classes_(self):
        """暴露最终分类器的实际类别顺序。

        **参数**

        无。

        **输出结果**

        与 predict_proba 各列对应的类别数组。

        **演示样例**

        .. code-block:: python

            classes = estimator.classes_
        """
        return self.model_.classes_

    def predict_proba(self, X):
        """调用最终分类器输出各类别概率。

        **参数**

        :param X: 与标签逐行对应的特征矩阵。

        **输出结果**

        形状为 (样本数, 类别数) 的概率矩阵。

        **演示样例**

        .. code-block:: python

            proba = estimator.predict_proba(X_test)
        """
        return self.model_.predict_proba(X)


class FoldRegressor(RegressorMixin, _FoldModel):
    """通过回归估计器协议返回逐折连续预测。

    **参数**

    :param recipe: 当前折的估计器、预处理与预训练配方。
    :param candidates: 当前试验覆盖的模型构造参数。

    **输出结果**

    返回 FoldRegressor 实例。

    **演示样例**

    .. code-block:: python

        model = FoldRegressor(recipe, alpha=1.0)
    """

    pass


def search_dimensions(config):
    """调用原生搜索空间规范化并校验网格搜索的离散候选值。

    **参数**

    :param config: 本次调用的标签、搜索或任务配置。

    **输出结果**

    按参数名组织的搜索维度字典。

    **演示样例**

    .. code-block:: python

        dims = search_dimensions({"sampler":"grid","search_space":{"C":[0.1,1.0]}})
    """
    from hscredit.core.models.tuning.space_adapter import normalize_search_space

    space = config["search_space"]
    if not isinstance(space, dict) or not space:
        raise ValueError("请为超参数搜索节点配置非空搜索空间")
    dims = normalize_search_space(space)
    if config["sampler"] == "grid" and any(d["type"] != "categorical" or "prior" in d for d in dims.values()):
        raise ValueError("网格搜索需要为每个参数提供离散候选值列表")
    return dims


def train(X, y, *, recipe, fit_params, tuning):
    """根据 tuning 选择直接拟合或原生 tune 工作流，并提取最佳预测器。

    **参数**

    :param X: 与标签逐行对应的特征矩阵。
    :param y: 与训练特征逐行对应的目标序列。
    :param recipe: 当前折的估计器、预处理与预训练配方。
    :param fit_params: 传给估计器 fit 的参数，可包含逐样本数组。
    :param tuning: 搜索配置或执行后的调参摘要，视调用位置而定。

    **输出结果**

    已拟合模型与搜索摘要，直接拟合时摘要为 None。

    **演示样例**

    .. code-block:: python

        model, summary = train(X, y, recipe=recipe, fit_params={}, tuning=None)
    """
    if tuning is None:
        return fit_estimator(X, y, **recipe, fit_params=fit_params), None
    from hscredit.core.models.tuning.space_adapter import SearchSpaceAdapter

    dims = search_dimensions(tuning) if tuning["search_space"] else {}
    from .flow_search import resolve_metric, resolve_sampler

    metric = resolve_metric(tuning, recipe["regression"], execute=True)
    sampler = resolve_sampler(tuning, dims, recipe["seed"])
    estimator = FoldRegressor(recipe) if recipe["regression"] else FoldClassifier(recipe)
    estimator.target = y.name
    options = {"n_jobs": 1, "validation_fraction": tuning.get("validation_fraction", 0.2), **tuning.get("tuner_options", {})}
    best = estimator.tune(X, y, search_space=tuning["search_space"], fit_params=fit_params, metric=metric, sampler=sampler, cv=tuning["cv"], n_trials=tuning["n_trials"], direction=tuning.get("metric_direction", "minimize") if tuning["metric"] == "custom" else None, random_state=recipe["seed"], retention="summary", verbose=False, show_progress_bar=False, catch=(), **options)
    tuner = best.tuner
    adapter = SearchSpaceAdapter(tuning["search_space"]) if dims else None
    summary = {
        "指标": metric if isinstance(metric, str) else tuning["metric"],
        "优化方向": tuner.study_.direction.name.lower(),
        "验证方式": "单次留出" if tuning["cv"] is None else "交叉验证",
        **({"验证集比例": options["validation_fraction"]} if tuning["cv"] is None else {"折数": tuning["cv"]}),
        "采样方法": tuning.get("hub_package") if tuning["sampler"] == "hub" else tuning["sampler"],
        "最佳参数": {k: tuner.best_params_[k] for k in dims},
        "最佳得分": tuner.best_score_,
        "试验": [{"编号": t.number, "得分": t.value, "参数": adapter.public_params(t) if adapter else {}} for t in tuner.study_.trials if t.value is not None],
    }
    tuner.release_training_data()
    return best.model_, summary
