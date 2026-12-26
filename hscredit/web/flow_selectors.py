"""将 hscredit 公开的特征筛选器绑定到画布的数据分区及筛选结果端口。"""

import inspect
from dataclasses import dataclass, replace
from functools import lru_cache

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from hscredit.core import selectors
from .dictionary_labels import feature_map
from .flow_operators import Samples, fit_transforms, output_frames, save_frames
from .parameters import parameter_specs
from .targets import validate_columns
from .flow_fields import candidate_fields, preserve_context, META

SELECTORS = {name: cls for name in selectors.__all__ if inspect.isclass(cls := getattr(selectors, name)) and issubclass(cls, selectors.BaseFeatureSelector) and cls is not selectors.BaseFeatureSelector}
REFERENCE = {"PSISelector", "StabilityAwareSelector"}
ESTIMATORS = {"random_forest": RandomForestClassifier, "extra_trees": ExtraTreesClassifier, "logistic": LogisticRegression}
SUPERVISED = {"IVSelector", "KSSelector", "LiftSelector", "StabilityAwareSelector", "FeatureImportanceSelector", "NullImportanceSelector", "RFESelector", "SequentialFeatureSelector", "StepwiseSelector", "BorutaSelector", "FTestSelector", "MutualInfoSelector", "Chi2Selector"}
DEFAULT_STAGES = [{"method": "NullSelector"}, {"method": "VarianceSelector"}]


def selector_subgroup(name):
    """将具体筛选类归到画布的筛选方法分类。

    **参数**

    :param name: 结果名称或稳定的步骤标识。

    **输出结果**

    过滤法、包装法、嵌入法或组合筛选。

    **演示样例**

    .. code-block:: python

        selector_subgroup("VarianceSelector")
    """
    if name in {"CompositeFeatureSelector", "ScorecardFeatureSelection"}:
        return "组合筛选"
    if name in {"RFESelector", "SequentialFeatureSelector", "StepwiseSelector", "BorutaSelector"}:
        return "包装法"
    if name in {"FeatureImportanceSelector", "NullImportanceSelector"}:
        return "嵌入法"
    return "过滤法"


@lru_cache(maxsize=None)
def option_specs(method):
    """读取原生筛选器可编辑参数及平台执行默认值。

    **参数**

    :param method: 当前算子选择的算法或切分方式。

    **输出结果**

    构造参数说明字典。

    **演示样例**

    .. code-block:: python

        options = option_specs("IVSelector")
    """
    cls = SELECTORS[method]
    specs = parameter_specs(cls, exclude={"target", "target_rm", "binner", "oot_df", "selectors"})
    specs["n_jobs"]["default"] = 1
    if method == "StabilityAwareSelector":
        specs["random_state"]["default"] = 42
    signature = inspect.signature(cls).parameters
    if method == "RegexSelector":
        specs["pattern"] = {"default": ".*", "description": "用于匹配字段名称的正则表达式"}
    if "estimator" in signature and method != "StepwiseSelector":
        specs["estimator"] = {"default": "random_forest", "choices": list(ESTIMATORS), "description": "计算特征重要性或搜索字段组合时使用的分类器"}
        if method == "BorutaSelector":
            specs["estimator"].update(default="auto", choices=["auto", *ESTIMATORS])
        specs["estimator_params"] = {"default": {}, "description": "基础分类器的构造参数（JSON 对象）"}
    choices = {"strategy": ["sequential", "intersection"], "corr_method": ["pearson", "spearman", "kendall"], "tie_policy": ["fractional", "legacy"], "missing_policy": ["exclude", "legacy"]}
    if method == "CorrSelector":
        choices["method"] = choices["corr_method"]
    if method == "StepwiseSelector":
        choices.update(estimator=["logit", "ols"], direction=["forward", "backward", "both"], criterion=["aic", "bic", "ks", "auc"])
    if method == "SequentialFeatureSelector":
        choices["direction"] = ["forward", "backward"]
    for key, values in choices.items():
        if key in specs:
            specs[key]["choices"] = values
    return specs


def build_selector(method, options, target=None, reference=None):
    """将登记的构造参数、基础估计器和可选对照集绑定到原生筛选器。

    **参数**

    :param method: 当前算子选择的算法或切分方式。
    :param options: 传给选定原生算法的构造参数覆盖项。
    :param target: 主标签列名或标签定义。
    :param reference: 对照分区，用于稳定性筛选。

    **输出结果**

    尚未拟合的 hscredit 筛选器实例。

    **演示样例**

    .. code-block:: python

        selector = build_selector("VarianceSelector", {"threshold":0.0})
    """
    if method not in SELECTORS or not isinstance(options, dict):
        raise ValueError("请选择有效的筛选器及参数对象")
    specs = option_specs(method)
    params = {"n_jobs": 1, **options}
    if method == "StabilityAwareSelector":
        params.setdefault("random_state", specs["random_state"]["default"])
    if method == "CompositeFeatureSelector":
        stages = params.pop("selectors", DEFAULT_STAGES)
        if not isinstance(stages, list) or not stages:
            raise ValueError("组合筛选至少需要一个子筛选器")
        children = []
        for stage in stages:
            if not isinstance(stage, dict) or set(stage) - {"method", "options"} or stage.get("method") not in SELECTORS or stage["method"] == method:
                raise ValueError("组合筛选的子步骤配置无效")
            children.append(build_selector(stage["method"], stage.get("options", {}), target, reference))
    unknown = params.keys() - specs.keys()
    if unknown:
        raise ValueError("不支持的筛选参数：" + "、".join(sorted(unknown)))
    for key, value in params.items():
        if "choices" in specs[key] and value not in specs[key]["choices"]:
            raise ValueError(f"筛选参数 {key} 的取值无效")
    if "estimator_params" in specs:
        key = params.pop("estimator", specs["estimator"]["default"])
        settings = params.pop("estimator_params", {})
        if not isinstance(settings, dict):
            raise ValueError("基础分类器参数需要 JSON 对象")
        if key == "auto":
            if settings:
                raise ValueError("自定义分类器参数时请选择基础分类器")
        else:
            params["estimator"] = ESTIMATORS[key](**{"random_state": 42, "n_jobs": 1, **settings})
    if method == "RegexSelector":
        params.setdefault("pattern", ".*")
    if method == "CompositeFeatureSelector":
        params["selectors"] = children
    if method in REFERENCE:
        params["oot_df"] = reference
    return SELECTORS[method](target=target, **params)


def uses_target(method, options, *, include_optional=False):
    """判断单个或组合筛选步骤拟合时是否需要标签。

    **参数**

    :param method: 当前算子选择的算法或切分方式。
    :param options: 传给选定原生算法的构造参数覆盖项。
    :param include_optional: 是否计入可选的目标依赖。

    **输出结果**

    布尔值。

    **演示样例**

    .. code-block:: python

        uses_target("IVSelector", {})
    """
    if include_optional and (method == "CorrSelector" or options.get("bin_params")):
        return True
    if method == "CompositeFeatureSelector":
        return any(uses_target(s["method"], s.get("options", {}), include_optional=include_optional) for s in options.get("selectors", DEFAULT_STAGES))
    if method == "ScorecardFeatureSelection":
        iv, corr = options.get("iv_threshold", 0.02), options.get("corr_threshold", 0.7)
        return (iv is not None and iv is not False) or (corr is not None and corr is not False and options.get("corr_weights") is None)
    return method in SUPERVISED


@dataclass
class Selection:
    """同时输出筛后数据和可供其他分区复用的已拟合筛选器。

    **参数**

    :param out: 已转换的结果表或筛选结果。
    :param fitted: 已拟合的变换步骤或筛选器。
    :param meanings: 筛选前的字段含义，包含最终被剔除的特征。

    **输出结果**

    返回 Selection 实例。

    **演示样例**

    .. code-block:: python

        selected = fit_selector(samples, method="VarianceSelector")
    """

    out: object
    fitted: object
    meanings: dict = None


@dataclass
class SelectorStage:
    """描述需要在每一折重新拟合的筛选步骤及对照集变换前缀。

    **参数**

    :param method: 当前算子选择的算法或切分方式。
    :param options: 传给选定原生算法的构造参数覆盖项。
    :param target: 主标签列名或标签定义。
    :param reference: 对照分区，用于稳定性筛选。
    :param features: 按模型输入顺序排列的候选字段列表。
    :param prefix_count: 对照数据应复用的前置变换数。

    **输出结果**

    返回 SelectorStage 实例。

    **演示样例**

    .. code-block:: python

        stage = SelectorStage("IVSelector", {}, "坏样本", None, ["年龄"], 0)
    """

    method: str
    options: dict
    target: str
    reference: object
    features: list
    prefix_count: int

    def build_for_fold(self, steps, y):
        """在当前训练折重建筛选器，对照表仅使用该折已拟合的前置变换。

        **参数**

        :param steps: 该训练折内已经拟合的前置变换。
        :param y: 与训练特征逐行对应的目标序列。

        **输出结果**

        原生筛选器和应传给它的标签或 None。

        **演示样例**

        .. code-block:: python

            selector, labels = stage.build_for_fold(fitted_steps, y)
        """
        reference = self.reference
        if reference is not None and self.prefix_count:
            reference = reference[self.features]
            for step in steps[-self.prefix_count :]:
                reference = step.transform(reference)
        selector = build_selector(self.method, self.options, self.target or None, reference)
        return selector, y if uses_target(self.method, self.options, include_optional=True) else None


@dataclass
class PipelineSelection:
    """组合已拟合的前置步骤和筛选器，对独立分区复用同一变换。

    **参数**

    :param features: 按模型输入顺序排列的候选字段列表。
    :param target: 主标签列名或标签定义。
    :param steps: 筛选前需要复用的已拟合变换器。
    :param selector: 已拟合的底层筛选器。

    **输出结果**

    返回 PipelineSelection 实例。

    **演示样例**

    .. code-block:: python

        projection = PipelineSelection(["年龄"], "坏样本", steps, selector)
    """

    features: list
    target: str
    steps: list
    selector: selectors.BaseFeatureSelector

    def transform(self, frame):
        """顺序复用已拟合的前置变换与筛选器。

        **参数**

        :param frame: 当前上游输入的数据表。

        **输出结果**

        保留目标列的新 DataFrame。

        **演示样例**

        .. code-block:: python

            filtered = fitted_selection.transform(test)
        """
        X = frame[self.features]
        for step in self.steps:
            X = step.transform(X)
        out = self.selector.transform(X)
        return out.assign(**{self.target: frame[self.target]}) if self.target in frame else out


def fit_selector(data, reference=None, *, method, target="", features=None, options=None):
    """在训练分区拟合原生筛选器，将同一拟合状态用于评估集。

    **参数**

    :param data: 当前输入数据表或建模样本对象，具体类型由节点端口决定。
    :param reference: 对照分区，用于稳定性筛选。
    :param method: 已登记的 hscredit 筛选器类或其名称，例如 VarianceSelector。
    :param target: 主标签列名或标签定义。
    :param features: 按模型输入顺序排列的候选字段列表。
    :param options: 传给选定原生算法的构造参数覆盖项。

    **输出结果**

    Selection，out 为筛后数据，fitted 可连接独立分区。

    **演示样例**

    .. code-block:: python

        result = fit_selector(samples, method="IVSelector", options={"threshold":0.02})
    """
    if isinstance(method, type):
        if SELECTORS.get(method.__name__) is not method:
            raise ValueError("请选择目录中登记的 hscredit 筛选器类")
        method = method.__name__
    paired = isinstance(data, Samples)
    train = data.train if paired else data
    if paired:
        target, features = data.target, data.features
    else:
        labels = train.attrs.get(META, {}).get("labels", [])
        target = target or (labels[0] if labels else "")
        allowed = candidate_fields(train)
        if set(features or []) - set(allowed):
            raise ValueError("筛选字段不能包含标签来源或报告专用字段")
        features = features or [name for name in allowed if name != target]
    if target and (target not in train or target in features):
        raise ValueError("目标字段须存在，并与输入特征分开")
    validate_columns(train, features)
    options = options or {}
    prefix = []
    original_reference = reference
    X = train.loc[:, features]
    if paired and (data.steps or data.fitted_steps):
        prefix, X = fit_transforms(data)
        if reference is not None:
            reference = reference[features]
            for step in prefix:
                reference = step.transform(reference)
    selector = build_selector(method, options, target or None, reference)
    if not target and uses_target(method, options):
        raise ValueError("该筛选器需要目标字段")
    y = train[target] if target and uses_target(method, options, include_optional=True) else None
    if y is not None:
        X, y = X.loc[y.notna()], y.dropna()
    selector.fit(X, y)
    if paired:
        stage = SelectorStage(method, options, target, original_reference, features, len(prefix))
        lineage = dict(search_origin=data.search_origin or data, search_steps=(*(data.search_steps or data.fitted_steps), *data.steps, stage))
    meanings = feature_map(train, features)
    if prefix:
        out = replace(data, steps=(), fitted_steps=(*prefix, selector), **lineage)
        return Selection(out, PipelineSelection(features, target, prefix, selector), meanings)
    out = preserve_context(selector.transform(train), train)
    if paired:
        report_train = data.report_train
        if report_train is not None:
            report_train = preserve_context(selector.transform(report_train), report_train)
        out = Samples(out, preserve_context(selector.transform(data.test), data.test), list(selector.selected_features_), target, report_train=report_train, **lineage)
    return Selection(out, selector, meanings)


def apply_selection(fitted, data):
    """将训练时学到的筛选结果应用到另一张表。

    **参数**

    :param fitted: 已拟合的变换步骤或筛选器。
    :param data: 当前输入数据表或建模样本对象，具体类型由节点端口决定。

    **输出结果**

    使用训练分区已有筛选结果投影后的 DataFrame。

    **演示样例**

    .. code-block:: python

        filtered_test = selection.apply_selection(selected.fitted, test)
    """
    return preserve_context(fitted.transform(data), data)


def save_selection(result, directory, name, terminal=False):
    """保存原生筛选报告、字段明细及终点数据。

    **参数**

    :param result: 需保存的 Selection 结果。
    :param directory: 当前任务的制品输出目录。
    :param name: 结果名称或稳定的步骤标识。
    :param terminal: 是否为终点，决定是否额外输出筛后数据文件。

    **输出结果**

    汇总表、明细表与制品文件名列表。

    **演示样例**

    .. code-block:: python

        summary, details, files = save_selection(selected, output, "n4", terminal=True)
    """
    selector = result.fitted.selector if isinstance(result.fitted, PipelineSelection) else result.fitted
    summary, details = selector.report()
    if result.meanings and "特征" in details:
        details.insert(details.columns.get_loc("特征") + 1, "字段含义", details["特征"].map(result.meanings).fillna(""))
    filename = f"selection_{name}.csv"
    details.to_csv(directory / filename, index=False, encoding="utf-8-sig")
    files = [filename]
    if terminal:
        data = result.out
        if isinstance(result.fitted, PipelineSelection):
            frames = {key: preserve_context(result.fitted.transform(frame), frame) for key, frame in output_frames(data).items()}
        else:
            frames = output_frames(data) if isinstance(data, Samples) else data
        files.extend(save_frames(frames, directory, name))
    return summary, details, files
