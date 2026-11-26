"""流程算子的固定算法、底层类与可编辑构造参数。"""

from dataclasses import dataclass, field
from functools import lru_cache
from importlib import import_module

from hscredit.core import encoders
from hscredit.core.binning import OptimalBinning
from hscredit.core.models import ProbabilityCalibrator
from hscredit.core.models.scorecard import score_transformer
from .models import model_catalog
from .flow_regressors import regressor_catalog
from .parameters import parameter_specs


@dataclass
class Algorithm:
    """把画布标识映射到原生类、固定算法参数与可选构造项。

    **参数**

    :param label: 在节点属性中展示的中文名称。
    :param family: 同一底层实现对应的算子族。
    :param fixed: 每种算法固定绑定的参数。
    :param class_name: 底层算法的 Python 类名。
    :param options: 传给选定原生算法的构造参数覆盖项。
    :param unavailable: 无法使用当前算法时显示的依赖原因。
    :param subgroup: 节点分类下的算法分组。

    **输出结果**

    返回 Algorithm 实例。

    **演示样例**

    .. code-block:: python

        algorithm = algorithm_catalog()["WOEEncoder"]
    """
    label: str
    family: str
    fixed: dict
    class_name: str
    options: dict = field(default_factory=dict)
    unavailable: str = ""
    subgroup: str = ""


ENCODERS = {name: getattr(encoders, name) for name in encoders.__all__ if name != "BaseEncoder"}
ENCODER_LABELS = {"WOEEncoder": "WOE 编码", "TargetEncoder": "目标编码", "CountEncoder": "计数编码",
                  "OneHotEncoder": "独热编码", "OrdinalEncoder": "序数编码", "QuantileEncoder": "分位数编码",
                  "CatBoostEncoder": "CatBoost 编码", "CardinalityEncoder": "高基数编码"}
BIN_LABELS = {"uniform": "等距", "quantile": "等频", "tree": "决策树", "chi": "卡方", "best_ks": "最优 KS",
              "best_iv": "最优 IV", "mdlp": "MDLP", "or_tools": "运筹优化", "cp_sat": "约束规划", "cart": "CART",
              "kmeans": "KMeans 聚类", "monotonic": "单调", "genetic": "遗传算法", "smooth": "平滑",
              "kernel_density": "核密度", "best_lift": "最优 LIFT", "target_bad_rate": "目标坏率"}
CALIBRATION_LABELS = {"platt": "Platt 校准", "isotonic": "保序校准", "beta": "Beta 校准", "histogram": "直方图校准"}
SCORE_CLASSES = {"standard": ("标准评分转换", score_transformer.StandardScoreTransformer),
                 "linear": ("线性评分转换", score_transformer.LinearScoreTransformer),
                 "quantile": ("分位数评分转换", score_transformer.QuantileScoreTransformer),
                 "boxcox": ("Box-Cox 评分转换", score_transformer.BoxCoxScoreTransformer)}


@lru_cache(maxsize=None)
def pretrain_options(model):
    """读取选定神经网络 pretrain 接口开放的参数。

    **参数**

    :param model: 已登记的模型标识或 hscredit 原生模型类。

    **输出结果**

    可配置的预训练参数字典；缺少可选依赖时为空。

    **演示样例**

    .. code-block:: python

        settings = pretrain_options("resnet")
    """
    info = model_catalog()[model]
    if not info["available"]:
        return {}
    cls = getattr(import_module(info["module"]),info["class_name"])
    return parameter_specs(cls.pretrain, include={"batch_size","early_stopping_rounds","validation_fraction","finetune_params"})


@lru_cache(maxsize=1)
def mining_options():
    """从 SingleFeatureRuleMiner 构造签名整理扩展参数。

    **参数**

    无。

    **输出结果**

    参数名到默认值、说明及候选值的映射。

    **演示样例**

    .. code-block:: python

        options = mining_options()
    """
    from hscredit.report.mining import SingleFeatureRuleMiner
    options = parameter_specs(SingleFeatureRuleMiner,exclude={"target","method","max_n_bins","min_lift","min_samples"})
    for name in ("min_n_bins","min_bin_size","n_jobs"):
        options[name]["default"] = 1
    return options


def algorithm_catalog():
    """枚举原生分箱、编码、校准、评分与模型节点。

    **参数**

    无。

    **输出结果**

    {节点标识: Algorithm}，含固定设置与本机可用状态。

    **演示样例**

    .. code-block:: python

        algorithms = algorithm_catalog()
    """
    result = {}
    for model, info in model_catalog().items():
        name = info["class_name"]
        if name == "CalibratedModel" or info["module"].endswith("calibration.methods"):
            continue
        package = info["module"].split(".")[3]
        subgroup = {"classical":"经典模型", "boosting":"提升模型", "net":"神经网络", "rules":"规则模型",
                    "scorecard":"评分卡", "calibration":"经典模型"}[package]
        result[name] = Algorithm(info["name"], "train_model", {"model": model}, name, unavailable=info["reason"], subgroup=subgroup)
        if subgroup == "神经网络":
            result[name+"Regressor"] = Algorithm(info["name"]+" 回归", "train_regression", {"model": model}, name, unavailable=info["reason"], subgroup=subgroup)
            reason = info["reason"]
            if model == "tabpfn" and not reason:
                try:
                    from hscredit.core.models.net._pfn_training import load_finetuning
                    load_finetuning()
                except (ImportError, OSError, RuntimeError, ValueError):
                    reason = "TabPFN 预训练需要支持微调的 tabpfn>=9.2 和 Python 3.10+"
            for suffix, family, task in [("Classifier","train_model","分类"), ("Regressor","train_regression","回归")]:
                result[name+"Semi"+suffix] = Algorithm(name+" 预训练＋"+task, family, {"model":model}, name, unavailable=reason, subgroup="半监督学习")
    for key, info in regressor_catalog().items():
        result[key] = Algorithm(info["name"], "train_regression", {"model":key}, key, unavailable=info["reason"], subgroup=info["group"])
    managed = {"target"}
    for name, cls in ENCODERS.items():
        options = parameter_specs(cls, exclude=managed | {"return_df", "features", "passthrough_target", "task", "model_type"})
        if "n_jobs" in options:
            options["n_jobs"]["default"] = 1
        if name == "GBMEncoder":
            for engine in ("XGBoost", "LightGBM", "CatBoost"):
                result[engine+name] = Algorithm(engine+" 编码", "encode_features", {"encoder": name, "model_type": engine.lower()}, name,
                                               options, model_catalog()[engine.lower()]["reason"])
        else:
            result[name] = Algorithm(ENCODER_LABELS[name], "encode_features", {"encoder": name}, name, options)
    for method, cls in OptimalBinning._method_classes().items():
        excluded = managed | {"method", "max_n_bins", "custom_objective"}
        options = {**parameter_specs(cls,exclude=excluded), **parameter_specs(OptimalBinning, exclude=excluded)}
        objectives = OptimalBinning.available_objectives(method)
        if objectives:
            options["objective"]["choices"] = [None,*objectives]
        else:
            options.pop("objective",None)
            options.pop("objective_params",None)
        options["n_jobs"]["default"] = 1
        if method == "smooth":
            options["smoothing_method"] = parameter_specs(cls)["method"]
        options["min_n_bins"]["default"] = options["min_bin_size"]["default"] = 1
        result[cls.__name__] = Algorithm(BIN_LABELS[method]+"分箱", "bin_features", {"method": method}, cls.__name__, options)
    for method, label in CALIBRATION_LABELS.items():
        cls = ProbabilityCalibrator.CALIB_METHODS[method]
        options = parameter_specs(cls)
        options["strategy"]["choices"] = ["uniform", "quantile"]
        if method == "isotonic":
            options["out_of_bounds"]["choices"] = ["clip", "nan", "raise"]
        result[cls.__name__] = Algorithm(label, "calibrate_model", {"method": method}, cls.__name__, options)
    for method, (label, cls) in SCORE_CLASSES.items():
        options = parameter_specs(cls)
        for name, default in (("direction", "descending"), ("lower", None), ("upper", None)):
            options[name]["default"] = default
        result[cls.__name__] = Algorithm(label, "score_model", {"method": method}, cls.__name__, options)
    return result

TRANSFORM_FAMILIES = {"bin_features","encode_features","woe_encode","null_filter","iv_filter"}


def native_transform(family, params, raw_features):
    """将节点配置映射为原生变换器的类及构造参数。

    **参数**

    :param family: 同一底层实现对应的算子族。
    :param params: 当前节点的有效参数。
    :param raw_features: 首次变换可用的原始列名；已有前序变换时传 None。

    **输出结果**

    原生变换器类和构造参数字典。

    **演示样例**

    .. code-block:: python

        cls, settings = native_transform("bin_features", {"method": "quantile"}, None)
    """
    from hscredit.core.selectors import IVSelector, NullSelector

    if family == "bin_features":
        settings = {"min_n_bins": 1, "min_bin_size": 1, "n_jobs": 1, **(params.get("options") or {})}
        return OptimalBinning, dict(method=params.get("method", "quantile"), max_n_bins=params.get("max_bins", 5), **settings)

    if family in {"null_filter", "iv_filter"}:
        cls, default = (NullSelector, 0.95) if family == "null_filter" else (IVSelector, 0.02)
        return cls, {"threshold": params.get("threshold", default), "n_jobs": 1}

    if family not in {"woe_encode", "encode_features"}:
        raise ValueError("未知的特征变换：" + family)
    encoder = "WOEEncoder" if family == "woe_encode" else params["encoder"]
    features = params.get("features") or (raw_features if encoder == "WOEEncoder" else None)
    settings = {"n_jobs": 1, **(params.get("options") or {})}
    if family == "woe_encode":
        settings["regularization"] = params.get("regularization", 1.0)
    if params.get("model_type") is not None:
        settings["model_type"] = params["model_type"]
    return ENCODERS[encoder], dict(features=features, **settings)
