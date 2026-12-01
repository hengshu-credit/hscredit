"""画布调参选项与 hscredit 的采样器和评分函数绑定。"""

import ast
import inspect
import re
from functools import lru_cache

from hscredit.core.models.losses import get_metric, list_metrics
from hscredit.core.models.tuning._metrics import Metric, TuningObjective
from hscredit.core.models.tuning._regression import RegressionMetric
from hscredit.core.models.tuning.tuning import TuningSampler

HUB_SAMPLERS = {**TuningSampler.OPTUNAHUB_SAMPLERS, "simulated_annealing": ("samplers/simulated_annealing", "SimulatedAnnealingSampler")}


@lru_cache(maxsize=1)
def search_catalog():
    """列出原生搜索器、分类/回归指标和扩展指标可用参数。

    **参数**

    无。

    **输出结果**

    供搜索节点表单使用的选项字典。

    **演示样例**

    .. code-block:: python

        choices = search_catalog()["samplers"]
    """

    def choice(value, label):
        """生成下拉列表中的算法选项。

        **参数**

        :param value: 运行时使用的选项值。
        :param label: 界面显示文本。

        **输出结果**

        包含 value 和 label 的字典。

        **演示样例**

        .. code-block:: python

            option = choice("grid", "网格搜索")
        """
        return {"value": value, "label": label}

    return {
        "samplers": {
            "Optuna": [choice(k, v) for k, v in TuningSampler.BUILTIN_SAMPLERS.items()],
            "OptunaHub": [choice(k, v[1]) for k, v in HUB_SAMPLERS.items()] + [choice("hub", "其他 OptunaHub 采样器")],
        },
        "metric_parameters": {**{k: str(inspect.signature(getattr(TuningObjective, k))) for k in TuningObjective.BUILTIN_OBJECTIVES if set(inspect.signature(getattr(TuningObjective, k)).parameters) - {"y_true", "y_prob", "kwargs"}}, **{"hscredit:" + r["标识"]: r["参数"] for r in list_metrics().to_dict("records")}},
        "metrics": {
            "通用": [choice("auto", "自动（分类 AUC / 回归 RMSE）"), choice("custom", "自定义 Python 指标")],
            "分类": [choice(k, k.upper()) for k in Metric.BUILTIN_METRICS],
            "回归": [choice(k, k.upper()) for k in RegressionMetric.BUILTIN_METRICS],
            "hscredit 指标": [choice("hscredit:" + row["标识"], row["用途"] + " · " + row["标识"]) for row in list_metrics().to_dict("records")],
        },
    }


def _metric_function(code):
    r"""检查自定义评分函数语法与签名，预览阶段不运行函数体。

    **参数**

    :param code: 待静态检查或在任务中运行的 Python 源码。

    **输出结果**

    通过校验的 Python AST 模块。

    **演示样例**

    .. code-block:: python

        tree = _metric_function("def metric(y_true,y_pred):\n    return 0.0")
    """
    try:
        tree = ast.parse(code)
        compile(tree, "<自定义指标>", "exec")
    except (ValueError, SyntaxError, RecursionError) as exc:
        raise ValueError(f"自定义指标代码有误：{exc}") from exc
    if len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef):
        fn = tree.body[0]
        args = fn.args
        if fn.name == "metric" and [p.arg for p in args.args] == ["y_true", "y_pred"] and not (args.posonlyargs or args.vararg or args.kwarg or args.kwonlyargs or args.defaults or fn.decorator_list):
            return tree
    raise ValueError("自定义指标须定义 def metric(y_true, y_pred)，导入语句可放在函数内")


def resolve_metric(config, regression=None, *, execute=False):
    """将搜索指标名绑定为内置指标标识或可调用评分函数。

    **参数**

    :param config: 本次调用的标签、搜索或任务配置。
    :param regression: 为真时使用连续目标与回归指标。
    :param execute: 是否在任务中构造可执行的自定义评分函数。

    **输出结果**

    指标名、callable，或静态校验自定义代码时的 None。

    **演示样例**

    .. code-block:: python

        metric = resolve_metric({"metric":"auto"}, regression=True)
    """
    key = config["metric"]
    params = config.get("metric_params") or {}
    if key == "custom":
        tree = _metric_function(config.get("metric_code", ""))
        if execute:
            namespace = {"__name__": "__hscredit_metric__"}
            exec(compile(tree, "<自定义指标>", "exec"), namespace)
            return namespace["metric"]
        return
    if key == "auto":
        return "rmse" if regression else "auc"
    if regression is not None and (key in RegressionMetric.BUILTIN_METRICS) != regression:
        raise ValueError("搜索指标与模型任务不符")
    registered = {item["value"] for item in search_catalog()["metrics"]["hscredit 指标"]}
    if key in registered or (key not in Metric.BUILTIN_METRICS and "hscredit:" + key in registered):
        if key.split(":")[-1] == "psi" and params.get("expected") is None:
            raise ValueError("PSI 指标需要在指标参数 expected 中配置基准分数数组")
        try:
            return get_metric(key.split(":")[-1], **params)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"指标参数无效：{exc}") from exc
    if key in TuningObjective.BUILTIN_OBJECTIVES and params:
        return TuningObjective.get(key, **params)
    if key not in Metric.BUILTIN_METRICS and key not in RegressionMetric.BUILTIN_METRICS:
        raise ValueError("未知的选模指标：" + key)
    if params:
        raise ValueError("所选指标不接受额外指标参数")
    return key


def validate_sampler(config):
    """检查采样器名称、Hub 包和网格搜索参数的来源。

    **参数**

    :param config: 本次调用的标签、搜索或任务配置。

    **输出结果**

    成功返回 None，冲突或未知配置抛出 ValueError。

    **演示样例**

    .. code-block:: python

        validate_sampler({"sampler":"grid"})
    """
    name = config["sampler"]
    if name == "hub":
        if not re.fullmatch(r"samplers/[a-zA-Z0-9_]+", config.get("hub_package", "")) or not config.get("hub_class", "").isidentifier():
            raise ValueError("请填写 OptunaHub 包路径 samplers/包名及采样器类名")
    elif name not in TuningSampler.BUILTIN_SAMPLERS and name not in HUB_SAMPLERS:
        raise ValueError("未知的采样方法：" + name)
    if name == "grid" and "search_space" in config.get("sampler_kwargs", {}):
        raise ValueError("网格采样器的 search_space 由节点搜索空间提供")


def resolve_sampler(config, dims, seed):
    """把画布搜索空间与参数传给 TuningSampler 工厂。

    **参数**

    :param config: 本次调用的标签、搜索或任务配置。
    :param dims: 由原生搜索空间适配器规范化的搜索维度。
    :param seed: 抽样、搜索或估计器使用的随机种子。

    **输出结果**

    实例化的 Optuna BaseSampler。

    **演示样例**

    .. code-block:: python

        sampler = resolve_sampler({"sampler":"random"}, {}, 42)
    """
    name = config["sampler"]
    kwargs = dict(config.get("sampler_kwargs") or {})
    if name == "grid":
        kwargs["search_space"] = {k: d["choices"] for k, d in dims.items()}
    if name in TuningSampler.BUILTIN_SAMPLERS or name in TuningSampler.OPTUNAHUB_SAMPLERS:
        return TuningSampler.create(name, **{"seed": seed, **kwargs})
    package, class_name = (config["hub_package"], config["hub_class"]) if name == "hub" else HUB_SAMPLERS[name]
    return TuningSampler.from_hub(package, class_name, **{"seed": seed, **kwargs})
