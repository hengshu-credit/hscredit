"""平台可配置的底层调用、参数目录及任务作用域校验。"""

import inspect
import json
import re
from functools import lru_cache
from typing import Literal, get_args, get_origin

from hscredit.core.binning import OptimalBinning
from .explore_time import exploration_offset


def parameter_specs(target, *, exclude=(), include=None):
    """读取当前安装版本的具名关键字参数、可序列化默认值及中文参数说明。"""
    doc = inspect.getdoc(target) or ""
    if inspect.isclass(target):
        doc += "\n" + (inspect.getdoc(target.__init__) or "")
    # Sphinx 的参数正文可跨行，直到下一项指令或未缩进的章节开始。
    parameter_docs = r"^[ \t]*:param (\w+):[ \t]*(.*?)(?=\n[ \t]*:\w|\n\S|\Z)"
    descriptions = {name: text.strip().replace("``", "") for name, text in re.findall(parameter_docs, doc, re.MULTILINE | re.DOTALL)}
    specs = {}
    for name, param in inspect.signature(target).parameters.items():
        if name in exclude or (include is not None and name not in include):
            continue
        if param.kind not in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY) or param.default is param.empty:
            continue
        try:
            value = json.loads(json.dumps(param.default, allow_nan=False))
        except (TypeError, ValueError):
            continue
        specs[name] = {"default": value, "description": descriptions.get(name, "")}
        if get_origin(param.annotation) is Literal:
            specs[name]["choices"] = list(get_args(param.annotation))
        if name in {"monotonic", "monotonic_x", "monotonic_y"}:
            from hscredit.core.binning import MonotonicBinning, OptimalBinning2D

            if target in (OptimalBinning, OptimalBinning2D):
                # 工作流和画布共享分箱目录。True 表示自动判断，None 保留显式传空的语义。
                specs[name]["choices"] = [False, True, *(mode for mode in MonotonicBinning.VALID_MONOTONIC_MODES if isinstance(mode, str)), None]
    return specs


# 工作台绑定样本、标签和文件，统一维护输出契约。其余选项按安装版本的公开签名自动发现。
_BOUND = set("self data datasets model models X_train y_train X_test y_test X_oot y_oot features feature target y val_df overdue dpds del_grey overdue_operator handle_missing_target amount rules binner prior_rules save filepath output_dir style_excel ax axes sample_weight positive_class pos_label parallel_config show_progress progress_callback batch_callback callbacks mode return_result return_type return_rules return_binner transactional".split())
_BIN_INPUTS = "method max_n_bins min_bin_size prebinning prebinning_params bin_params missing_separate monotonic n_jobs parallel_backend"
_WEB_DESCRIPTIONS = {
    "binning_fallback": "仅对约束无解的字段逐步放宽样本量、箱数、单调性和最低坏率限制，必要时改用单个普通箱。报告保留降级明细。",
    "n_jobs": "并行预算。1 表示串行，-1 表示自动分配，受任务进程的 CPU 预算限制。",
    "dpi": "保存图片的分辨率，单位为每英寸点数。",
    "figsize": "图像宽度和高度，单位为英寸。",
    "curve": "绘制内容。ks 只绘制 KS 曲线，roc 只绘制 ROC 曲线，both 同时绘制两条曲线。",
    "sampler": "选择 Optuna 采样器，对应构造选项在采样器参数组配置。",
    "include_sample_records": "在模型部署需求表中输出最多 5 条训练样例。",
    "background_size": "SHAP 背景抽样数，设为 null 时使用全部可用背景样本。",
    "left_top_n": "左侧显示的特征数，设为 null 时显示全部特征。",
    "right_top_n": "右侧依赖图显示的特征数。",
}


def _library_specs(target, managed=()):
    """按实际签名增补扩展项，排除私有入口、数据源、回调及输出路径。"""
    reserved = _BOUND | set(managed)
    for name in inspect.signature(target).parameters:
        if name.startswith("_") or name in {"callback", "path", "file", "filename", "output", "writer"} or name.endswith(("_callback", "_callbacks", "_path", "_file", "_dir", "_filename")):
            reserved.add(name)
    return parameter_specs(target, exclude=reserved)


def _group(label, target, managed="", **defaults):
    params = _library_specs(target, managed.split())
    for name, default in defaults.items():
        if name in params:
            params[name].update(default=default, description=_WEB_DESCRIPTIONS[name])
    return {"label": label, "params": params}


BIN_COMMON = {"target", "method", "min_n_bins", "max_n_bins", "min_bin_size", "parallel_config", "custom_objective"}
SCOPES = {
    "single": ["binning", "bin_table", "bin_plot", "trend_plot", "target_plot"],
    "pair": ["binning", "pair_binning", "bin_table", "bin_plot", "trend_plot", "target_plot", "pair_plot"],
    "binary": ["binning", "binary_tree", "tree_report", "tree_plot", "bin_table", "bin_plot", "trend_plot", "target_plot"],
    "multiway": ["binning", "multiway_tree", "tree_report", "tree_plot", "bin_table", "bin_plot", "trend_plot", "target_plot"],
    "ruleset": ["binning", "ruleset_analysis", "rule_report", "swap_report"],
    "third_party": ["binning", "feature_report", "feature_bins", "excel_writer"],
    # 保留历史任务的绘图配置读取能力，页面只展示参与探索计算的参数。
    "explore": ["summary", "trend_plot", "target_plot", "pair_binning", "pair_plot"],
    "model": ["binning", "selector", "score_transform", "tuner", "model_report", "model_excel", "importance", "model_bins", "roc", "ks", "lift", "confusion", "sampler", "comparison"],
    "explain": ["sample_shap"],
    "legacy_strategy": ["binning"],
}


@lru_cache(maxsize=1)
def parameter_catalog():
    from .exploration_binning import _TREND_OPTIONS
    from hscredit.utils.pandas_extensions import _summary_method
    from sklearn.tree import DecisionTreeClassifier
    from matplotlib.lines import Line2D
    from seaborn import heatmap
    from hscredit.core.binning import OptimalBinning2D
    from hscredit.core.models import ModelTuner, TuningSampler, ProbabilityScoreCard
    from hscredit.core.models.scorecard.score_transformer import BoxCoxScoreTransformer, QuantileScoreTransformer, StandardScoreTransformer
    from hscredit.core.selectors import IVSelector
    from hscredit.core.rules import Rule
    from hscredit.core.viz import bin_plot, bin_2d_plot, bin_overdues_plot, bin_trend_plot, roc_plot, ks_plot, lift_plot, confusion_matrix_plot
    from hscredit.core.viz.tree_plots import DecisionTreeViz, plot_tree_matplotlib
    from hscredit.report import compare_models
    import optuna
    from hscredit.core.viz import plot_model_sample_shap, plot_model_feature_importance
    from hscredit.excel import ExcelWriter
    from hscredit.report import auto_feature_analysis, ModelReport, ruleset_analysis, swap_out_report, feature_bin_stats
    from hscredit.report.mining import ManualTreeExtractor, MultiwayTreeExtractor

    methods = {}
    for name, cls in OptimalBinning._method_classes().items():
        params = _library_specs(cls, BIN_COMMON)
        objectives = OptimalBinning.available_objectives(name)
        if objectives:
            params["objective"]["choices"] = [None, *objectives]
        if name == "smooth":
            params["smoothing_method"] = parameter_specs(cls)["method"]
        methods[name] = params
    wrapper = _library_specs(OptimalBinning, BIN_COMMON | {"objective", "objective_params"})
    wrapper.update(
        {
            "lift_refine": {"description": "启用 LIFT 细化，默认随分箱方法和约束变化"},
            "lift_focus_weight": {"default": 3.0, "description": "LIFT 细化时的尾部风险权重"},
            "sample_stability_weight": {"default": 0.2, "description": "LIFT 细化时的样本稳定性权重"},
            "lift_refine_max_bins": {"description": "细化搜索的分箱数上限，默认沿用最多分箱数"},
            "monotonic_bonus_weight": {"default": 0.4, "description": "LIFT 细化时的单调性奖励权重"},
        }
    )
    groups = {
        "binning": {"label": "一维分箱", "params": wrapper, "methods": methods},
        "pair_binning": {"label": "二维分箱", "params": _library_specs(OptimalBinning2D, BIN_COMMON)},
        # 策略图接收已经拟合的分箱器或统计表，重新拟合的选项在此不会生效。
        "bin_plot": _group("单变量分箱图", bin_plot, _BIN_INPUTS + " result", dpi=110),
        "trend_plot": _group("时间与分组趋势图", bin_trend_plot, _BIN_INPUTS + " date group freq special_codes", dpi=110),
        "target_plot": _group("多标签分箱图", bin_overdues_plot, _BIN_INPUTS + " bin_table shared_bins", dpi=110),
        "pair_plot": _group("二维分箱图", bin_2d_plot, _BIN_INPUTS + " x1 x2", dpi=110),
        "tree_plot": _group("树图", DecisionTreeViz, "backend feature_names", dpi=110),
        "rule_report": _group("单规则与组合规则报告", Rule.report),
        "model_bins": _group("评分分箱表", ModelReport.get_bin_table, "dataset max_n_bins label labels"),
        "selector": _group("训练折内特征筛选", IVSelector, "threshold target_rm"),
        "score_transform": _group("概率转评分", ProbabilityScoreCard, "base_score pdo prefit"),
        "roc": _group("ROC 图", roc_plot, "score_direction", figsize=[8, 5], dpi=110),
        "ks": _group("KS 图", ks_plot, "score_direction", figsize=[8, 5], curve="ks", dpi=110),
        "lift": _group("LIFT 图", lift_plot, "min_n_bins min_bin_size", figsize=[8, 5], dpi=110),
        "confusion": _group("混淆矩阵图", confusion_matrix_plot, figsize=[8, 5], dpi=110),
        "comparison": _group("模型对比报告", compare_models, "n_jobs"),
        "bin_table": _group("分箱统计表", feature_bin_stats, _BIN_INPUTS + " return_cols verbose"),
        "binary_tree": _group("二叉树", ManualTreeExtractor, "max_depth min_samples_leaf random_state n_jobs rule_filter"),
        "multiway_tree": _group("多叉树", MultiwayTreeExtractor, "max_depth max_n_bins min_samples_leaf n_jobs rule_filter"),
        "tree_report": _group("树规则报告", ManualTreeExtractor.report, "date group freq methods bin_params"),
        "ruleset_analysis": _group("规则累积分析", ruleset_analysis, "n_jobs"),
        "swap_report": _group("策略迭代报告", swap_out_report, "n_jobs date group freq methods bin_params"),
        "feature_report": _group("三方特征报告", auto_feature_analysis, "date freq dropna writer_params bin_params corr pictures margins n_jobs parallel_backend long_format", binning_fallback=True),
        "feature_bins": _group("三方分箱统计表", feature_bin_stats, _BIN_INPUTS + " desc verbose margins long_format"),
        "excel_writer": _group("Excel 样式", ExcelWriter, "style_sheet_name"),
        "summary": _group("字段概况", _summary_method, n_jobs=1),
        "model_report": _group("模型评估", ModelReport, "prediction_method prediction_kwargs show_weighted_metrics", n_jobs=1),
        "model_excel": _group("模型 Excel 报告", ModelReport.to_excel, "max_n_bins date freq group", include_sample_records=False),
        "tuner": _group("模型调参", ModelTuner, "model_class search_space fixed_params model_params metric direction metric_names objective objective_kwargs sampler_kwargs storage study_name load_if_exists cv random_state verbose study pruner fit_params fit_params_factory trial_objective artifact_dir store_models retention loss", sampler="random", n_jobs=1),
        "importance": _group("模型解释图", plot_model_feature_importance, "show importance_source shap_values feature_importance prediction_method", background_size=50, left_top_n=20, right_top_n=3, dpi=110),
        "sample_shap": _group("样本解释图", plot_model_sample_shap, "show prediction_method", background_size=50, dpi=110),
    }
    # 只合并明确透传到下游的关键字；例如 Rule.report 的 **kwargs 不接受任意指标名。
    groups["binary_tree"]["params"].update(_library_specs(DecisionTreeClassifier, {"max_depth", "min_samples_leaf", "random_state", "min_samples_split"}))
    groups["tree_plot"]["params"].update(parameter_specs(plot_tree_matplotlib, include={"show_stats", "show_gini"}))
    groups["swap_report"]["params"].update(parameter_specs(swap_out_report, include={"features"}))
    groups["swap_report"]["params"].update(parameter_specs(Rule.report, include={"desc", "filter_cols", "long_format"}))
    groups["tuner"]["params"].update(parameter_specs(ModelTuner.fit, include={"timeout", "gc_after_trial"}))
    groups["model_report"]["params"]["feature_psi_params"] = {"description": "特征 PSI 的分箱参数，省略时每箱最少样本数沿用任务设置。"}
    groups["score_transform"]["params"].update(parameter_specs(BoxCoxScoreTransformer, include={"lmbda", "shift"}))
    groups["score_transform"]["params"].update(parameter_specs(QuantileScoreTransformer, include={"n_quantiles"}))
    groups["score_transform"]["params"].update(parameter_specs(StandardScoreTransformer, include={"step"}))
    groups["score_transform"]["params"]["method"]["choices"] = ["standard", "linear", "quantile", "boxcox"]
    groups["model_excel"]["params"]["feature_info"]["description"] = "模型部署需求中的入模变量信息，填写由记录对象组成的 JSON 数组"
    groups["model_excel"]["params"]["loc_cols"]["description"] = "开启逐行样例后，展示训练集中的定位字段名或字段名数组，不能与入模特征重名"
    for scope in ("roc", "ks", "lift", "confusion"):
        groups[scope]["params"]["title"] = {"description": "图表标题，省略时由模型名称和图表类型自动生成。"}
    groups["roc"]["params"]["label"] = {"description": "曲线标签，省略时使用模型名称。"}
    for scope in ("roc", "lift"):
        fixed = {"linewidth", "color", "pickradius"}
        if scope == "lift":
            fixed.update({"marker", "markersize"})
        groups[scope]["params"].update(_library_specs(Line2D, fixed))
    groups["confusion"]["params"].update(_library_specs(heatmap, {"annot", "fmt", "cmap", "square", "xticklabels", "yticklabels", "cbar_ax", "mask"}))
    # 采样器还可接收由安装版本新增的关键字，由具体采样器的签名校验。
    samplers = {}
    for name, cls_name in TuningSampler.BUILTIN_SAMPLERS.items():
        sampler_cls = getattr(optuna.samplers, cls_name, None)
        if sampler_cls is not None:
            samplers[name] = _library_specs(sampler_cls, {"seed", "search_space", "constraints_func", "after_trial_strategy", "child_generation_strategy", "elite_population_selection_strategy", "independent_sampler", "source_trials", "gamma", "weights", "categorical_distance_func"})
    groups["selector"]["params"]["n_jobs"]["description"] = "IV 筛选默认为 1，缺失率筛选采用筛选器默认预算"
    groups["selector"]["params"]["n_jobs"].pop("default")
    groups["sampler"] = {"label": "采样器构造参数", "params": {}, "variants": samplers}
    for group in groups.values():
        group["custom"] = True
    groups["tuner"]["params"]["sampler"]["choices"] = list(samplers)
    for scope in ("binning", "pair_binning"):
        groups[scope]["params"]["n_jobs"].update(default=1, description=_WEB_DESCRIPTIONS["n_jobs"])
    for name in ("method_x", "method_y"):
        groups["pair_binning"]["params"][name]["choices"] = [None, *OptimalBinning.VALID_METHODS]
    groups["summary"]["params"]["model_type"]["choices"] = [None, "randomforest", "rf", "logistic", "xgboost", "lightgbm", "catboost"]
    groups["excel_writer"]["params"]["system"]["choices"] = [None, "mac", "windows", "linux"]
    for group in ("summary", "model_excel", "model_bins"):
        groups[group]["params"]["method"]["choices"] = OptimalBinning.VALID_METHODS
    groups["model_report"]["params"]["binning_reference"]["choices"] = ["train", "independent"]
    groups["summary"]["params"]["psi_method"]["choices"] = ["random_split", "group", "date"]
    # 探索页使用浏览器图表，预览的二维计算固定串行。
    explore = {
        "trend_plot": sorted(_TREND_OPTIONS),
        "pair_binning": [key for key in groups["pair_binning"]["params"] if key != "n_jobs"],
        "target_plot": [],
        "pair_plot": [],
    }
    return {"methods": OptimalBinning.VALID_METHODS, "groups": groups, "scopes": SCOPES, "scope_fields": {"explore": explore}}


def library_options(config, scope):
    return config.get("library_params", {}).get(scope, {})


def model_report_options(config):
    options = library_options(config, "model_report")
    return {
        "n_jobs": 1,
        **options,
        "feature_psi_params": {"min_bin_size": config["min_bin_size"], **options.get("feature_psi_params", {})},
        "binning_constraints": {key: config[key] for key in ("min_bin_size", "min_n_bins") if key in config},
    }


def model_excel_options(config):
    defaults = {"include_sample_records": False}
    dimensions = {key: config[key] for key in ("amount", "date", "group", "freq") if config.get(key)}
    options = {**defaults, **dimensions, "max_n_bins": config["max_n_bins"], **library_options(config, "model_excel")}
    if options.get("feature_info") is not None:
        import pandas as pd

        options["feature_info"] = pd.DataFrame(options["feature_info"])
    return options


def report_identifiers(config):
    """定位字段仅在训练样例导出时使用，不参与拟合或预测。"""
    loc = library_options(config, "model_excel").get("loc_cols")
    if loc is None:
        return []
    if isinstance(loc, str):
        loc = [loc]
    if not isinstance(loc, list) or not loc or not all(isinstance(name, str) and name.strip() for name in loc):
        raise ValueError("loc_cols 需要字段名或非空字段名数组")
    return loc


def binning_params(config):
    return {**{k: config[k] for k in ("method", "min_n_bins", "max_n_bins", "min_bin_size")}, **library_options(config, "binning")}


def _validate_feature_report(config):
    report = library_options(config, "feature_report")
    if "suffix" in report and not isinstance(report["suffix"], str):
        raise ValueError("图片文件名后缀 suffix 需要字符串")
    if any(char in report.get("suffix", "") for char in ("/", "\\", "\0")):
        raise ValueError("图片文件名后缀 suffix 不能包含路径")
    if "binning_fallback" in report and not isinstance(report["binning_fallback"], bool):
        raise ValueError("分箱降级 binning_fallback 需要布尔值")
    if "score_direction" in report:
        direction = report["score_direction"]
        directions = direction.values() if isinstance(direction, dict) else [direction]
        if any(item not in ("auto", "higher_risk", "higher_safe") for item in directions):
            raise ValueError("score_direction 仅支持 auto、higher_risk、higher_safe 或按字段指定方向的字典")
    bins = library_options(config, "feature_bins")
    if "round_digits" in bins and not isinstance(bins["round_digits"], bool):
        raise ValueError("分箱指标舍入 round_digits 需要布尔值")
    columns = bins.get("return_cols")
    if columns is not None and (not isinstance(columns, list) or not all(isinstance(col, str) for col in columns)):
        raise ValueError("分箱展示列 return_cols 需要列名数组")


def _validate_excel(config, columns):
    values = library_options(config, "model_excel")
    info = values.get("feature_info")
    if info is not None and (not isinstance(info, list) or not info or not all(isinstance(row, dict) and row for row in info)):
        raise ValueError("feature_info 需要非空 JSON 对象数组")
    fields = report_identifiers(config)
    if fields:
        if values.get("include_sample_records") is not True:
            raise ValueError("使用 loc_cols 需要同时启用 include_sample_records")
        if len(fields) != len(set(fields)) or set(fields).intersection(config.get("features", [])) or {"序号", "模型分数"}.intersection(fields):
            raise ValueError("loc_cols 不能重复或与入模字段、序号、模型分数重名")
        if columns is not None:
            missing = set(fields).difference(columns)
            if missing:
                raise ValueError(f"loc_cols 缺少字段：{'、'.join(sorted(missing))}")


def _validate_prebinning(values, *, serial=False):
    pre = values.get("prebinning")
    extra = values.get("prebinning_params")
    if pre is None:
        if extra:
            raise ValueError("使用 prebinning_params 需要先指定 prebinning")
        return
    if not isinstance(pre, (str, dict)) or (extra is not None and not isinstance(extra, dict)):
        raise ValueError("prebinning 需要分箱方法名或配置对象，prebinning_params 需要 JSON 对象")
    embedded = {"method": pre} if isinstance(pre, str) else pre
    repeated = (extra or {}).keys() & (embedded.keys() | {"method"})
    if repeated:
        raise ValueError(f"预分箱参数请在 prebinning 中统一指定：{'、'.join(sorted(repeated))}")
    merged = {**(extra or {}), **embedded}
    _validate_nested_bins({"prebinning": merged}, "prebinning", default_method="cart", serial=serial)


def _validate_nested_bins(values, key, *, default_method="quantile", serial=False):
    options = values.get(key)
    if options is None and not (key == "feature_psi_params" and key in values):
        return
    if not isinstance(options, dict):
        raise ValueError(f"{key} 需要 JSON 对象")
    if key == "bin_params" and serial:
        repeated = options.keys() & values.keys()
        if repeated:
            raise ValueError(f"字段概况与 {key} 重复配置：{'、'.join(sorted(repeated))}")
    if key in ("x_params", "y_params"):
        repeated = [name for name in options if values.get(f"{name}_{key[0]}") is not None]
        if repeated:
            raise ValueError(f"二维分箱与 {key} 重复配置：{'、'.join(sorted(repeated))}")
    method = OptimalBinning.validate_method(options.get("method", default_method))
    group = parameter_catalog()["groups"]["binning"]
    supported = group["params"].keys() | group["methods"][method].keys() | {"method", "max_n_bins", "min_n_bins", "min_bin_size"}
    if serial:
        supported -= {"n_jobs", "parallel_backend"}
    if key == "feature_psi_params":
        supported.discard("verbose")
        supported.add("include_missing")
        if not isinstance(options.get("include_missing", True), bool):
            raise ValueError("feature_psi_params 中的 include_missing 需要布尔值")
    unknown = options.keys() - supported
    if unknown:
        raise ValueError(f"{key} 不支持参数：{'、'.join(sorted(unknown))}")
    _validate_prebinning(options, serial=serial)


def _validate_scope_options(scope, values, config, columns):
    if scope == "binning":
        _validate_prebinning(values)
    if scope == "model_excel":
        _validate_excel(config, columns)
    if scope == "summary":
        if "freq" in values:
            exploration_offset(values["freq"])
        _validate_nested_bins(values, "bin_params", default_method=values.get("method", "quantile"), serial=True)
    if scope == "selector":
        _validate_nested_bins(values, "bin_params", default_method="mdlp")
    if scope == "pair_binning":
        summary = library_options(config, "summary")
        common = config.get("method", "quantile")
        if config["kind"] == "explore":
            nested = summary.get("bin_params")
            common = summary.get("method") or (nested.get("method") if isinstance(nested, dict) else None) or "quantile"
        for axis in ("x", "y"):
            _validate_nested_bins(values, f"{axis}_params", default_method=values.get(f"method_{axis}") or common, serial=config["kind"] == "explore")
    if scope == "trend_plot" and values.get("sort_by") is not None:
        field = values["sort_by"]
        if not isinstance(field, str) or not field.strip() or (columns is not None and field not in columns):
            raise ValueError(f"sort_by 需要有效的排序字段：{field}")
    if scope == "swap_report" and values.get("features") is not None:
        fields = values["features"]
        if not isinstance(fields, list) or not all(isinstance(field, str) and field.strip() for field in fields):
            raise ValueError("策略迭代报告 features 需要字段名数组")
        if columns is not None:
            missing = set(fields).difference(columns)
            if missing:
                raise ValueError(f"策略迭代报告 features 缺少字段：{'、'.join(sorted(missing))}")
    if scope == "model_report":
        _validate_nested_bins(values, "feature_psi_params")
        explain = values.get("explain_config")
        if explain is not None:
            from hscredit.report.model_explanation import normalize_explain_config

            normalize_explain_config(explain)
            managed = explain.keys() & {"data", "background_data", "X_train", "y_train", "X_validation"}
            if managed:
                raise ValueError(f"explain_config 不支持参数：{'、'.join(sorted(managed))}")
    if scope == "score_transform":
        method = values.get("method", "standard")
        for key, required in (("n_quantiles", "quantile"), ("lmbda", "boxcox"), ("shift", "boxcox"), ("base_odds", "standard"), ("rate", "standard"), ("step", "standard")):
            if key in values and method != required:
                raise ValueError(f"{key} 仅用于 {required} 评分转换")
    if "dpi" in values and (type(values["dpi"]) is not int or values["dpi"] <= 0):
        raise ValueError("dpi 需要正整数")


def validate_library_params(config, *, columns=None):
    if "freq" in config:
        exploration_offset(config["freq"])
    options = config.get("library_params", {})
    if not options:
        return
    kind = config["kind"]
    if kind == "strategy":
        kind = config["strategy_mode"] if config.get("workflow") else "legacy_strategy"
    allowed = set(SCOPES.get(kind, []))
    catalog = parameter_catalog()
    if kind == "third_party":
        _validate_feature_report(config)
    tuner = library_options(config, "tuner")
    if "sampler" in tuner and tuner["sampler"] not in catalog["groups"]["tuner"]["params"]["sampler"]["choices"]:
        raise ValueError(f"当前版本不支持采样器 {tuner['sampler']}")
    if "selector" in options:
        selector = config.get("selector", "none")
        if selector == "none":
            raise ValueError("配置特征筛选参数时，请先选择筛选方法")
        if selector == "null" and {"regularization", "bin_params"}.intersection(options["selector"]):
            raise ValueError("regularization 和 bin_params 用于 IV 筛选")
    if "score_transform" in options and not (config.get("workflow") and config.get("scorecard")):
        raise ValueError("配置评分刻度时，请先启用概率转评分")
    if "importance" in options and not (config.get("workflow") and config.get("explain")):
        raise ValueError("配置模型解释图参数时，请先启用 SHAP 与变量交互")
    if "comparison" in options and config.get("workflow") and config.get("model_mode") != "compare":
        raise ValueError("模型对比报告参数仅用于多模型对比")
    for scope, values in options.items():
        if scope not in allowed:
            raise ValueError(f"当前任务不支持参数组 {scope}")
        group = catalog["groups"][scope]
        specs = {**group.get("methods", {}).get(config.get("method", "quantile"), {}), **group["params"]}
        if scope == "sampler":
            specs = group["variants"][tuner.get("sampler", "random")]
        restricted = catalog["scope_fields"].get(kind, {}).get(scope)
        supported = set(specs) if restricted is None else set(restricted)
        if scope in {"roc", "lift"}:
            # pyplot.plot 通过 Line2D 的属性设置器接受额外样式。禁止覆盖已绑定的 lw、color 等。
            from matplotlib.lines import Line2D

            supported.update(name for name in ("alpha", "zorder", "dashes", "snap") if hasattr(Line2D, "set_" + name))
        unknown = values.keys() - supported
        if unknown:
            raise ValueError(f"{group['label']}不支持参数：{'、'.join(sorted(unknown))}")
        for name, value in values.items():
            choices = specs.get(name, {}).get("choices")
            # JSON 的数字 0/1 在 Python 中与布尔值相等，选项匹配时必须保留实际类型。
            if choices is not None and not any(type(value) is type(choice) and value == choice for choice in choices):
                raise ValueError(f"{group['label']}参数 {name} 的值不在可选范围内")
        _validate_scope_options(scope, values, config, columns)
        if scope == "summary" and values.get("model_params") is not None:
            from .models import model_catalog

            model = values.get("model_type")
            model = "random_forest" if model in ("rf", "randomforest") else model
            entry = model_catalog().get(model) if isinstance(model, str) else None
            if not entry or not isinstance(values["model_params"], dict):
                raise ValueError("概况模型参数需要模型类型及 JSON 对象")
            unknown_model = values["model_params"].keys() - (entry["params"].keys() | entry["extra_params"].keys())
            if unknown_model:
                raise ValueError(f"概况模型不支持参数：{'、'.join(sorted(unknown_model))}")
    if tuner or options.get("sampler"):
        if len(config.get("models", [])) == 1 and not config.get("search") and config.get("cv") is None:
            raise ValueError("配置 tuner 或 sampler 参数时，请先启用交叉验证或超参数搜索")
        if "validation_fraction" in tuner and config.get("cv") is not None:
            raise ValueError("validation_fraction 只用于单次留出验证，不能与交叉验证同时设置")
