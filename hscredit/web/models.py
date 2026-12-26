"""从 hscredit 公开模型枚举能力，并适配评分卡和规则模型的训练输入。"""

import importlib
import importlib.util
import inspect
from functools import lru_cache

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from hscredit._public_api import EXPORTS
from .parameters import parameter_specs
from .form_catalog import MODEL_GROUPS, MODEL_PARAMETERS, MODEL_DESCRIPTIONS

_ALIASES = {"LogisticRegression": "logistic", "RandomForest": "random_forest", "ExtraTrees": "extra_trees", "GradientBoosting": "gradient_boosting"}
_NAMES = {"LogisticRegression": "逻辑回归", "RandomForest": "随机森林", "ExtraTrees": "极端随机树", "GradientBoosting": "梯度提升树", "SVM": "支持向量机", "DecisionTreeClassifier": "决策树", "ScoreCard": "WOE 评分卡", "RoundScoreCard": "整数评分卡", "ProbabilityScoreCard": "概率评分卡", "ProbabilityCalibrator": "概率校准模型", "RulesClassifier": "规则集分类器", "CalibratedModel": "已拟合校准组合"}
_DEPENDENCIES = {"XGBoost": ["xgboost"], "LightGBM": ["lightgbm"], "CatBoost": ["catboost"], "NGBoost": ["ngboost"], "ResNet": ["torch", "rtdl_revisiting_models"], "FTTransformer": ["torch", "rtdl_revisiting_models"], "TabM": ["torch", "tabm", "rtdl_num_embeddings"], "TabNet": ["torch", "pytorch_tabnet"], "TabPFN": ["torch", "tabpfn"]}
_DEFAULTS = {
    "LogisticRegression": {"C": 1.0, "max_iter": 1000},
    "RandomForest": {"n_estimators": 100, "max_depth": 6, "min_samples_leaf": 5},
    "ExtraTrees": {"n_estimators": 100, "max_depth": 6, "min_samples_leaf": 5},
    "GradientBoosting": {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.1},
    "DecisionTreeClassifier": {"max_depth": 5, "min_samples_leaf": 10},
    "SVM": {"C": 1.0, "kernel": "rbf"},
    "XGBoost": {"n_estimators": 100, "max_depth": 4, "learning_rate": 0.05},
    "LightGBM": {"n_estimators": 100, "num_leaves": 15, "learning_rate": 0.05},
    "CatBoost": {"iterations": 100, "depth": 4, "learning_rate": 0.05},
    "NGBoost": {"n_estimators": 100, "learning_rate": 0.05},
    "ResNet": {"max_epochs": 30, "batch_size": 256, "learning_rate": 0.001},
    "FTTransformer": {"max_epochs": 30, "batch_size": 256, "learning_rate": 0.001},
    "TabM": {"max_epochs": 30, "batch_size": 256, "learning_rate": 0.001},
    "TabNet": {"max_epochs": 30, "batch_size": 256, "learning_rate": 0.02},
    "TabPFN": {"n_estimators": 4, "device": "cpu"},
    "ScoreCard": {"pdo": 60, "base_score": 750},
    "RoundScoreCard": {"pdo": 60, "base_score": 750},
    "ProbabilityScoreCard": {"pdo": 20, "base_score": 600},
    "ProbabilityCalibrator": {"method": "platt", "calib_ratio": 0.2},
    "RulesClassifier": {"min_lift": 1.1, "top_n": 10},
}
CHOICES = {"kernel": ["rbf", "linear", "poly", "sigmoid"], "device": ["cpu", "auto", "cuda"], "method": ["platt", "isotonic", "beta", "histogram"]}


def _native_estimator(cls, name):
    """按当前安装版本读取包装器实际调用的估计器，避免把仅属于其他版本的参数交给 fit。"""
    if name in {"RandomForest", "ExtraTrees", "DecisionTreeClassifier", "GradientBoosting", "SVM"}:
        return cls().estimator_class
    module = importlib.import_module(cls.__module__)
    if name == "NGBoost":
        return getattr(module, "NGBClassifier", None)
    backends = {"XGBoost": ("xgb", "XGBClassifier"), "LightGBM": ("lgb", "LGBMClassifier"), "CatBoost": ("cb", "CatBoostClassifier")}
    if name in backends:
        library, class_name = backends[name]
        return getattr(getattr(module, library, None), class_name, None)


def _model_aliases(cls, name):
    """沿用模型处理原生同义参数的映射，排除任务类型与并发控制别名。"""
    aliases = {alias: key for key, names in getattr(cls, "_parameter_aliases", {}).items() if key not in {"n_jobs", "objective", "loss_function", "random_seed"} for alias in names}
    if name == "CatBoost":
        aliases["eta"] = "learning_rate"
    return aliases


def canonical_model_params(model, params):
    """在同一层配置中将原生别名转回包装器的参数名，保留显式别名对表单默认值的覆盖。"""
    aliases = _model_aliases(model, model.__name__) if isinstance(model, type) else model_catalog().get(model, {}).get("parameter_aliases", {})
    settings = dict(params)
    for alias, canonical in aliases.items():
        if alias in settings:
            settings[canonical] = settings.pop(alias)
    return settings


def _lightgbm_options():
    """从本机 LightGBM 的原生注册表读取可用训练选项及别名，不导入数据、网络或文件控制参数。"""
    from lightgbm import basic

    registry = getattr(getattr(basic, "_ConfigAliases", None), "_get_all_param_aliases", None)
    if registry is None:
        return {}
    parameters = registry()
    training = """
        cat_smooth cat_l2 max_cat_to_onehot min_data_per_group max_bin_by_feature feature_pre_filter
        use_missing zero_as_missing boost_from_average is_unbalance interaction_constraints monotone_penalty
        pos_bagging_fraction neg_bagging_fraction max_delta_step min_gain_to_split min_sum_hessian_in_leaf
        extra_seed data_random_seed enable_bundle linear_lambda data_sample_strategy top_rate other_rate
        use_quantized_grad num_grad_quant_bins stochastic_rounding quant_train_renew_leaf feature_contri
        drop_rate drop_seed skip_drop max_drop uniform_drop xgboost_dart_mode verbosity
    """.split()
    return {key: {"description": f"当前 LightGBM 原生训练参数 {canonical}"} for canonical in training if canonical in parameters for key in parameters[canonical]}


def _extra_model_params(cls, name, defaults):
    """合并包装类与实际原生估计器的构造参数；只提交用户选择的覆盖项。"""
    if cls is None:
        return {}
    exclude = set(defaults) | {
        "self",
        "target",
        "model",
        "prefit",
        "positive_class",
        "probability",
        "objective",
        "model_path",
        "params",
        "pipeline",
        "lr_model",
        "binner",
        "encoder",
        "scorecard",
        "rules",
        "parallel_config",
        "output_mode",
        "allow_writing_files",
        "callbacks",
    }
    extra = {}
    backend = _native_estimator(cls, name)
    if backend is not None:
        # 这些包装器经 **kwargs 把基类训练历史等配置传给 BaseRiskModel。
        from hscredit.core.models.base import BaseRiskModel

        extra.update(parameter_specs(BaseRiskModel, include={"history_policy", "max_history", "weight_type", "eval_metric"}))
        if name == "LightGBM":
            extra.update(_lightgbm_options())
    # 部分提升库仅通过 **kwargs 声明原生选项；这些名称没有包装器默认值。
    native_options = {
        "XGBoost": "booster grow_policy max_leaves max_bin rate_drop skip_drop sample_type normalize_type one_drop max_cached_hist_node colsample_bynode sampling_method max_cat_to_onehot monotone_constraints interaction_constraints device",
        "LightGBM": "max_bin bagging_freq bagging_fraction bagging_seed feature_fraction feature_fraction_seed path_smooth linear_tree deterministic force_col_wise force_row_wise subsample_freq feature_fraction_bynode min_data_in_bin extra_trees max_cat_threshold monotone_constraints monotone_constraints_method cat_smooth cat_l2 verbosity",
        "CatBoost": "bootstrap_type subsample rsm leaf_estimation_iterations leaf_estimation_method random_score_type one_hot_max_size auto_class_weights class_weights task_type",
        "TabPFN": "balance_probabilities softmax_temperature average_before_softmax ignore_pretraining_limits",
    }
    extra.update({key: {"description": "原生估计器关键字参数，省略时由底层库决定"} for key in native_options.get(name, "").split()})
    if name == "RulesClassifier":
        return {**parameter_specs(cls, include={"logic", "threshold", "weights", "verbose"}), "miner_params": {"default": {}, "description": "训练折内 SingleFeatureRuleMiner 的参数，如 method、max_n_bins、min_samples"}}
    if name in {"ScoreCard", "RoundScoreCard"}:
        extra["clip"] = {"default": True, "description": "按配置的分数上下限裁剪评分"}
        extra["bin_params"] = {"default": {}, "description": "训练折内 OptimalBinning 的参数，如 method、special_codes、user_splits"}
    if backend is not None:
        # 数据、文件路径、回调与类别编码由平台工作流绑定。
        managed = set("""
            init Base Score Dist missing input_borders output_borders train_dir snapshot_file save_snapshot
            snapshot_interval callback classes_count class_names target_border loss_function custom_loss silent
            random_seed thread_count nthread use_label_encoder validate_parameters importance_type num_parallel_tree feature_types
        """.split())
        if name == "XGBoost":
            from xgboost import XGBModel

            extra.update(parameter_specs(XGBModel, exclude=exclude | managed))
        extra.update(parameter_specs(backend, exclude=exclude | managed))
        for alias, key in _model_aliases(cls, name).items():
            extra[alias] = {"description": f"{key} 的原生别名，显式填写时覆盖默认值"}
    extra.update(parameter_specs(cls, exclude=exclude))
    if "n_jobs" in extra:
        extra["n_jobs"]["default"] = 1
    if "random_state" in extra:
        extra["random_state"] = {"description": "省略时使用任务的随机种子"}
    return extra


def _fit_parameter_specs(cls, name):
    if cls is None or name == "RulesClassifier":
        return {}
    allowed = {"sample_weight", "eval_metric", "cat_features", "finetune", "finetune_params"}
    specs = parameter_specs(cls.fit, include=allowed)
    if any(p.kind == p.VAR_KEYWORD for p in inspect.signature(cls.fit).parameters.values()):
        extras = {
            "XGBoost": ["base_margin", "early_stopping_rounds", "verbose", "eval_metric"],
            "LightGBM": ["init_score", "early_stopping_rounds", "eval_metric", "verbose"],
            "CatBoost": ["baseline", "verbose", "eval_metric"],
            "NGBoost": ["early_stopping_rounds", "eval_metric"],
        }
        backend = _native_estimator(cls, name)
        if backend is not None:
            # 验证集和预处理后的字段由工作流管理，续训文件与回调对象不接受来自表单的值。
            managed = set("""
                self X y Y X_val Y_val val_sample_weight eval_set eval_names eval_sample_weight eval_class_weight
                eval_init_score sample_weight_eval_set base_margin_eval_set init_model xgb_model callbacks monitor
                train_loss_monitor val_loss_monitor feature_name categorical_feature column_description graph
                text_features embedding_features plot plot_file save_snapshot snapshot_file snapshot_interval log_cout log_cerr
            """.split())
            if name == "CatBoost":
                # 包装器按构造参数决定是否划出早停验证集。
                managed.add("early_stopping_rounds")
            specs.update(parameter_specs(backend.fit, exclude=managed))
            specs["eval_metric"] = {"description": "训练过程使用的评估指标"}
        for key in extras.get(name, []):
            specs[key] = {"description": "传给当前提升模型 fit 的关键字参数"}
    for key in specs.keys() & {"sample_weight", "base_margin", "init_score", "baseline"}:
        specs[key]["description"] = "输入原样本的数值字段名或与原样本等长的数值数组，训练时按行同步切分"
    return specs


def model_setting(name, value):
    """JSON 对象键为文本，训练流水线中二分类标签为整数。"""
    if name == "class_weight" and isinstance(value, dict):
        return {int(label): weight for label, weight in value.items()}
    return value


@lru_cache(maxsize=1)
def model_catalog():
    """枚举所有公开概率预测模型，不依赖平台维护的四模型白名单。"""
    catalog = {}
    for name, module in EXPORTS["hscredit.core.models"].items():
        if not module.startswith("hscredit.core.models.") or any(part in module for part in ("losses", "tuning", "explainability")):
            continue
        missing = [d for d in _DEPENDENCIES.get(name, []) if importlib.util.find_spec(d) is None]
        cls, reason = None, ""
        try:
            cls = getattr(importlib.import_module(module), name)
        except (ImportError, RuntimeError, OSError, ValueError) as exc:
            if name not in _DEFAULTS:
                continue
            reason = f"依赖不可用：{exc}"
        if cls is not None and (not inspect.isclass(cls) or inspect.isabstract(cls) or not hasattr(cls, "fit") or not hasattr(cls, "predict_proba")):
            continue
        if getattr(cls, "is_graph_model", False):
            continue  # 图学习器由画布的图模型节点消费，输入需要保留拓扑。
        if missing:
            reason = "缺少依赖：" + "、".join(missing)
        if name == "CalibratedModel":
            reason = "仅用于已拟合模型的推理组合；训练请选择概率校准模型"
        if module.endswith("calibration.methods"):
            reason = "概率校准器组件；训练请选择概率校准模型并配置对应方法"
        params = dict(_DEFAULTS.get(name, {}))
        if not params and cls is not None and name != "CalibratedModel":
            params = {k: p.default for k, p in inspect.signature(cls).parameters.items() if p.default is not inspect.Parameter.empty and isinstance(p.default, (str, int, float, bool)) and k not in {"target", "objective", "history_policy"}}
        search = {k: [v] for k, v in params.items()}
        for key, values in {"C": [0.01, 0.1, 1, 10], "max_depth": [3, 5, 8], "learning_rate": [0.01, 0.05, 0.1], "n_estimators": [50, 100, 200]}.items():
            if key in search:
                search[key] = values if name != "TabPFN" else [2, 4, 8]
        family = module.split(".")[3]
        category = MODEL_GROUPS.get(family, "其他模型")
        catalog[_ALIASES.get(name, name.lower())] = {
            "name": _NAMES.get(name, name),
            "class_name": name,
            "module": module,
            "family": family,
            "group": category,
            "description": MODEL_DESCRIPTIONS.get(name, ""),
            "parameter_specs": {key: MODEL_PARAMETERS[key] for key in params if key in MODEL_PARAMETERS},
            "params": params,
            "extra_params": _extra_model_params(cls, name, params),
            "parameter_aliases": _model_aliases(cls, name),
            "fit_params": _fit_parameter_specs(cls, name),
            "search": search,
            "choices": {k: CHOICES[k] for k in params if k in CHOICES},
            "available": not reason,
            "reason": reason,
            "note": "首次运行可能下载模型权重，受上游授权、样本量和设备要求限制" if name == "TabPFN" else "大样本训练可能耗时较长" if name == "SVM" else "",
        }
    return catalog


class _ConfiguredClassifier(ClassifierMixin, BaseEstimator):
    """让训练折内创建的估计器参数参与 sklearn 克隆及搜索。"""

    def get_params(self, deep=True):
        return {**super().get_params(deep=deep), **getattr(self, "options", {})}

    def set_params(self, **params):
        explicit = self._get_param_names()
        for name, value in params.items():
            if name in explicit:
                setattr(self, name, value)
            else:
                self.options[name] = value
        return self


class RawScoreCard(_ConfiguredClassifier):
    """将原始数据拟合显式转交 hscredit 评分卡，分箱始终在当前训练折内学习。"""

    bin_params = None  # 兼容旧版模型制品

    def __init__(self, rounded=False, pdo=60, base_score=750, bin_params=None, **options):
        self.bin_params = bin_params
        self.options = options
        self.rounded, self.pdo, self.base_score = rounded, pdo, base_score

    def fit(self, X, y, sample_weight=None, eval_metric=None):
        from hscredit.core.binning import OptimalBinning
        from hscredit.core.models import ScoreCard, RoundScoreCard

        cls = RoundScoreCard if self.rounded else ScoreCard
        bin_options = {"method": "quantile", "min_n_bins": 1, "min_bin_size": 1, "n_jobs": 1, **(getattr(self, "bin_params", None) or {})}
        self.model_ = cls(pdo=self.pdo, base_score=self.base_score, binner=OptimalBinning(**bin_options), **{"calculate_stats": True, **getattr(self, "options", {})})
        self.model_.fit(X, y, input_type="raw", sample_weight=sample_weight, eval_metric=eval_metric)
        self.classes_ = np.array([0, 1])
        self.feature_names_in_ = np.asarray(X.columns)
        return self

    @property
    def report_estimator_(self):
        """提供拟合评分卡的刻度、分值与回归统计。"""
        return self.model_

    def predict_proba(self, X):
        return self.model_.predict_proba(X, input_type="raw")

    def predict_score(self, X):
        return self.model_.predict(X, input_type="raw")

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class MinedRulesClassifier(_ConfiguredClassifier):
    """在训练折中挖掘规则，再委托 hscredit RulesClassifier 预测。"""

    miner_params = None  # 兼容旧版模型制品

    def __init__(self, min_lift=1.1, top_n=10, miner_params=None, **options):
        self.miner_params = miner_params
        self.options = options
        self.min_lift, self.top_n = min_lift, top_n

    def fit(self, X, y):
        from hscredit.report.mining import SingleFeatureRuleMiner
        from hscredit.core.models import RulesClassifier
        from .dictionary_labels import with_feature_map

        miner_params = {"method": "quantile", "min_n_bins": 1, "min_bin_size": 1, "min_samples": 1, "n_jobs": 1, **(getattr(self, "miner_params", None) or {})}
        miner = SingleFeatureRuleMiner(min_lift=self.min_lift, **with_feature_map(miner_params, X))
        miner.fit(X, y)
        rules = miner.get_rules(top_n=self.top_n)
        if not rules:
            raise ValueError("当前训练折没有满足条件的规则，请降低最小 LIFT")
        self.model_ = RulesClassifier(rules=rules, n_jobs=1, **getattr(self, "options", {})).fit(X, y)
        self.classes_ = np.array([0, 1])
        self.feature_names_in_ = np.asarray(X.columns)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def make_model(key, params, seed):
    """通过注册标识或原生类构造模型，保持相同的训练默认值。

    :param key: 平台标识或 hscredit 已登记的模型类。
    :param params: 用户覆盖的构造参数。
    :param seed: 缺省随机种子。
    :return: (估计器, 是否直接接收原始表格)。
    :example: estimator, native = make_model("logistic", {"C": 0.5}, 42)
    """
    catalog = model_catalog()
    native_class = key if isinstance(key, type) else None
    if native_class is None:
        entry = catalog[key]
    else:
        entry = next((info for info in catalog.values() if info["class_name"] == native_class.__name__ and getattr(importlib.import_module(info["module"]), info["class_name"]) is native_class), None)
        if entry is None:
            raise ValueError("请选择目录中登记的 hscredit 模型类")
    if not entry["available"]:
        raise ValueError(entry["reason"])
    name = entry["class_name"]
    settings = {**entry["params"], **{k: model_setting(k, v) for k, v in canonical_model_params(key, params).items()}}
    if name in {"ScoreCard", "RoundScoreCard"}:
        return RawScoreCard(rounded=name == "RoundScoreCard", **settings), True
    if name == "RulesClassifier":
        return MinedRulesClassifier(**settings), True
    cls = native_class or getattr(importlib.import_module(entry["module"]), name)
    accepted = inspect.signature(cls).parameters
    if "random_state" in accepted:
        settings.setdefault("random_state", seed)
    if "n_jobs" in accepted:
        settings.setdefault("n_jobs", 1)
    if name in {"ProbabilityScoreCard", "ProbabilityCalibrator"}:
        from hscredit.core.models import LogisticRegression

        settings["model"] = LogisticRegression(calculate_stats=True, max_iter=1000, random_state=seed)
    if name == "CatBoost":
        settings["allow_writing_files"] = False
    return cls(**settings), entry["family"] == "net"
