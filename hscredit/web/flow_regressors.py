"""流程画布的经典与提升回归估计器目录，和二分类模型各自登记参数。"""

from functools import lru_cache
from importlib import import_module
from inspect import signature

from .parameters import parameter_specs


TREES = {"n_estimators": 100, "max_depth": 6, "min_samples_leaf": 1}
BOOST = {"n_estimators": 100, "learning_rate": 0.05}
REGRESSORS = {
    "LinearRegression": ("经典模型", "线性回归", "sklearn.linear_model", {"fit_intercept": True}),
    "Ridge": ("经典模型", "岭回归", "sklearn.linear_model", {"alpha": 1.0}),
    "Lasso": ("经典模型", "Lasso 回归", "sklearn.linear_model", {"alpha": 1.0, "max_iter": 1000}),
    "ElasticNet": ("经典模型", "弹性网回归", "sklearn.linear_model", {"alpha": 1.0, "l1_ratio": 0.5, "max_iter": 1000}),
    "DecisionTreeRegressor": ("经典模型", "决策树回归", "sklearn.tree", {"max_depth": 6, "min_samples_leaf": 1}),
    "RandomForestRegressor": ("经典模型", "随机森林回归", "sklearn.ensemble", TREES),
    "ExtraTreesRegressor": ("经典模型", "极端随机树回归", "sklearn.ensemble", TREES),
    "GradientBoostingRegressor": ("经典模型", "梯度提升树回归", "sklearn.ensemble", {**BOOST, "max_depth": 3}),
    "SVR": ("经典模型", "支持向量回归", "sklearn.svm", {"C": 1.0, "epsilon": 0.1, "kernel": "rbf"}),
    "XGBRegressor": ("提升模型", "XGBoost 回归", "xgboost", {**BOOST, "max_depth": 4}),
    "LGBMRegressor": ("提升模型", "LightGBM 回归", "lightgbm", {**BOOST, "num_leaves": 31}),
    "CatBoostRegressor": ("提升模型", "CatBoost 回归", "catboost", {"iterations": 100, "depth": 4, "learning_rate": 0.05}),
    "NGBRegressor": ("提升模型", "NGBoost 回归", "ngboost", BOOST),
}


@lru_cache(maxsize=1)
def regressor_catalog():
    """读取回归估计器的构造参数及本机依赖状态。

    **参数**

    无。

    **输出结果**

    以模型标识为键的回归目录。

    **演示样例**

    .. code-block:: python

        details = regressor_catalog()["Ridge"]
    """
    catalog = {}
    for name, (group, label, module, params) in REGRESSORS.items():
        reason, extra, fit_options = "", {}, {}
        try:
            cls = getattr(import_module(module), name)
            if module.startswith("sklearn."):
                extra = parameter_specs(cls,exclude=set(params)|{"random_state","n_jobs","estimator","init","warm_start"})
            else:
                candidates = {"subsample","colsample_bytree","reg_lambda","reg_alpha","max_depth","min_child_samples",
                              "min_child_weight","l2_leaf_reg","random_strength","minibatch_frac","col_sample","tol","natural_gradient"}
                extra = parameter_specs(cls,include=candidates-set(params))
                if name=="XGBRegressor":
                    extra.update({k:{"description":"XGBoost 原生构造参数"} for k in ("subsample","colsample_bytree","reg_lambda","reg_alpha","min_child_weight")})
            fit_options = parameter_specs(cls.fit,include={"sample_weight","check_input","verbose"})
            if "sample_weight" in fit_options:
                fit_options["sample_weight"]["description"] = "有效训练分区的权重字段名或逐行权重数组"
        except (ImportError, OSError, RuntimeError, ValueError, AttributeError) as exc:
            reason = f"依赖不可用：{exc}"
        catalog[name] = dict(name=label, class_name=name, module=module, group=group, params=params,
                             extra_params=extra,fit_params=fit_options,choices={"kernel": ["rbf", "linear", "poly", "sigmoid"]} if name=="SVR" else {},
                             available=not reason, reason=reason)
    return catalog


def make_regressor(name, params, seed):
    """按目录创建回归器，设置适用的种子与单任务资源选项。

    **参数**

    :param name: 结果名称或稳定的步骤标识。
    :param params: 当前节点的有效参数。
    :param seed: 抽样、搜索或估计器使用的随机种子。

    **输出结果**

    尚未拟合的回归估计器。

    **演示样例**

    .. code-block:: python

        model = make_regressor("Ridge", {"alpha":2.0}, 42)
    """
    info = regressor_catalog()[name]
    if not info["available"]:
        raise ValueError(info["reason"])
    cls = getattr(import_module(info["module"]), name)
    settings = {**info["params"], **params}
    if name == "CatBoostRegressor":
        return cls(**settings, random_seed=seed, thread_count=1, verbose=False, allow_writing_files=False)
    accepted = signature(cls).parameters
    if "random_state" in accepted or name == "XGBRegressor":
        settings["random_state"] = seed
    if "n_jobs" in accepted or name == "XGBRegressor":
        settings["n_jobs"] = 1
    if name == "NGBRegressor":
        settings["verbose"] = False
    return cls(**settings)
