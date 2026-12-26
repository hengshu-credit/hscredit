"""提升树轻量推理制品，移除训练回调及其捕获的逐笔金额和样本权重。"""

import copy


def strip_boosting_training_params(model, objective):
    """只修改推理副本，保留底层已学习的树、字段信息和最佳轮次。"""

    def cleaned(params):
        if params is None:
            return None
        values = dict(params)
        if callable(values.get("objective")):
            values["objective"] = objective
        for key in ("eval_metric", "callbacks"):
            if key in values:
                values[key] = None
        return values

    if callable(model.objective):
        model.objective = objective
    model.eval_metric = None
    for name in ("params", "_native_params", "kwargs", "_constructor_kwargs", "_constructor_params"):
        if name in vars(model):
            setattr(model, name, cleaned(getattr(model, name)))
    if "params" in getattr(model, "_constructor_params", {}):
        model._constructor_params["params"] = model.params

    # 原生 sklearn 包装器的 objective、_objective 可能分别指向同一损失闭包。
    native = model._model = copy.copy(model._model)
    for name in ("objective", "_objective"):
        if callable(getattr(native, name, None)):
            setattr(native, name, objective)
    for name in ("eval_metric", "callbacks"):
        if name in vars(native):
            setattr(native, name, None)
    for name in ("kwargs", "_other_params"):
        if name in vars(native):
            setattr(native, name, cleaned(getattr(native, name)))
    for name in ("evals_result_", "_evals_result"):
        if name in vars(native):
            setattr(native, name, {})
