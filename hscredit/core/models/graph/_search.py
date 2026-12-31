"""固定图验证分区上的参数搜索。每个候选独立拟合，保留获选时的权重。"""

from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid

from ....exceptions import DependencyError, ValidationError
from .._contracts import validate_sample_weight
from .data import HeteroGraphData, as_graph_data
from ._metrics import graph_metric_direction, graph_metric_value, normalize_graph_metric

_FIXED_PARAMETERS = {
    "task",
    "objective",
    "num_classes",
    "target_type",
    "target_edge_type",
    "mode",
    "graph_type",
    "random_state",
    "validation_fraction",
}


def default_graph_search_space(search_method):
    """返回一份独立的默认学习率空间，供 Python 与工作台共用。"""
    if search_method == "optuna":
        return {"learning_rate": {"type": "float", "low": 0.001, "high": 0.01, "log": True}}
    return {"learning_rate": [0.003, 0.01]}


def validate_graph_search(search_space, search_method, n_trials):
    """校验固定划分约束和试验预算，返回可遍历的网格或统一的采样适配器。"""
    if not isinstance(search_space, dict) or _FIXED_PARAMETERS.intersection(search_space):
        raise ValidationError("search_space 须为参数字典，各候选须使用相同的任务与划分")
    if search_method == "grid":
        if n_trials is not None:
            raise ValidationError("网格搜索遍历所有组合，n_trials 仅用于 Optuna")
        try:
            return ParameterGrid(search_space)
        except (TypeError, ValueError) as exc:
            raise ValidationError("网格搜索的每个参数需要一个非空候选序列") from exc
    if search_method != "optuna":
        raise ValidationError("search_method 须为 grid 或 optuna")
    if n_trials is not None and (isinstance(n_trials, bool) or not isinstance(n_trials, Integral) or n_trials < 1):
        raise ValidationError("Optuna 试验次数 n_trials 必须为正整数")
    from ..tuning.space_adapter import SearchSpaceAdapter

    return SearchSpaceAdapter(search_space)


def _validation_split(model, graph, y, train_mask, val_mask, eval_set, eval_mask):
    """只进行一次划分，并从相同的监督对象提取标签；独立图沿用训练图的目标类型。"""
    training = as_graph_data(graph)
    train, valid = model._partition(training, train_mask, val_mask, eval_set is not None, model.random_state)
    if eval_set is None:
        if eval_mask is not None or valid is None or not valid.any():
            raise ValidationError("搜索需要验证目标，请指定 val_mask、独立 eval_set 或启用自动留出")
        return training, train, valid, training, y, valid
    if val_mask is not None or (valid is not None and valid.any()):
        raise ValidationError("搜索请选择同图 val_mask 或单份独立验证集")
    entries = model._normalise_eval_set(eval_set)
    if len(entries) != 1:
        raise ValidationError("图模型搜索需要一份固定的外部验证集")
    name, (entry, valid_y) = entries[0]
    validation = as_graph_data(entry)
    if isinstance(training, HeteroGraphData):
        model.target_type_ = model._target_type_for(training)
        if model.task == "edge":
            model.target_edge_type_ = model._target_edge_type_for(training)
    override = eval_mask[name] if isinstance(eval_mask, dict) else eval_mask
    selected = model._validation_targets(validation, override)
    if (entry is graph or validation is training) and (selected & train).any():
        raise ValidationError("同图训练与验证的监督目标须互斥，请使用 train_mask 和 val_mask")
    return training, train, valid, validation, valid_y, selected


def tune_graph(estimator, graph, y, *, search_space, search_method, n_trials, metric, train_mask, val_mask, eval_set, eval_mask, sample_weight, validation_weight):
    regression = estimator.objective == "regression"
    if metric in (None, "auto"):
        metric = "rmse" if regression else "log_loss"
    metric = normalize_graph_metric(metric, objective=estimator.objective)
    direction = graph_metric_direction(metric)
    if search_space is None:
        search_space = default_graph_search_space(search_method)
    candidates = validate_graph_search(search_space, search_method, n_trials)
    template = clone(estimator)
    template._validate_options()
    training, train, valid, validation, valid_y, selected = _validation_split(template, graph, y, train_mask, val_mask, eval_set, eval_mask)
    truth = template._labels(validation, valid_y, selected)[selected]
    weights = sample_weight if validation_weight is None and eval_set is None else validation_weight
    if weights is not None:
        weights = validate_sample_weight(weights, len(selected))[selected]
        if not weights.any():
            raise ValidationError("选中验证目标的权重之和须大于零")

    rows = []
    best = None

    def evaluate_point(params):
        nonlocal best
        model = clone(estimator).set_params(**params)
        model.fit(training, y, sample_weight=sample_weight, train_mask=train, val_mask=valid, eval_set=eval_set, eval_mask=eval_mask)
        prediction = model.predict(validation) if regression else model.predict_proba(validation)
        score = float(graph_metric_value(metric, truth, prediction[selected], weights))
        if not np.isfinite(score):
            raise ValidationError(f"图模型选模指标 {metric} 必须为有限数，请检查验证集标签与权重")
        # 严格比较使并列时保留最早的候选，与 Optuna 单目标 Study 一致。
        if best is None or (score < best.search_score_ if direction == "minimize" else score > best.search_score_):
            best = model
            best.best_params_ = dict(params)
            best.search_score_ = score
            best.best_trial_index_ = len(rows)
        rows.append({**params, "指标": metric, "验证得分": score, "最佳轮次": model.best_iteration_, "训练轮数": len(model.evals_result_["train"]["损失"])})
        return score

    if search_method == "grid":
        for params in candidates:
            evaluate_point(params)
    else:
        try:
            import optuna
        except ImportError as exc:
            raise DependencyError('图模型 Optuna 调参需要 pip install "hscredit[graph,tune]"') from exc
        sampler = optuna.samplers.TPESampler(seed=estimator.random_state)
        study = optuna.create_study(direction=direction, sampler=sampler)
        # 空空间沿用网格入口语义，仅训练当前配置一次。
        study.optimize(lambda trial: evaluate_point(candidates.sample(trial)), n_trials=(n_trials or 20) if search_space else 1)
        best.study_ = study
    best.search_results_ = pd.DataFrame(rows)
    best.search_method_ = search_method
    best.search_fit_revision_ = best.fit_revision_
    return best
