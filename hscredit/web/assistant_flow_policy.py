"""限制助手可生成和执行的画布能力，接线、字段与训练约束仍由 plan_graph 校验。"""

import re
from graphlib import CycleError, TopologicalSorter

from pydantic import ValidationError

from .flow import ALGORITHMS, DATA_SOURCES, OPERATORS, Acquisition, FlowGraph, custom, ops, selection
from .flow_graph_learning import GRAPH_LEARNERS
from .flow_search import TuningSampler
from .processing import parse_expression_text
from .serving import validated_rules

_SOURCES = {"pandas_frame", "graph_dataset"}
_CONFIGS = {"params", "fit_params", "pretrain_params", "options", "sampler_kwargs", "metric_params"}
_NESTED = {
    "bin_params",
    "miner_params",
    "estimator_params",
    "model_params",
    "prebinning_params",
    "corr_binning_params",
    "optimizer_params",
    "operator_kwargs",
    "scorecard_params",
    "calibrator_params",
    "loss_params",
    "objective_params",
    "lr_kwargs",
}
# 即使底层接受 **kwargs，也只开放已核对的算法参数。尤其不能透传训练目录、续训文件、
# 回调、自定义加载器、并行后端或任务调度配置。嵌套字典及调参候选使用相同约束。
_PARAMETERS = _NESTED | set("""
    C alpha base_score batch_size calib_ratio depth epsilon fit_intercept iterations kernel l1_ratio learning_rate
    max_depth max_epochs max_iter method min_lift min_samples_leaf n_bins n_estimators num_leaves out_of_bounds
    pdo strategy top_n cv seed random_state random_seed n_jobs verbose verbosity eval_metric metric objective
    bootstrap bootstrap_type booster boosting_type cache_size calculate_stats cat_features categorical_features
    ccp_alpha class_weight class_weights clip coef0 col_sample colsample_bylevel colsample_bynode colsample_bytree
    criterion decimal degree device direction dropout dual early_stopping_data early_stopping_metric early_stopping_rounds
    eta eval_fraction feature_fraction feature_fraction_bynode feature_fraction_seed feature_weights
    gamma grow_policy history_policy intercept_scaling is_unbalance k l2_leaf_reg lambda lambda_l1 lambda_l2
    logic loss lower mask_type max_bin max_cat_threshold max_delta_step max_features max_history max_leaf_nodes
    max_leaves max_samples min_child_samples min_child_weight min_data_in_leaf min_data_in_bin min_gain_to_split
    min_impurity_decrease min_samples_split min_split_gain min_sum_hessian_in_leaf min_weight_fraction_leaf
    momentum monotone_constraints monotone_constraints_method monotonic_cst multi_class n_a n_blocks n_d
    n_heads n_independent n_iter_no_change n_shared n_steps natural_gradient num_boost_round num_iterations
    one_hot_max_size oob_score optimizer penalties_coefficient penalty positive positive_woe_coef rate reg_alpha
    reg_lambda rsm sampling_method scale_pos_weight selection shrinking solver splitter step subsample
    subsample_for_bin subsample_freq task_type threshold tol tree_method upper use_best_model validation_fraction
    virtual_batch_size warm_start weight_decay weight_type weights bagging_fraction bagging_freq bagging_seed
    bagging_temperature base_criterion base_max_depth base_min_samples_leaf base_min_samples_split base_odds
    auto_class_weights allow_const_label cat_embedding_dim cat_l2 cat_smooth d_block deterministic extra_trees
    feature_pre_filter first_metric_only force_col_wise force_row_wise logging_level minibatch_frac monotone_penalty
    quantile random_strength silent verbose_eval sample_weight base_margin baseline init_score check_input
    hidden_dim num_layers residual normalization input_dropout heads label_smoothing gradient_clip_norm pooling
    early_stopping_min_delta aggr aggregators scalers train_eps eps beta add_self_loops concat normalize bias
    num_heads attention_dropout root_weight project betas amsgrad lr dampening nesterov
    categorical_strategy corr_block_size corr_method corr_metric corr_threshold corr_weights dropna dtype_exclude
    dtype_include estimator exclude force_drop include intercept invert iv_regularization iv_threshold iv_weight
    missing missing_policy mode_dropna mode_threshold n_features_to_select n_neighbors n_runs n_splits null_threshold
    p_enter p_remove p_value_enter percentile psi_bins psi_threshold psi_weight ratio regularization report_history
    score_threshold scoring selectors tie_policy
    drop drop_invariant drop_origin handle_missing handle_unknown m mapping max_categories min_frequency min_group_size
    noise other_label output_type sigma smoothing sparse_output special_values training_mode use_cat_names woe_clip
    bandwidth cat_cutoff category_order chi2_threshold constraint_policy crossover_rate elitism_rate fallback_to_iv
    force_min_bins force_numerical generations init_method init_n_bins left_clip max_bin_size max_candidates
    max_n_bins max_pvalue max_pvalue_policy mdlp_weight merge_criterion merge_empty_bins min_bad_rate min_bin_size
    min_chi2_threshold min_event_rate_diff min_iv_gain min_iv_improvement min_n_bins min_peak_distance min_peak_height
    monotonic mutation_rate n_grid_points n_init n_prebins num_workers optimization population_size prebinning prior_bad_rate
    quantiles right_clip significance_level smooth_density smoothing_method smoothing_param special_codes strict_mode
    target_bad_rates time_limit use_cp_sat use_target user_splits user_splits_fixed exclude_cols features feature_map
    lmbda n_quantiles shift
    n_startup_trials n_ei_candidates multivariate group constant_liar consider_prior prior_weight consider_magic_clip
    consider_endpoints warn_independent_sampling population_size crossover_prob swapping_prob mutation_prob qmc_type
    scramble independent_sampler_seed sigma0 restart_strategy positive_label pos_label average top_k top_ratio
    head_ratio tail_ratio lift_threshold min_approval_rate bad_rate_threshold profit_rate loss_rate
    """.split())
_MAXIMUM = {
    "n_jobs": 8,
    "num_workers": 8,
    "cv": 10,
    "n_splits": 10,
    "n_runs": 100,
    "n_estimators": 5000,
    "num_boost_round": 5000,
    "num_iterations": 5000,
    "iterations": 5000,
    "max_epochs": 1000,
    "max_iter": 10000,
    "depth": 32,
    "max_depth": 64,
    "num_layers": 32,
    "hidden_dim": 4096,
    "batch_size": 65536,
    "max_n_bins": 100,
    "population_size": 1000,
    "generations": 1000,
    "time_limit": 600,
}


def operator_access(key):
    """返回助手禁用算子的原因，可用算子返回空字符串。"""
    if not isinstance(key, str) or key not in OPERATORS:
        return "请选择已登记的内置画布算子"
    if key in custom.CONTRACTS:
        return "助手不能执行自定义 Python 算子"
    if key in DATA_SOURCES and key not in _SOURCES:
        return "助手仅能读取当前已绑定的数据快照，不能重新取数"
    if key in {"read_source", "define_labels", "pair_samples"}:
        return "版本 2 画布请使用标签定义、字段集筛选和样本划分"
    if "tabpfn" in key.lower():
        return "该模型需要加载外部预训练权重，请在画布中手动配置"
    if key == "RegexSelector":
        return "助手不运行自定义正则表达式，请使用字段集筛选"
    return ""


def parameter_access(name):
    """仅供算法参数字典和搜索空间使用，节点本身另按各自模型校验。"""
    if isinstance(name, str) and name in _PARAMETERS:
        return ""
    return "助手不支持此扩展参数，请在画布中手动配置"


def parameter_limit(name):
    """供助手目录展示受限参数的最大值。"""
    return _MAXIMUM.get(name)


def _literal(name, value):
    if isinstance(value, list):
        for item in value:
            _literal(name, item)
        return
    if value is None:
        return
    if name in _MAXIMUM:
        if type(value) not in (float, int) or value > _MAXIMUM[name] or value < (-1 if name == "max_depth" else 0):
            raise ValueError(f"助手参数 {name} 超出允许范围，最大为 {_MAXIMUM[name]}")
        if name in {"n_jobs", "num_workers"} and value < 1:
            raise ValueError("请为助手指定至少一个工作线程")
    if isinstance(value, str):
        if not re.fullmatch(r"[\w .,:+%\-]{0,256}", value) or ".." in value or "__" in value or value.lower() in {"custom", "python", "hub", "tabpfn"}:
            raise ValueError("算法参数只接受本地方法标识、字段名或普通常量")
    elif type(value) not in (int, float, bool):
        raise ValueError("算法参数仅支持已登记的配置或字面量")


def _options(values):
    if not isinstance(values, dict):
        raise ValueError("画布算法参数应为对象")
    for key, value in values.items():
        reason = parameter_access(key)
        if reason:
            field = str(key) if re.fullmatch(r"[A-Za-z0-9_]{1,64}", str(key)) else "未知字段"
            raise ValueError(f"{field}：{reason}")
        if key == "selectors":
            if not isinstance(value, list) or not 1 <= len(value) <= 16:
                raise ValueError("组合筛选需要 1 到 16 个子筛选器")
            for stage in value:
                if not isinstance(stage, dict) or set(stage) - {"method", "options"} or operator_access(stage.get("method")) or stage["method"] not in selection.SELECTORS or stage["method"] == "CompositeFeatureSelector":
                    raise ValueError("组合筛选中含有不允许的子筛选器")
                _options(stage.get("options", {}))
        elif key in _NESTED and value is not None:
            _options(value)
        elif key in {"class_weight", "class_weights", "feature_map", "mapping", "monotone_constraints", "special_codes", "user_splits", "weights"} and isinstance(value, dict):
            for field, item in value.items():
                _literal("", field)
                _literal("", item)
        else:
            _literal(key, value)


def _search(space, grid):
    combinations = 1
    for name, candidates in space.items():
        if parameter_access(name) or name in _NESTED or name == "selectors":
            raise ValueError("搜索空间只能调整已开放的模型参数")
        if isinstance(candidates, dict):
            if set(candidates) - {"type", "choices", "options", "prior", "low", "high", "log", "step", "q"}:
                raise ValueError("搜索空间含未开放的分布参数")
            for key, value in candidates.items():
                _literal(name if key in {"choices", "options", "low", "high"} else "", value)
            if not isinstance(candidates.get("type"), str):
                raise ValueError("搜索空间字典必须指定分布类型")
            if name in _MAXIMUM and candidates["type"] not in {"int", "float", "categorical", "choice", "uniform", "randint"}:
                raise ValueError("有上限的训练参数请使用离散候选或显式上下界")
            candidates = candidates.get("choices", candidates.get("options"))
        else:
            _literal(name, candidates)
        if grid:
            if not isinstance(candidates, list) or not candidates:
                raise ValueError("网格搜索需要离散候选列表")
            combinations *= len(candidates)
            if combinations > 64:
                raise ValueError("助手一次网格搜索最多支持 64 组候选")


def _bounded(value, depth=0):
    if depth > 16:
        raise ValueError("画布参数嵌套过深")
    if isinstance(value, (list, dict)):
        if len(value) > 10000:
            raise ValueError("画布单项配置过大")
        for item in value.values() if isinstance(value, dict) else value:
            _bounded(item, depth + 1)
    elif isinstance(value, str):
        if len(value) > 20000 or "\x00" in value:
            raise ValueError("画布文本过长或包含无效字符")
    elif type(value) in (float, int):
        if not -1e15 <= value <= 1e15:
            raise ValueError("画布参数须为有限数值")
    elif value is not None and type(value) is not bool:
        raise ValueError("画布参数只接受 JSON 数据")


def _ordered_nodes(graph):
    """按依赖顺序验证衍生字段，不能用画布保存时的节点顺序推断字段可见性。"""
    nodes = {node.id: node for node in graph.nodes}
    if len(nodes) != len(graph.nodes):
        raise ValueError("画布节点标识不能重复")
    order = TopologicalSorter({key: () for key in nodes})
    for edge in graph.edges:
        if edge.target not in nodes or edge.source not in nodes:
            raise ValueError("画布连线引用了不存在的节点")
        order.add(edge.target, edge.source)
    try:
        return [nodes[key] for key in order.static_order()]
    except CycleError:
        raise ValueError("画布节点之间不能循环依赖") from None


def validate_canvas(graph: FlowGraph, metadata):
    """在预览、保存和提交前检查整张画布，包括未连接的节点，不执行用户表达式。"""
    source = "graph_dataset" if metadata.get("kind") == "graph" else "pandas_frame"
    if not any(n.op == source for n in graph.nodes):
        raise ValueError("画布必须包含当前数据快照的取数节点")
    fields = {c["name"]: "boolean" if c.get("dtype", "").lower() in {"bool", "boolean"} else "string" if c.get("kind") == "category" else c.get("kind", "numeric") for c in metadata.get("columns", [])}
    for node in _ordered_nodes(graph):
        reason = operator_access(node.op)
        if reason:
            raise ValueError(reason)
        if not re.fullmatch(r"[\w-]+", node.id):
            raise ValueError("画布节点标识只能包含文字、数字、下划线和短横线")
        raw = node.params
        _bounded(raw)
        if raw.get("label_mode") == "python" or raw.get("target_code") or raw.get("source_fields") or raw.get("inferred_sources") or raw.get("opaque_sources"):
            raise ValueError("助手不接受 Python 标签或自定义标签来源")
        try:
            parsed = OPERATORS[node.op][4](**raw)
            params = parsed.model_dump() if hasattr(parsed, "model_dump") else parsed.dict()
        except (ValidationError, TypeError, AttributeError, RecursionError) as exc:
            raise ValueError("画布节点含未知参数或参数格式错误") from exc
        if node.op in _SOURCES:
            if node.op != source or raw.get("dataset_id") != metadata["id"] or type(raw.get("revision")) is not int or raw["revision"] != metadata.get("revision", 1):
                raise ValueError("所有取数节点必须绑定当前数据集及版本")
            if parsed.acquisition != Acquisition():
                raise ValueError("助手只能使用已绑定快照，禁止重新取数")
        if node.op == "configure_search":
            if params["sampler"] not in TuningSampler.BUILTIN_SAMPLERS or params["hub_package"] != "samplers/auto_sampler" or params["hub_class"] != "AutoSampler":
                raise ValueError("请使用本地内置采样器，助手不加载外部采样器")
            if params["metric"] == "custom" or params["metric_code"] not in ("", ops.DEFAULT_METRIC_CODE):
                raise ValueError("助手不执行自定义评估函数")
            if params["n_trials"] > 64 or (params["cv"] or 0) > 10:
                raise ValueError("助手搜索最多支持 64 次试验和 10 折验证")
            _search(params["search_space"], params["sampler"] in {"grid", "bruteforce"})
        for key in params.keys() & {"method", "metric"}:
            _literal(key, params[key])
        if node.op == "graph_search" and params["candidates"] is not None:
            _search(params["candidates"], params["search_method"] == "grid")
        if node.op == "train_graph" and params["learner"] not in GRAPH_LEARNERS:
            raise ValueError("请选择平台内置图学习器")
        if node.op in {"train_model", "train_regression"}:
            if params["model"] not in {spec.fixed.get("model") for name, spec in ALGORITHMS.items() if not operator_access(name)}:
                raise ValueError("请选择助手支持的本地模型")
        if node.op == "derive_feature":
            parsed = parse_expression_text(params["expression"], fields)
            fields[params["field_name"]] = parsed["type"]
        if node.op == "define_rule":
            validated_rules([params])
        if node.op == "mine_tree_rules":
            if len(params["tree_edits"]) > 128 or params["top_n"] > 200:
                raise ValueError("助手最多支持 128 次手工调整和 200 条树规则")
            for edit in params["tree_edits"]:
                if edit.keys() - {"node", "action", "split_mode", "feature", "threshold", "thresholds", "category_groups", "missing_branch", "missing_separate", "grow"}:
                    raise ValueError("树节点只支持内置分裂或剪枝参数")
        if "parts" in params:
            if any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", part["id"]) for part in params["parts"]):
                raise ValueError("划分端口标识无效")
            if any(part["condition"] is not None for part in params["parts"]):
                if params["parts"][-1]["condition"] is not None:
                    raise ValueError("最后一个分区用于接收其余样本，不接受额外条件")
                ops.partition_conditions(params["parts"])
        for key in params.keys() & _CONFIGS:
            _options(params[key])
