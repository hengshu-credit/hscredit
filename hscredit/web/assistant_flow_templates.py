"""为助手生成可在流程编辑器中继续配置的二版画布，训练与计算仍由平台算子执行。"""

from hscredit.utils.overdue import overdue_label

from .assistant_tools import validate_features
from .flow import ALGORITHMS, OPERATORS

RECIPES = {
    "classification": "分类训练与留出评估",
    "scorecard": "原生 WOE 评分卡",
    "compare": "同一留出集比较多个模型",
    "selection": "训练集缺失率和 IV 筛选后建模",
    "tuning": "逻辑回归参数搜索",
    "woe": "等频分箱、WOE 编码与逻辑回归",
    "strategy": "单特征规则挖掘与组合回测",
    "tree": "决策树规则挖掘与组合回测",
    "exploration": "标签与字段探索",
    "feature_report": "批量特征分析报告",
    "regression": "连续目标建模与评估",
    "graph": "图目标拆分、图学习与评估",
}
_NAME = {"type": "string", "minLength": 1, "maxLength": 128}
TEMPLATE = {
    "type": "object",
    "additionalProperties": False,
    "required": ["kind"],
    "properties": {
        "kind": {"type": "string", "enum": list(RECIPES), "description": "；".join(f"{k}={v}" for k, v in RECIPES.items())},
        "target": {**_NAME, "description": "二分类字段、连续目标或与 dpd 配合的逾期天数。表格仅 exploration 无标签探索可省略。"},
        "features": {"type": "array", "items": _NAME, "minItems": 1, "maxItems": 200, "uniqueItems": True, "description": "表格必填，仅选择决策时可用字段"},
        "dpd": {"type": "integer", "minimum": 0, "maximum": 3650, "description": "严格大于阈值为坏样本"},
        "positive_label": {"type": ["number", "string", "boolean"], "maxLength": 64, "description": "二分类正类，默认 1"},
        "test_size": {"type": "number", "minimum": 0.1, "maximum": 0.5, "description": "表格测试集比例，默认 0.25"},
        "models": {"type": "array", "items": _NAME, "minItems": 1, "maxItems": 6, "uniqueItems": True, "description": "使用目录中的具体模型 op，如 LogisticRegression、RandomForest、ScoreCard。compare 可指定多个"},
        "amount": {**_NAME, "description": "报告金额字段，不参与训练"},
        "date": {**_NAME, "description": "报告日期字段，不参与训练"},
    },
}


def layout(graph):
    """按拓扑层次布置缺少坐标的节点，保留已有手工布局。环和缺失连线交由画布规划器诊断。"""
    nodes, edges = graph["nodes"], graph["edges"]
    parents = {n["id"]: set() for n in nodes}
    for edge in edges:
        if edge["target"] in parents:
            parents[edge["target"]].add(edge["source"])
    depth = {}
    for _ in nodes:
        ready = {key: 1 + max((depth[p] for p in ps), default=-1) for key, ps in parents.items() if key not in depth and ps <= depth.keys()}
        if not ready:
            break
        depth.update(ready)
    horizontal = graph.get("direction", "LR") == "LR"
    occupied = {(n["x"], n["y"]) for n in nodes if "x" in n and "y" in n}
    for node in nodes:
        if "x" in node and "y" in node:
            continue
        level = depth.get(node["id"], 0)
        row = 0
        while True:
            x, y = (level, row) if horizontal else (row, level)
            point = 150 + x * 290, 115 + y * 178
            if point not in occupied:
                break
            row += 1
        node["x"], node["y"] = point
        occupied.add(point)
    return graph


def _models(kind, configured, metadata):
    if kind == "graph":
        default = "HGT" if metadata.get("graph", {}).get("graph_type") == "heterogeneous" else "GraphSAGE"
        family = "train_graph"
    elif kind == "regression":
        default, family = "LinearRegression", "train_regression"
    else:
        default, family = "LogisticRegression", "train_model"
    models = configured or (["LogisticRegression", "ScoreCard"] if kind == "compare" else ["ScoreCard"] if kind == "scorecard" else [default])
    if (kind == "compare" and len(models) < 2) or (kind != "compare" and len(models) != 1):
        raise ValueError("模型对比至少需要两个候选模型，其他模板只接受一个模型")
    if configured and kind not in {"compare", "classification", "regression", "selection", "graph", "woe"}:
        raise ValueError("该模板已固定算法，请移除 models 或使用通用分类模板")
    if any(op not in ALGORITHMS or ALGORITHMS[op].family != family or ALGORITHMS[op].subgroup == "半监督学习" for op in models):
        raise ValueError("请选择与模板匹配的具体模型算子。半监督模型需自定义画布并连接独立无标签样本")
    return models


def build_template(config, metadata):
    """创建最小可编辑图；调用方在返回、保存或执行前统一进行策略和平台规划校验。"""
    kind = config["kind"]
    nodes, edges = [], []

    def add(key, op, parent=None, port="out", slot="in", **params):
        nodes.append({"id": key, "op": op, "params": params, "title": OPERATORS[op][0]})
        if parent:
            link(parent, key, port, slot)
        return key

    def link(source, target, port="out", slot="in", order=None):
        edge = {"source": source, "target": target, "source_port": port, "target_port": slot}
        if order:
            edge["input_order"] = order
        edges.append(edge)

    graph = {"version": 2, "direction": "LR", "nodes": nodes, "edges": edges}
    models = _models(kind, config.get("models"), metadata)
    if kind == "graph":
        if metadata.get("kind") != "graph" or set(config) - {"kind", "models"}:
            raise ValueError("图学习模板只能在图数据集使用，仅需指定 kind 和可选模型")
        add("source", "graph_dataset")
        add("split", "split_graph", "source")
        add("model", models[0], "split")
        add("report", "graph_report", "model")
        return graph
    if metadata.get("kind") == "graph":
        raise ValueError("请使用 graph 模板，或先切换为表格数据集")
    target, features = config.get("target"), config.get("features")
    if not features or (not target and kind != "exploration"):
        raise ValueError("请先核对目标及决策时点可用特征，填写 target 和 features")
    if not target and {"positive_label", "dpd"} & config.keys():
        raise ValueError("无标签探索无需正类或逾期口径，请去掉 positive_label 和 dpd 或提供 target")
    validate_features(metadata, features, target)
    regression = kind == "regression"
    if regression and {"positive_label", "dpd"} & config.keys() or "dpd" in config and "positive_label" in config:
        raise ValueError("正类取值和逾期口径只能指定一种，连续目标均不适用")
    if "dpd" in config:
        label = {"label_mode": "overdue", "overdue": [target], "dpds": [config["dpd"]], "overdue_operator": ">"}
        stratify = overdue_label(target, config["dpd"], ">")
    else:
        label = {"target": target, **({"task_type": "regression"} if regression else {"positive_label": config.get("positive_label", 1)})}
        stratify = target
    roles = {key: config[key] for key in ("amount", "date") if key in config}
    if set(roles.values()) & {target, *features} or len(set(roles.values())) < len(roles):
        raise ValueError("报告用金额、日期、标签和特征不可重复")
    add("source", "pandas_frame")
    if target:
        add("label", "label_definition", "source", **label)
    add("fields", "field_set", "label" if target else "source", "data" if target else "out", mode="keep", fields=features, **roles)
    if kind in {"exploration", "feature_report"}:
        if "test_size" in config:
            raise ValueError("探索和批量特征报告使用全量样本，无需设置 test_size")
        if kind == "exploration":
            if len(features) > 3:
                raise ValueError("探索模板最多选择三个字段，更多字段请用 feature_report")
            add("report", "exploration_report", "fields", features=features)
        else:
            add("report", "feature_batch_report", features=features)
            link("fields", "report", slot="sample", order=1)
        return graph

    test_size = config.get("test_size", 0.25)
    parts = [{"name": "训练集", "id": "train", "ratio": 1 - test_size}, {"name": "测试集", "id": "test", "ratio": test_size}]
    add("split", "split_random" if regression else "split_stratified", "fields", parts=parts, **({} if regression else {"stratify": stratify}))
    previous, port = "split", "@samples"
    if kind in {"strategy", "tree"}:
        add("rules", "mine_rules" if kind == "strategy" else "mine_tree_rules", previous, port)
        add("policy", "combine_rules")
        link("rules", "policy", slot="group", order=1)
        add("report", "evaluate_report", "policy")
        return graph
    if kind == "selection":
        add("nulls", "NullSelector", previous, port)
        previous, port = add("iv", "IVSelector", "nulls"), "out"
    elif kind == "woe":
        add("bins", "QuantileBinning", previous, port)
        previous, port = add("woe", "WOEEncoder", "bins"), "out"
    elif kind == "tuning":
        add("search", "configure_search", search_space={"C": [0.1, 1.0, 10.0]}, n_trials=3, cv=3)
    for i, model in enumerate(models, 1):
        suffix = str(i) if kind == "compare" else ""
        key = add("model" + suffix, model, previous, port, "train" if regression else "in")
        if kind == "tuning":
            link("search", key, slot="tuning")
        add("report" + suffix, "regression_report" if regression else "evaluate_report", key)
    if kind == "compare":
        add("comparison", "comparison_report")
        for i in range(1, len(models) + 1):
            link("model" + str(i), "comparison", slot="model", order=i)
        link("split", "comparison", "test", "sample", 1)
    return graph
