"""将已校验、已绑定快照的页面任务编排成流程画布，保留页面原有结果协议。"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .flow import FlowEdge, FlowGraph, FlowNode, _run_steps, _topology
from .storage import Workspace, write_json

GRAPH_FILE = "task-flow.json"
LABELS = ("label_mode", "target", "targets", "primary_index", "target_order", "positive_label", "positive_labels", "evaluation_targets", "tag", "operator", "dpd", "overdue", "dpds", "overdue_operator", "del_grey", "handle_missing_target", "include_target_features")


def pick(config, *fields, scopes=()):
    """把字段和底层库参数分配到使用它们的节点，保留显式空值。"""
    params = {key: config[key] for key in fields if key in config}
    options = config.get("library_params", {})
    selected = {key: options[key] for key in scopes if key in options}
    if selected:
        params["library_params"] = selected
    return params


def _module(kind):
    # 仅服务器生成的图能使用业务算子。手动画布的目录、端口和权限校验保持独立。
    if kind in {"explore", "interaction"}:
        from . import task_explore as module
    elif kind in {"strategy", "ruleset"}:
        from . import task_strategy as module
    elif kind in {"model", "explain"}:
        from . import task_model as module
    elif kind == "third_party":
        from . import task_third_party as module
    else:
        raise ValueError(f"不支持的分析任务：{kind}")
    return module


def _configuration(parameters):
    """从各节点还原跨步骤共用的字段投影、标签和库参数。"""
    config = {}
    for params in parameters:
        for name, value in params.items():
            if name == "library_params":
                config.setdefault(name, {}).update(value)
            else:
                config[name] = value
    return config


def _definition(build, config, *, publish):
    """声明各节点的参数归属，执行前也用它核对快照，防止错接另一种任务。"""
    definitions = []

    def add(op, title, params):
        definitions.append((op, title, params))

    build(add, config)
    if publish:
        add("task_result", "整理页面结果与工作簿", {})
    # 页面保留未启用的配置项。只存一次，保证模型元数据等需要完整配置的产物可复现。
    used = _configuration(params for _, _, params in definitions)
    source = definitions[0][2]
    source.update({k: v for k, v in config.items() if k not in used and k != "flow_graph"})
    if "library_params" in used:
        for scope, options in config["library_params"].items():
            if scope not in used["library_params"]:
                source.setdefault("library_params", {})[scope] = options
    return definitions


def _compose(definitions):
    nodes = [FlowNode(id=op, op=op, title=title, params=params, x=60 + 260 * index, y=80) for index, (op, title, params) in enumerate(definitions)]
    edges = [FlowEdge(source=parent.id, target=child.id) for parent, child in zip(nodes, nodes[1:])]
    return FlowGraph(version=2, nodes=nodes, edges=edges)


def edited_configuration(graph):
    """只接受任务节点的单向连接。计算步骤仍由校验后的业务参数生成。"""
    order, parents = _topology(graph)
    nodes = {node.id: node for node in graph.nodes}
    if not order or order[-1] != "task_result":
        raise ValueError("任务画布缺少最终报告节点")
    fields, scopes = set(), set()
    for index, key in enumerate(order):
        node = nodes[key]
        if node.id != node.op or parents[key] != ([FlowEdge(source=order[index - 1], target=key)] if index else []):
            raise ValueError("任务画布的步骤和连线由任务配置决定，请检查节点连接")
        options = node.params.get("library_params", {})
        if not isinstance(options, dict) or "flow_graph" in node.params:
            raise ValueError("节点参数格式不正确")
        if fields.intersection(node.params) or scopes.intersection(options):
            raise ValueError("请勿在多个节点重复配置同一参数")
        fields.update(set(node.params) - {"library_params"})
        scopes.update(options)
    config = _configuration(nodes[key].params for key in order)
    module = _module(config.get("kind"))
    if any(key not in module.OPERATORS for key in order[:-1]):
        raise ValueError("任务画布中包含其他类型的算子")
    # 标签表单的简写在首次校验时已展开，重配只使用可编辑的规范字段。
    if config.get("overdue") and config.get("dpds"):
        for key in ("tag", "operator", "dpd"):
            config.pop(key, None)
    return config


def build_task_graph(config, layout=None):
    """每份样本按最终配置独立生成画布。编辑时只复用布局和标题，不复用旧算子或旧参数。"""
    graph = _compose(_definition(_module(config["kind"]).build, config, publish=True))
    if layout is None:
        return graph
    old = {node.id: node for node in layout.nodes}
    graph.direction = layout.direction
    same_steps = set(old) == {node.id for node in graph.nodes}
    if same_steps:
        graph.groups = layout.groups
    for index, node in enumerate(graph.nodes):
        previous = old.get(node.id)
        if previous:
            node.title = previous.title or node.title
            node.width, node.height = previous.width, previous.height
        if same_steps:
            node.x, node.y = previous.x, previous.y
        elif graph.direction == "TB":
            node.x, node.y = 180, 80 + index * 160
    return graph


def save_task_graph(directory, config, layout=None):
    """任务私有快照单独保存，不重复塞入列表、重配表单或下载产物。"""
    graph = build_task_graph(config, layout)
    payload = graph.model_dump() if hasattr(graph, "model_dump") else graph.dict()
    write_json(directory / GRAPH_FILE, payload, compact=True)
    return payload


def load_task_graph(directory, config):
    """旧队列只有页面配置，在执行前补建画布。已存在的损坏画布不能静默替换。"""
    try:
        return json.loads((directory / GRAPH_FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return save_task_graph(directory, config)


@dataclass
class TaskContext:
    """仅在当前进程内存活的节点运行环境，数据和模型经连线传递。"""

    workspace: Workspace
    directory: Path
    progress: Callable
    config: dict


def _result(ctx, result, params):
    if not any(file.endswith(".xlsx") for file in result["artifacts"]):
        from .job_reports import write_result_workbook

        ctx.progress(97, "正在生成 Excel 报告")
        result["artifacts"].append(write_result_workbook(ctx.directory, result).name)
    return result


def _execute(graph, definitions, operators, ctx, execution):
    order, parents = _topology(graph)
    nodes = {node.id: node for node in graph.nodes}
    if len(order) != len(definitions):
        raise ValueError("任务画布节点数量与配置不一致")
    steps = []
    for index, key in enumerate(order):
        node = nodes[key]
        op, title, params = definitions[index]
        if node.op != op or node.op not in operators or node.params != params:
            raise ValueError(f"{title}：任务画布与已校验的配置或数据版本不一致")
        edges = parents[key]
        expected = [FlowEdge(source=order[index - 1], target=key)] if index else []
        if edges != expected:
            raise ValueError(f"{node.title}：任务节点连线不完整或端口错误")
        steps.append((node, node.params, edges, key))

    # 只有正式任务有报告末节点。库内直接调用不写任务索引。
    outputs = None
    if "task_result" in operators:
        from .task_outputs import TaskOutputs

        outputs = TaskOutputs(ctx.directory)

    def run_node(index, step, origin, resolve, terminal):
        node, params, edges, _ = step
        value = resolve(edges[0]) if edges else None
        result = operators[node.op](ctx, value, params)
        if outputs is not None:
            outputs.record(node, result)
        return result

    return _run_steps(steps, run_node, execution)


def run_task_graph(graph, workspace, config, directory, progress, execution):
    """运行任务私有画布，输入取自已落盘的节点参数，输出取自报告末节点。"""
    module = _module(config["kind"])
    definitions = _definition(module.build, config, publish=True)
    operators = {**module.OPERATORS, "task_result": _result}
    params = _configuration(node.params for node in graph.nodes)
    return _execute(graph, definitions, operators, TaskContext(workspace, directory, progress, params), execution)


def run_direct(build, operators, workspace, config, directory, progress):
    """库内直调复用同一组计算节点，由调用者自行决定是否生成附加工作簿。"""
    definitions = _definition(build, config, publish=False)
    return _execute(_compose(definitions), definitions, operators, TaskContext(workspace, directory, progress, config), None)
