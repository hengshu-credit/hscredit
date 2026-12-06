"""按选定数据端口读取字段提示，复用流程的校验和内置数据运算。"""

import pandas as pd

from .flow_fields import META, protected_fields, report_columns
from .flow import ConfigModel, DATA_SOURCES, FRAME_METHODS, SPLITTERS, FlowGraph, FlowNode, FlowEdge, bind_inputs, execute_step, plan_graph, port_value
from .storage import dataset_columns


class FramePortRequest(ConfigModel):
    """指定用于统计字段提示的上游子图与输出端口。

    **参数**

    :param flow_graph: 包含节点和有向连线的画布图。
    :param source: 上游来源或待解析的 Python 源文本。
    :param source_port: 上游输出端口标识。

    **输出结果**

    返回 FramePortRequest 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        FramePortRequest(flow_graph=graph, source="derive", source_port="out")
    """

    flow_graph: FlowGraph
    source: str
    source_port: str


TABLE_OPERATORS = (set(DATA_SOURCES) - {"graph_dataset"}) | FRAME_METHODS | set(SPLITTERS) | {"split_dataset", "concat_frames", "merge_frames"}


def port_columns(workspace, request):
    """沿指定分支执行可预览的内置数据步骤，统计该端口的实际字段。

    **参数**

    :param workspace: 工作空间，负责按版本读取快照及定位资源。
    :param request: 当前接口的请求配置。

    **输出结果**

    字段名、类型、示例值及标签/报告角色列表。

    **演示样例**

    .. code-block:: python

        columns = port_columns(workspace, request)
    """
    graph = request.flow_graph
    if request.source not in {n.id for n in graph.nodes} or any(n.op not in TABLE_OPERATORS for n in graph.nodes):
        raise ValueError("字段预览仅支持取数、划分、合并和特征工程的内置数据表端口")
    if any(n.params.get("label_mode") == "python" for n in graph.nodes):
        raise ValueError("Python 标签字典在运行流程时计算，编辑时使用声明的字段提示")
    end = "@preview"
    ids = {n.id for n in graph.nodes}
    while end in ids:
        end += "_"
    end_node = FlowNode(id=end, op="field_set", x=0, y=0)
    end_edge = FlowEdge(source=request.source, source_port=request.source_port, target=end)
    subgraph = graph.copy(update={"nodes": [*graph.nodes, end_node], "edges": [*graph.edges, end_edge]})
    values = {}
    kinds = {}
    for node, params, edges, _ in plan_graph(subgraph, set(), workspace=workspace):
        args, wired = bind_inputs(node.op, edges, lambda e: port_value(values[e.source], kinds[e.source], e.source_port))
        if node.id == end:
            frame = wired["data"]
            if not isinstance(frame, pd.DataFrame):
                raise ValueError("请选择数据表输出端口")
            columns = dataset_columns(frame)
            meta = frame.attrs.get(META, {})
            labels = meta.get("labels", [])
            report = set(report_columns(meta))
            protected = protected_fields(meta)
            for col in columns:
                name = col["name"]
                col.update(labelField=name in labels, primaryLabel=bool(labels and name == labels[0]), regressionTarget=name in labels and meta.get("task_type") == "regression", labelSource=name in meta.get("sources", []), reportField=name in report, reportOnly=name in report and name in protected)
            return columns
        values[node.id] = execute_step(node, params, args, wired, workspace)
        kinds[node.id] = node.op
    raise ValueError("未找到数据表输出")
