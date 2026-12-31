"""把完整消息图的推理结果按监督目标对齐为模型报告所需的行。"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..core.models.graph.data import HeteroGraphData, _numpy_metadata
from ..exceptions import ValidationError

TEMPORAL_FIELDS = ("源行号", "用户标识", "目标时间", "回溯时间")
USER_RELATION = ("用户", "时序", "用户")


@dataclass
class GraphTargets:
    graph: object
    positions: np.ndarray
    labels: np.ndarray
    probability: object
    decisions: object


def target_index(model, graph):
    """返回节点类型、候选关系、候选端点及监督目标数量。"""
    hetero = isinstance(graph, HeteroGraphData)
    if model.task == "node":
        kind = model._target_type_for(graph) if hetero else None
        return kind, None, None, len(graph.x_dict[kind] if hetero else graph.x)
    if model.task == "edge":
        relation = model._target_edge_type_for(graph) if hetero else None
        query = (graph.edge_label_index_dict or {}).get(relation, graph.edge_index_dict[relation]) if hetero else graph.target_index
        query = _numpy_metadata(query)
        return None, relation, query, query.shape[1]
    return None, None, None, model._target_count(graph)


def target_positions(mask, count):
    if count < 1:
        raise ValidationError("图报告至少需要一个监督目标")
    if mask is None:
        return np.arange(count)
    selected = _numpy_metadata(mask)
    if selected.dtype.kind != "b" or selected.shape != (count,) or not selected.any():
        raise ValidationError("报告掩码须为与监督目标等长且至少选中一行的布尔向量")
    return np.flatnonzero(selected)


def selected_target(target, index, positions):
    """在原图目标上对齐外部标签，让标准报告仅在所选样本上执行标签策略。"""
    if target is None or isinstance(target, str) or callable(target):
        return target
    if isinstance(target, dict):
        return {name: selected_target(value, index, positions) for name, value in target.items()}
    if isinstance(target, pd.Series):
        if not target.index.equals(index):
            if not target.index.is_unique or not index.is_unique:
                raise ValidationError("外部图标签的索引须可与目标元数据一一对齐")
            target = target.reindex(index)
        return target.iloc[positions]
    values = _numpy_metadata(target)
    if values.shape != (len(index),):
        raise ValidationError("外部图标签须与原图目标等长")
    return values[positions]


def normalize_graph_prediction(model, result, count, method):
    """校验原图预测，保留各类别概率与模型决策使用的列顺序。"""
    is_probability = method in ("predict_proba", "predict_prob")
    values = _numpy_metadata(result)
    n = int(model.num_classes)
    classes = np.asarray(getattr(model, "classes_", np.arange(n)))
    if classes.shape != (n,) or not np.array_equal(np.sort(classes), np.arange(n)):
        raise ValidationError("图分类模型的 classes_ 须含从 0 到 num_classes-1 的各类别")
    if is_probability:
        if n == 2 and values.shape in ((count,), (count, 1)):
            p = values.reshape(-1)
            values = np.column_stack((1 - p, p))
            classes = np.arange(n)
        if values.shape != (count, n) or not np.isfinite(values).all() or (values < 0).any() or (values > 1).any() or not np.allclose(values.sum(1), 1.0, atol=1e-6):
            raise ValidationError("图模型概率应为每个目标一行、各列有限且合计为 1 的类别概率")
        # 保留原始 argmax 的平局决策，表中概率按真实类别编号排列。
        return values[:, np.argsort(classes)], classes[values.argmax(axis=1)], None
    if values.shape not in ((count,), (count, 1)) or not np.isfinite(values).all():
        raise ValidationError("图模型的评估分数须为与目标等长的一维有限数组")
    values = values.reshape(-1)
    if method == "predict":
        if not np.isin(values, classes).all():
            raise ValidationError("predict 返回了未登记的图类别")
        return None, values.astype(int), None
    return None, None, values


def _columns(values, ids, prefix):
    """按原始目标或节点编号取行，保留 DataFrame 字段名。"""
    if isinstance(values, pd.DataFrame):
        data = values.iloc[ids].reset_index(drop=True).copy(deep=False)
        data.columns = [prefix + str(name) for name in values.columns]
        return data
    array = _numpy_metadata(values)[ids]
    if array.ndim == 1:
        array = array[:, None]
    return pd.DataFrame(array, columns=[f"{prefix}特征_{i}" for i in range(array.shape[1])])


def target_features(model, graph, positions, index, embeddings):
    """提供目标级变量及样本定位字段，关系属性只用于与消息边逐行对应的候选。"""
    kind, relation, query, count = index
    ids = pd.DataFrame({"目标位置": positions})
    if getattr(graph, "temporal_summary", None):
        metadata = graph.target_frame
        if len(metadata) != count or not metadata.columns.is_unique:
            raise ValidationError("时序图定位表须与原图目标等长且字段唯一")
        for name in TEMPORAL_FIELDS:
            if name in metadata:
                ids[name] = metadata[name].iloc[positions].reset_index(drop=True)
    if query is not None:
        ids["源节点编号"], ids["目的节点编号"] = query[:, positions]
        if relation is not None:
            ids["候选关系"] = " / ".join(relation)
    if kind is not None:
        ids["目标节点类型"] = kind
    if embeddings is not None:
        prefix = "回归头输入" if getattr(model, "objective_", None) == "regression" else "分类头输入"
        fields = _columns(embeddings, positions, prefix)
    elif model.task == "node":
        x = graph.x if kind is None else graph.x_dict[kind]
        fields = _columns(x, positions, "" if isinstance(x, pd.DataFrame) else "节点")
        if getattr(graph, "temporal_summary", None):
            fields.columns = graph.feature_names
    else:
        src, dst = query[:, positions]
        if relation is None:
            left = right = graph.x
            message, attributes = graph.edge_index, graph.edge_attr
        else:
            left, right = graph.x_dict[relation[0]], graph.x_dict[relation[2]]
            message, attributes = graph.edge_index_dict[relation], graph.edge_attr_dict.get(relation)
        parts = [_columns(left, src, "源节点"), _columns(right, dst, "目的节点")]
        width = getattr(model, "edge_attr_dim_", None)
        if width != 0 and attributes is not None and np.array_equal(query, _numpy_metadata(message)):
            parts.append(_columns(attributes, positions, "边"))
        elif width:
            # 与边分类头在独立候选边上采用的零填充相同。
            parts.append(pd.DataFrame(0.0, index=range(len(positions)), columns=[f"边特征_{i}" for i in range(width)]))
        fields = pd.concat(parts, axis=1)
    if not fields.columns.is_unique or set(fields).intersection(ids):
        raise ValidationError("图模型变量名须唯一，并与目标定位字段区分")
    return fields, ids


def topology_table(graph):
    """记录原始图输入的节点、关系和字段宽度，用于部署与图结构说明。"""
    hetero = isinstance(graph, HeteroGraphData)
    nodes = graph.x_dict if hetero else {"节点": graph.x}
    relation = ("订单", "时序", "订单") if getattr(graph, "temporal_summary", None) else ("节点", "连接", "节点")
    edges = graph.edge_index_dict if hetero else {relation: graph.edge_index}
    attrs = graph.edge_attr_dict if hetero else {relation: graph.edge_attr}
    if not hetero and getattr(graph, "user_edge_index", None) is not None:
        edges[USER_RELATION] = graph.user_edge_index
        attrs[USER_RELATION] = graph.user_edge_weight
    rows = [{"对象": "节点", "类型或关系": k, "数量": len(x), "特征数": x.shape[1]} for k, x in nodes.items()]
    for k, edges_of_type in edges.items():
        attr = attrs.get(k)
        shape = () if attr is None else np.shape(attr)
        width = 0 if not shape else (1 if len(shape) == 1 else shape[1])
        rows.append({"对象": "消息边", "类型或关系": " / ".join(k), "数量": edges_of_type.shape[1], "特征数": width})
    return pd.DataFrame(rows)


def temporal_chart(item, *, users):
    """选取分区内最多 16 个目标及其最近前驱，以图内编号展示时间方向和边权。"""
    from ..core.viz.graph_plots import _plot_graph_pyecharts
    from ..core.viz.style import get_palette
    from ..core.viz.utils import NEUTRAL_COLOR

    graph = item.graph
    if users:
        edges, weights, count = graph.user_edge_index, graph.user_edge_weight, graph.num_targets
    else:
        edges, weights, count = graph.edge_index, graph.edge_attr, graph.num_nodes
    edges, weights = _numpy_metadata(edges), _numpy_metadata(weights)
    indices = np.linspace(0, len(item.positions) - 1, min(16, len(item.positions)), dtype=int)
    targets = item.positions[indices]
    if not users and graph.batch is not None:
        anchors = np.full(graph.num_targets, -1, dtype=int)
        np.maximum.at(anchors, graph.batch, np.arange(count))
        targets = anchors[targets]
    previous = np.full(count, -1, dtype=int)
    np.maximum.at(previous, edges[1], edges[0])
    neighbors = previous[targets]
    selected = np.union1d(targets, neighbors[neighbors >= 0])
    visible = np.zeros(count, dtype=bool)
    visible[selected] = True
    keep = visible[edges[0]] & visible[edges[1]]
    links = [{"source": str(a), "target": str(b), "value": f"权重 {w:.6g}"} for (a, b), w in zip(edges[:, keep].T, weights[keep])]
    degree = np.bincount(edges.ravel(), minlength=count)
    label = "用户图" if users else "订单"
    base = get_palette()[0]
    nodes = [
        {
            "name": str(i),
            "degree": int(degree[i]),
            "color": base if i in targets else NEUTRAL_COLOR,
            "tooltip": f"{label}编号 {i}<br/>完整图度数 {degree[i]}",
        }
        for i in selected
    ]
    title = f"{label}时序关系 · 抽取 {len(targets)} 个目标及最近前驱"
    chart = _plot_graph_pyecharts(nodes, links, (12, 8), None, None, title)
    chart.options["series"][0].update(layout="circular", edgeSymbol=["none", "arrow"], edgeSymbolSize=[0, 6])
    return chart
