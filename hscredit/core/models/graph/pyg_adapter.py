"""PyG ``Data``/``HeteroData`` 与 hscredit 图数据契约的转换。"""

from .data import GraphData, HeteroGraphData


def from_pyg(data):
    """提取同构或异构 PyG 数据中的特征、消息边、候选边、标签和分区信息。

    **参数**

    :param data: PyG Data、Batch 或 HeteroData。每个建模节点类型需提供 x。

    **输出结果**

    :return: 同构输入返回 GraphData，异构输入返回 HeteroGraphData，保留类型和边方向。

    **参考引用**

    `PyG Data <https://pytorch-geometric.readthedocs.io/en/stable/generated/torch_geometric.data.Data.html>`_、`PyG HeteroData <https://pytorch-geometric.readthedocs.io/en/stable/generated/torch_geometric.data.HeteroData.html>`_。

    **参考样例**

    >>> import torch
    >>> from torch_geometric.data import Data
    >>> from hscredit import from_pyg
    >>> native = Data(x=torch.eye(3), edge_index=torch.tensor([[0, 1], [1, 2]]))
    >>> from_pyg(native).num_nodes
    3
    """
    if isinstance(data, HeteroGraphData) or isinstance(data, GraphData):
        return data
    if hasattr(data, "x_dict") and hasattr(data, "edge_index_dict"):
        x_dict = {name: value for name, value in data.x_dict.items()}
        edge_attr_dict = {kind: data[kind].edge_attr for kind in data.edge_types if "edge_attr" in data[kind]}
        y_dict = {}
        edge_label_index_dict = {}
        edge_y_dict = {}
        train_mask_dict = {}
        val_mask_dict = {}
        test_mask_dict = {}
        batch_dict = {}
        subgraph_batch_dict = {}
        for name in x_dict:
            store = data[name]
            if getattr(store, "y", None) is not None:
                y_dict[name] = store.y
            for field, target in (("train_mask", train_mask_dict), ("val_mask", val_mask_dict), ("test_mask", test_mask_dict)):
                if getattr(store, field, None) is not None:
                    target[name] = getattr(store, field)
            if getattr(store, "batch", None) is not None:
                batch_dict[name] = store.batch
            if getattr(store, "subgraph_batch", None) is not None:
                subgraph_batch_dict[name] = store.subgraph_batch
        edge_masks = {name: {} for name in ("train", "val", "test")}
        for edge_type in getattr(data, "edge_types", ()):
            store = data[edge_type]
            for name, masks in edge_masks.items():
                if f"{name}_mask" in store:
                    masks[edge_type] = store[f"{name}_mask"]
            if getattr(store, "edge_label_index", None) is not None:
                edge_label_index_dict[edge_type] = store.edge_label_index
            if getattr(store, "edge_label", None) is not None:
                edge_y_dict[edge_type] = store.edge_label
        return HeteroGraphData(
            x_dict=x_dict,
            edge_index_dict=data.edge_index_dict,
            edge_attr_dict=edge_attr_dict,
            y_dict=y_dict or None,
            edge_label_index_dict=edge_label_index_dict or None,
            edge_y_dict=edge_y_dict or None,
            **{f"{name}_edge_mask_dict": masks or None for name, masks in edge_masks.items()},
            y=getattr(data, "y", None),
            train_mask=getattr(data, "train_mask", None),
            val_mask=getattr(data, "val_mask", None),
            test_mask=getattr(data, "test_mask", None),
            batch_dict=batch_dict or None,
            subgraph_batch_dict=subgraph_batch_dict or None,
            train_mask_dict=train_mask_dict or None,
            val_mask_dict=val_mask_dict or None,
            test_mask_dict=test_mask_dict or None,
        )
    if hasattr(data, "x") and hasattr(data, "edge_index"):
        graph_class = GraphData
        edge_attr = getattr(data, "edge_attr", None)
        extra = {}
        if getattr(data, "temporal_summary", None) is not None:
            from .temporal import TemporalGraphData

            graph_class = TemporalGraphData
            edge_attr = getattr(data, "edge_weight", edge_attr)
            extra = {
                name: getattr(data, name, None)
                for name in (
                    "node_positions",
                    "target_frame",
                    "temporal_summary",
                    "user_edge_index",
                    "user_edge_weight",
                )
            }
            extra["feature_names"] = tuple(data.feature_names)
        return graph_class(
            x=data.x,
            edge_index=data.edge_index,
            edge_attr=edge_attr,
            y=getattr(data, "y", None),
            batch=getattr(data, "batch", None),
            subgraph_batch=getattr(data, "subgraph_batch", None),
            subgraph_index=getattr(data, "subgraph_index", None),
            edge_label_index=getattr(data, "edge_label_index", None),
            edge_y=getattr(data, "edge_y", getattr(data, "edge_label", None)),
            edge_label=getattr(data, "edge_label", None),
            train_mask=getattr(data, "train_mask", None),
            val_mask=getattr(data, "val_mask", None),
            test_mask=getattr(data, "test_mask", None),
            **extra,
        )
    raise TypeError("输入对象不是 PyG Data/HeteroData")


def to_pyg(graph):
    """将 hscredit 图转换为可交给 PyG 操作的张量数据对象。

    **参数**

    :param graph: GraphData 或 HeteroGraphData，特征、边索引与监督目标须行对齐。

    **输出结果**

    :return: PyG Data 或 HeteroData。候选关系标签保存在 edge_label，节点和整图标签保存在相应的 y。

    **参考引用**

    `PyG Data <https://pytorch-geometric.readthedocs.io/en/stable/generated/torch_geometric.data.Data.html>`_、`PyG HeteroData <https://pytorch-geometric.readthedocs.io/en/stable/generated/torch_geometric.data.HeteroData.html>`_。

    **参考样例**

    >>> import numpy as np
    >>> from hscredit import GraphData
    >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
    >>> from hscredit import to_pyg
    >>> tuple(to_pyg(graph).edge_index.shape)
    (2, 3)
    """
    try:
        import torch
        from torch_geometric.data import Data, HeteroData
    except ImportError as exc:
        raise ImportError('PyG 数据对象需要安装 "hscredit[graph]"') from exc
    from ...._compat import prepare_dependency

    prepare_dependency("torch_geometric")
    if isinstance(graph, GraphData):
        kwargs = {"x": graph.x, "edge_index": graph.edge_index}
        for name in ("edge_attr", "y", "batch", "subgraph_batch", "subgraph_index", "edge_label_index", "edge_y", "edge_label", "train_mask", "val_mask", "test_mask"):
            value = getattr(graph, name, None)
            if value is not None:
                kwargs[name] = value
        if graph.edge_y is not None:
            kwargs["edge_label"] = graph.edge_y
        result = Data(**{name: torch.as_tensor(value) for name, value in kwargs.items()})
        if getattr(graph, "temporal_summary", None) is not None:
            result.edge_weight = result.edge_attr
            for name in ("node_positions", "user_edge_index", "user_edge_weight"):
                value = getattr(graph, name)
                if value is not None:
                    result[name] = torch.as_tensor(value)
            for name in ("target_frame", "temporal_summary", "feature_names"):
                result[name] = getattr(graph, name)
        return result
    if not isinstance(graph, HeteroGraphData):
        raise TypeError("输入对象必须是 GraphData 或 HeteroGraphData")
    result = HeteroData()
    if graph.y is not None:
        result.y = torch.as_tensor(graph.y)
    for field in ("train_mask", "val_mask", "test_mask"):
        value = getattr(graph, field)
        if value is not None:
            setattr(result, field, torch.as_tensor(value))
    for node_type, value in graph.x_dict.items():
        result[node_type].x = torch.as_tensor(value)
        for field, values in (("y", graph.y_dict), ("train_mask", graph.train_mask_dict), ("val_mask", graph.val_mask_dict), ("test_mask", graph.test_mask_dict), ("batch", graph.batch_dict), ("subgraph_batch", graph.subgraph_batch_dict)):
            if values is not None and node_type in values:
                setattr(result[node_type], field, torch.as_tensor(values[node_type]))
    for edge_type, edge_index in graph.edge_index_dict.items():
        result[edge_type].edge_index = torch.as_tensor(edge_index, dtype=torch.long)
        for name in ("train", "val", "test"):
            masks = getattr(graph, f"{name}_edge_mask_dict") or {}
            if edge_type in masks:
                result[edge_type][f"{name}_mask"] = torch.as_tensor(masks[edge_type], dtype=torch.bool)
        if graph.edge_attr_dict and edge_type in graph.edge_attr_dict:
            result[edge_type].edge_attr = torch.as_tensor(graph.edge_attr_dict[edge_type])
        if graph.edge_label_index_dict and edge_type in graph.edge_label_index_dict:
            result[edge_type].edge_label_index = torch.as_tensor(graph.edge_label_index_dict[edge_type], dtype=torch.long)
        if graph.edge_y_dict and edge_type in graph.edge_y_dict:
            result[edge_type].edge_label = torch.as_tensor(graph.edge_y_dict[edge_type])
    return result


__all__ = ["from_pyg", "to_pyg"]
