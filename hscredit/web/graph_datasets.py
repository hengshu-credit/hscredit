"""图数据集的 JSON 快照、节点类型和监督目标校验。"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from hscredit.core.models.graph.data import GraphData, HeteroGraphData


@dataclass
class GraphDataset:
    """绑定一个可在 Web 工作空间复用的图快照及其监督任务。

    **参数**

    :param graph: GraphData 或 HeteroGraphData。
    :param task: node、edge、subgraph 或 graph。
    :param target_type: 异构节点任务的节点类型。
    :param target_edge_type: 异构边任务的规范关系。
    :param labels: 完整目标序列，分类时类别从 0 连续编号。
    :param target_frame: 可选的目标级业务字段，每行对应一个原始监督目标，供报告按金额、日期或分组分析。
    :param objective: classification 分类或 regression 回归。

    **输出结果**

    settings 可直接传给学习器，summary 返回资产视图使用的数据规模。

    **参考引用**

    :class:`~hscredit.core.models.graph.GraphData`。

    **参考样例**

    >>> from hscredit.web.graph_datasets import parse_graph_dataset, karate_dataset
    >>> asset = parse_graph_dataset(karate_dataset())
    >>> asset.summary()["targets"]
    34
    """

    graph: object
    task: str
    target_type: object
    target_edge_type: object
    labels: np.ndarray
    target_frame: Optional[pd.DataFrame] = None
    objective: str = "classification"

    @property
    def heterogeneous(self):
        return isinstance(self.graph, HeteroGraphData)

    @property
    def settings(self):
        task = dict(task=self.task, target_type=self.target_type, target_edge_type=self.target_edge_type)
        if self.objective == "regression":
            return dict(task, objective="regression")
        return dict(task, num_classes=int(self.labels.max()) + 1)

    def summary(self):
        g = self.graph
        counts = g.num_nodes_dict if self.heterogeneous else {"节点": g.num_nodes}
        edges = g.edge_index_dict.values() if self.heterogeneous else [g.edge_index]
        return {"task": self.task, "graph_type": "heterogeneous" if self.heterogeneous else "homogeneous", "nodes": sum(counts.values()), "edges": sum(e.shape[1] for e in edges), "targets": len(self.labels), "node_counts": counts, "classes": self.settings.get("num_classes"), "target_fields": [] if self.target_frame is None else self.target_frame.columns.tolist()}


def _features(value):
    x = np.asarray(value, dtype=np.float32)
    if x.ndim != 2 or min(x.shape) == 0 or not np.isfinite(x).all():
        raise ValueError("节点特征必须为非空、有限的二维数值矩阵")
    return x


def _edges(value, n_src, n_dst):
    edges = np.asarray(value)
    if edges.ndim != 2 or edges.shape[0] != 2 or (edges.size and edges.dtype.kind not in "iu"):
        raise ValueError("边索引必须为两行整数，分别表示起点和终点")
    if edges.size and (edges.min() < 0 or edges[0].max() >= n_src or edges[1].max() >= n_dst):
        raise ValueError("边索引超出对应节点类型的范围")
    return edges.astype(np.int64, copy=False)


def _groups(value, n):
    arr = np.asarray(value)
    if arr.shape != (n,) or arr.dtype.kind not in "iu" or arr.min() < 0:
        raise ValueError("每个节点都需要一个非负整数分组编号")
    return arr


def parse_graph_dataset(payload):
    """校验图 JSON 的节点特征、边索引、类别标签与分组编号，生成可训练的图数据集。

    **参数**

    :param payload: 含 task 和 graph 的字典。异构目标额外提供 target_type 或 target_edge_type，关系键在 JSON 中写作 源__关系__目的。

    **输出结果**

    :return: GraphDataset。特征为数值矩阵，边为两行整数索引。错误的节点引用、分组或类别抛出 ValueError。

    **参考引用**

    `PyG Data <https://pytorch-geometric.readthedocs.io/en/stable/generated/torch_geometric.data.Data.html>`_。

    **参考样例**

    >>> from hscredit.web.graph_datasets import parse_graph_dataset
    >>> asset = parse_graph_dataset({"task": "node", "graph": {"x": [[0], [1]], "edge_index": [[0], [1]], "y": [0, 1]}})
    >>> asset.settings["num_classes"]
    2
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("graph"), dict):
        raise ValueError("图文件需要包含 task 和 graph 对象")
    task = payload.get("task")
    if task not in {"node", "edge", "subgraph", "graph"}:
        raise ValueError("task 须为 node、edge、subgraph 或 graph")
    node_type = payload.get("target_type")
    relation = payload.get("target_edge_type")
    if isinstance(relation, list):
        relation = tuple(relation)
    raw = dict(payload["graph"])
    try:
        if "x_dict" in raw:
            xs = {k: _features(v) for k, v in raw["x_dict"].items()}
            raw["x_dict"] = xs
            for field in ("edge_index_dict", "edge_label_index_dict"):
                if field in raw:
                    result = {}
                    for key, value in raw[field].items():
                        src, rel, dst = HeteroGraphData._edge_type(key)
                        result[src, rel, dst] = _edges(value, len(xs[src]), len(xs[dst]))
                    raw[field] = result
            graph = HeteroGraphData(**raw)
            if task == "node":
                y, count = graph.y_dict[node_type], len(xs[node_type])
            elif task == "edge":
                relation = HeteroGraphData._edge_type(relation)
                targets = (graph.edge_label_index_dict or {}).get(relation, graph.edge_index_dict[relation])
                y, count = graph.edge_y_dict[relation], targets.shape[1]
        else:
            x = raw["x"] = _features(raw["x"])
            for field in ("edge_index", "edge_label_index"):
                if field in raw:
                    raw[field] = _edges(raw[field], len(x), len(x))
            graph = GraphData(**raw)
            xs = {"节点": x}
            if task == "node":
                y, count = graph.y, graph.num_nodes
            elif task == "edge":
                y, count = graph.edge_y, graph.target_index.shape[1]
        if task in {"graph", "subgraph"}:
            field = "batch" if task == "graph" else "subgraph_batch"
            if task == "subgraph" and isinstance(graph, GraphData) and graph.subgraph_index is not None:
                ids = np.unique(graph.subgraph_index[1])
            else:
                groups = {"节点": raw[field]} if isinstance(graph, GraphData) else raw[field + "_dict"]
                ids = np.unique(np.concatenate([_groups(groups[k], len(x)) for k, x in xs.items()]))
                if not np.array_equal(ids, np.arange(len(ids))):
                    raise ValueError("分组编号必须从 0 开始连续")
            count, y = len(ids), graph.y
        labels = np.asarray(y)
        if labels.shape != (count,) or labels.dtype.kind not in "iub" or count == 0:
            raise ValueError("每个预测目标需要一个整数类别标签")
        # 关系边的属性属于消息边。不同的候选边集按端点编码评分。
        attr_groups = graph.edge_attr_dict.values() if isinstance(graph, HeteroGraphData) else [graph.edge_attr]
        for values in attr_groups:
            if values is not None:
                arr = np.asarray(values, dtype=float)
                if arr.ndim not in (1, 2) or not np.isfinite(arr).all():
                    raise ValueError("边特征须为每边一行的有限数值")
        parent_groups = graph.batch_dict if isinstance(graph, HeteroGraphData) else graph.batch
        if parent_groups is not None:
            if isinstance(graph, GraphData):
                src, dst = graph.edge_index
                crosses = np.any(graph.batch[src] != graph.batch[dst])
            else:
                crosses = any(np.any(graph.batch_dict[src][idx[0]] != graph.batch_dict[dst][idx[1]]) for (src, _, dst), idx in graph.edge_index_dict.items())
            if crosses:
                raise ValueError("独立整图之间存在跨图边，请检查 batch 编号")
        classes = np.unique(labels)
        if len(classes) < 2 or not np.array_equal(classes, np.arange(len(classes))):
            raise ValueError("分类数据需要至少两个从 0 开始连续编号的类别")
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError(f"图数据缺少有效的特征、关系、分组或目标字段：{exc}") from exc
    metadata = payload.get("target_frame")
    if metadata is not None:
        if not (isinstance(metadata, dict) and all(isinstance(v, list) and len(v) == count for v in metadata.values()) or isinstance(metadata, list) and all(isinstance(row, dict) for row in metadata)):
            raise ValueError("target_frame 须为业务字段到等长数组的映射，或逐目标的记录列表")
        metadata = pd.DataFrame(metadata)
        if len(metadata) != count or not all(isinstance(k, str) and k.strip() for k in metadata) or "源数据目标编号" in metadata:
            raise ValueError("target_frame 须与原始目标等长，使用有效业务字段名，源数据目标编号由平台生成")
    return GraphDataset(graph, task, node_type, relation, labels.astype(np.int64), metadata)


def karate_dataset():
    """读取 NetworkX 随包提供的 Zachary 俱乐部网络。节点特征为度和聚类系数，标签来自分裂后的两个阵营。

    **参数**

    无。

    **输出结果**

    :return: 可直接注册或以 UTF-8 写成 JSON 的 Python 字典，含 34 个节点、156 条有向消息边。

    **参考引用**

    `NetworkX Karate Club <https://networkx.org/documentation/stable/reference/generated/networkx.generators.social.karate_club_graph.html>`_。

    **参考样例**

    >>> from hscredit.web.graph_datasets import karate_dataset
    >>> len(karate_dataset()["graph"]["y"])
    34
    """
    import networkx as nx

    network = nx.karate_club_graph()
    return {
        "task": "node",
        "graph": {
            "x": [[network.degree(i), nx.clustering(network, i)] for i in network],
            "edge_index": np.asarray(list(network.to_directed().edges)).T.tolist(),
            "y": [int(network.nodes[i]["club"] == "Officer") for i in network],
        },
    }
