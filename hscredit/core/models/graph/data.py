"""图学习数据容器与 PyG/PyTorch 之间的轻量数据契约。"""

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple

import numpy as np


def _numpy_metadata(value):
    """将监督标签、掩码等小型元数据移到 CPU；特征和消息边保留原设备。"""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _check_endpoints(index, sources, targets, name):
    if index.shape[1] and (index.min() < 0 or index[0].max() >= sources or index[1].max() >= targets):
        raise ValueError(f"{name} 引用了不存在的节点")


def _normalise_edge_index(edge_index):
    """将边索引统一为 ``(2, E)``，保留 torch 张量以便后续迁移设备。"""
    if hasattr(edge_index, "ndim") and type(edge_index).__module__.startswith("torch"):
        value = edge_index
        if value.is_floating_point() and (not value.isfinite().all() or not value.eq(value.floor()).all()):
            raise ValueError("edge_index 必须是有限整数")
        if value.ndim != 2:
            raise ValueError("edge_index 必须是二维数组")
        if value.shape[0] == 2:
            return value.long()
        if value.shape[1] == 2:
            return value.t().contiguous().long()
        raise ValueError("edge_index 的形状必须为 (2, E) 或 (E, 2)")
    value = np.asarray(edge_index)
    if value.size == 0:
        return np.empty((2, 0), dtype=np.int64)
    if value.ndim != 2 or 2 not in value.shape:
        raise ValueError("edge_index 的形状必须为 (2, E) 或 (E, 2)")
    value = value if value.shape[0] == 2 else value.T
    if not np.issubdtype(value.dtype, np.integer):
        if not np.isfinite(value).all() or not np.equal(value, np.floor(value)).all():
            raise ValueError("edge_index 必须是有限整数")
    return value.astype(np.int64, copy=False)


def _normalise_mask(mask, length, name):
    if mask is None:
        return None
    value = _numpy_metadata(mask)
    if value.ndim != 1 or len(value) != length:
        raise ValueError(f"{name} 必须是一维布尔数组且与目标数量等长")
    if value.dtype.kind not in "biuf" or not np.all((value == 0) | (value == 1)):
        raise ValueError(f"{name} 只能包含布尔值或 0/1，不能使用缺失值或位置列表")
    return value.astype(bool, copy=False)


@dataclass
class GraphData:
    """保存同一类型节点的特征、用于消息传递的有向边以及任务的监督目标。无向连接可用两个方向的边表示。

    **参数**

    :param x: 具有 shape 的二维数组或张量，按节点编号排列，形状为 (N, F)。
    :param edge_index: 整数 COO 索引，推荐 (2, E)，两行分别为源和目的节点。也接受 (E, 2)，2×2 按两行解释。
    :param edge_attr: 可选，一维或二维数值数组，每一行对应一条消息边。
    :param y: 节点、子图或整图标签，按其目标编号排列。二分类编码为 0/1。
    :param batch: 可选，长度 N 的整图编号，从 0 连续编号，每个编号对应一行整图标签。
    :param subgraph_index: 同构图的可选二行整数矩阵，每列是 (节点编号, 子图编号)。允许节点同时出现在多个子图，与 subgraph_batch 二选一。
    :param subgraph_batch: 可选，长度 N 的子图编号，每个节点属于一个待分类的子图。
    :param edge_label_index: 可选，形状 (2, Q) 的候选边，允许与消息边集不同。省略时按消息边顺序预测。
    :param edge_y: 可选，长度 Q 的候选边标签。边分类时也可通过 fit 的 y 显式传入。
    :param edge_label: 与 PyG 同名的边标签，未给 edge_y 时用于填充 edge_y。
    :param train_mask: 可选，长度与监督目标数相同的布尔向量，True 表示参与训练损失。
    :param val_mask: 可选，验证目标布尔掩码，用于同图验证。
    :param test_mask: 可选，测试目标布尔掩码，可用于筛选预测以及报告的 target_masks。

    **属性**

    :ivar num_nodes: 节点特征行数，包含孤立节点。
    :ivar num_edges: 消息边数。
    :ivar target_index: 边任务预测使用的索引。

    **输出结果**

    保存为 GraphData，可直接传给图学习器、绘图函数和报告。

    **参考引用**

    `PyG Data <https://pytorch-geometric.readthedocs.io/en/stable/generated/torch_geometric.data.Data.html>`_

    **参考样例**

    >>> import numpy as np
    >>> from hscredit import GraphData
    >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
    >>> graph.num_nodes, graph.num_edges, graph.num_targets
    (4, 3, 4)
    """

    x: Any
    edge_index: Any
    edge_attr: Optional[Any] = None
    y: Optional[Any] = None
    batch: Optional[Any] = None
    subgraph_batch: Optional[Any] = None
    edge_label_index: Optional[Any] = None
    edge_y: Optional[Any] = None
    edge_label: Optional[Any] = None
    train_mask: Optional[Any] = None
    val_mask: Optional[Any] = None
    test_mask: Optional[Any] = None
    subgraph_index: Optional[Any] = None

    def __post_init__(self):
        if not hasattr(self.x, "shape") or len(self.x.shape) != 2:
            raise ValueError("x 必须是二维节点特征矩阵")
        self.edge_index = _normalise_edge_index(self.edge_index)
        if self.edge_attr is not None and len(self.edge_attr) != self.num_edges:
            raise ValueError("edge_attr 必须与边数等长")
        if self.edge_label_index is not None:
            self.edge_label_index = _normalise_edge_index(self.edge_label_index)
            _check_endpoints(self.edge_label_index, self.num_nodes, self.num_nodes, "edge_label_index")
        if self.edge_y is None and self.edge_label is not None:
            self.edge_y = self.edge_label
        self.batch = self._normalise_index(self.batch, "batch")
        self.subgraph_batch = self._normalise_index(self.subgraph_batch, "subgraph_batch")
        for name in ("batch", "subgraph_batch"):
            group = getattr(self, name)
            if group is not None and (len(group) != self.num_nodes or not np.array_equal(np.unique(group), np.arange(len(np.unique(group))))):
                raise ValueError(f"{name} 必须为每个节点提供从 0 连续编号的分组")
        if self.subgraph_index is not None:
            membership = _numpy_metadata(_normalise_edge_index(self.subgraph_index))
            if self.subgraph_batch is not None or membership.shape[1] == 0 or np.any(membership < 0) or membership[0].max() >= self.num_nodes:
                raise ValueError("subgraph_index 需要有效的节点与子图编号，与 subgraph_batch 二选一")
            ids = np.unique(membership[1])
            if not np.array_equal(ids, np.arange(len(ids))) or np.unique(membership, axis=1).shape != membership.shape:
                raise ValueError("子图须从 0 连续编号，每个节点与子图的成员关系须唯一")
            self.subgraph_index = membership
        self.train_mask = _normalise_mask(self.train_mask, self.num_targets, "train_mask")
        self.val_mask = _normalise_mask(self.val_mask, self.num_targets, "val_mask")
        self.test_mask = _normalise_mask(self.test_mask, self.num_targets, "test_mask")

    @property
    def num_nodes(self):
        """节点特征矩阵的行数，包含没有任何相邻边的节点。"""
        return int(self.x.shape[0])

    @property
    def num_edges(self):
        """消息传递图的有向边数；双向录入的一对边计为两条。"""
        return int(self.edge_index.shape[1])

    @property
    def target_index(self):
        """边任务的候选边索引；未指定候选时返回消息边索引。"""
        return self.edge_label_index if self.edge_label_index is not None else self.edge_index

    @property
    def num_targets(self):
        """按候选边、子图分组、整图分组、节点的顺序推断当前数据掩码长度。"""
        if self.edge_y is not None or self.edge_label_index is not None:
            return int(self.target_index.shape[1])
        if self.subgraph_index is not None:
            return int(self.subgraph_index[1].max()) + 1
        if self.y is not None and np.ndim(self.y) != 0:
            return len(self.y)
        if self.subgraph_batch is not None:
            return int(np.max(np.asarray(self.subgraph_batch))) + 1 if len(self.subgraph_batch) else 0
        if self.batch is not None:
            return int(np.max(np.asarray(self.batch))) + 1 if len(self.batch) else 0
        return self.num_nodes

    def __len__(self):
        return self.num_nodes

    @staticmethod
    def _normalise_index(value, name):
        if value is None:
            return None
        array = _numpy_metadata(value)
        if array.ndim != 1:
            raise ValueError(f"{name} 必须是一维整数数组")
        if not np.issubdtype(array.dtype, np.integer):
            if not np.isfinite(array).all() or not np.equal(array, np.floor(array)).all():
                raise ValueError(f"{name} 必须是有限整数")
        return array.astype(np.int64, copy=False)


@dataclass
class HeteroGraphData:
    """用节点类型和规范关系三元组保存异构图。每种节点类型使用自己的特征宽度和从零开始的局部编号。

    **参数**

    :param x_dict: 节点类型到二维特征矩阵的映射。
    :param edge_index_dict: (源节点类型, 关系, 目的节点类型) 到 (2, E) 的映射。
    :param edge_attr_dict: 可选，各关系消息边的数值属性，行顺序与 edge_index_dict 相同。
    :param y_dict: 可选，各目标节点类型的一维类别数组。
    :param y: 可选，子图或整图级的一维类别数组。
    :param batch_dict: 可选，每种节点类型的整图编号数组。同一整图在所有类型中使用相同编号。
    :param subgraph_batch_dict: 可选，每种节点类型的子图编号，按编号跨类型池化。
    :param edge_label_index_dict: 可选，每种监督关系的候选边索引，端点沿用类型内的编号。
    :param edge_y_dict: 可选，监督关系与候选边标签的映射。
    :param train_edge_mask_dict: 可选，每种关系的训练目标掩码。
    :param val_edge_mask_dict: 可选，每种关系的验证目标掩码。
    :param test_edge_mask_dict: 可选，每种关系的测试目标掩码。
    :param train_mask: 可选，子图或整图的训练掩码。
    :param val_mask: 可选，子图或整图的验证掩码。
    :param test_mask: 可选，子图或整图的测试掩码。
    :param train_mask_dict: 可选，每种节点类型的训练目标掩码。
    :param val_mask_dict: 可选，每种节点类型的验证目标掩码。
    :param test_mask_dict: 可选，每种节点类型的测试目标掩码。

    **属性**

    :ivar node_types: 节点类型元组。
    :ivar edge_types: 规范关系三元组的元组。
    :ivar num_nodes_dict: 各节点类型的节点数。

    **输出结果**

    HeteroGraphData 实例。调用模型时通过 target_type 或 target_edge_type 选择监督对象。

    **参考引用**

    `PyG HeteroData <https://pytorch-geometric.readthedocs.io/en/stable/generated/torch_geometric.data.HeteroData.html>`_

    **参考样例**

    >>> import numpy as np
    >>> from hscredit import HeteroGraphData
    >>> x = {"客户": np.eye(4, dtype="float32"), "设备": np.eye(2, dtype="float32")}
    >>> edges = {("设备", "关联", "客户"): [[0, 0, 1, 1], [0, 1, 2, 3]]}
    >>> graph = HeteroGraphData(x, edges, y_dict={"客户": [0, 1, 0, 1]})
    >>> graph.num_nodes_dict
    {'客户': 4, '设备': 2}
    """

    x_dict: Mapping[str, Any]
    edge_index_dict: Mapping[Tuple[str, str, str], Any]
    edge_attr_dict: Optional[Mapping[Tuple[str, str, str], Any]] = None
    y_dict: Optional[Mapping[str, Any]] = None
    y: Optional[Any] = None
    batch_dict: Optional[Mapping[str, Any]] = None
    subgraph_batch_dict: Optional[Mapping[str, Any]] = None
    edge_label_index_dict: Optional[Mapping[Tuple[str, str, str], Any]] = None
    edge_y_dict: Optional[Mapping[Tuple[str, str, str], Any]] = None
    train_edge_mask_dict: Optional[Mapping[Tuple[str, str, str], Any]] = None
    val_edge_mask_dict: Optional[Mapping[Tuple[str, str, str], Any]] = None
    test_edge_mask_dict: Optional[Mapping[Tuple[str, str, str], Any]] = None
    train_mask: Optional[Any] = None
    val_mask: Optional[Any] = None
    test_mask: Optional[Any] = None
    train_mask_dict: Optional[Mapping[str, Any]] = None
    val_mask_dict: Optional[Mapping[str, Any]] = None
    test_mask_dict: Optional[Mapping[str, Any]] = None

    def __post_init__(self):
        self.x_dict = dict(self.x_dict)
        if not self.x_dict:
            raise ValueError("异构图至少需要一种节点类型")
        self.edge_index_dict = {self._edge_type(key): _normalise_edge_index(value) for key, value in self.edge_index_dict.items()}
        self.edge_attr_dict = {self._edge_type(key): value for key, value in (self.edge_attr_dict or {}).items()}
        for key, value in self.edge_attr_dict.items():
            if key not in self.edge_index_dict or len(value) != self.edge_index_dict[key].shape[1]:
                raise ValueError(f"关系 {key!r} 的 edge_attr 与边数不一致")
        self.y_dict = None if self.y_dict is None else dict(self.y_dict)
        self.batch_dict = None if self.batch_dict is None else {k: GraphData._normalise_index(v, "batch_dict") for k, v in self.batch_dict.items()}
        self.subgraph_batch_dict = None if self.subgraph_batch_dict is None else {k: GraphData._normalise_index(v, "subgraph_batch_dict") for k, v in self.subgraph_batch_dict.items()}
        self.edge_label_index_dict = None if self.edge_label_index_dict is None else {self._edge_type(key): _normalise_edge_index(value) for key, value in self.edge_label_index_dict.items()}
        for key, index in (self.edge_label_index_dict or {}).items():
            if key not in self.edge_index_dict:
                raise ValueError(f"候选边关系 {key!r} 没有对应的消息关系")
            _check_endpoints(index, len(self.x_dict[key[0]]), len(self.x_dict[key[2]]), str(key))
        self.edge_y_dict = None if self.edge_y_dict is None else {self._edge_type(key): _numpy_metadata(value) for key, value in self.edge_y_dict.items()}
        self.train_edge_mask_dict = self._edge_masks(self.train_edge_mask_dict, "train_edge_mask")
        self.val_edge_mask_dict = self._edge_masks(self.val_edge_mask_dict, "val_edge_mask")
        self.test_edge_mask_dict = self._edge_masks(self.test_edge_mask_dict, "test_edge_mask")
        self.train_mask_dict = self._masks(self.train_mask_dict, "train_mask")
        self.val_mask_dict = self._masks(self.val_mask_dict, "val_mask")
        self.test_mask_dict = self._masks(self.test_mask_dict, "test_mask")

    @staticmethod
    def _edge_type(key):
        if isinstance(key, tuple) and len(key) == 3:
            return tuple(str(item) for item in key)
        if isinstance(key, str) and key.count("__") == 2:
            return tuple(key.split("__"))
        raise ValueError("异构图关系键必须为 (源节点类型, 关系类型, 目标节点类型)")

    def _masks(self, masks, name):
        if masks is None:
            return None
        result = {}
        for node_type, value in masks.items():
            if node_type not in self.x_dict:
                raise ValueError(f"{name} 包含未知节点类型 {node_type!r}")
            result[node_type] = _normalise_mask(value, len(self.x_dict[node_type]), f"{name}[{node_type!r}]")
        return result

    def _edge_masks(self, masks, name):
        if masks is None:
            return None
        result = {}
        for edge_type, value in masks.items():
            edge_type = self._edge_type(edge_type)
            index = self.edge_label_index_dict.get(edge_type, self.edge_index_dict.get(edge_type)) if self.edge_label_index_dict is not None else self.edge_index_dict.get(edge_type)
            if index is None:
                raise ValueError(f"{name} 包含未知关系 {edge_type!r}")
            result[edge_type] = _normalise_mask(value, index.shape[1], f"{name}[{edge_type!r}]")
        return result

    @property
    def node_types(self):
        """返回节点类型名称元组，顺序与 x_dict 一致。"""
        return tuple(self.x_dict)

    @property
    def edge_types(self):
        """返回消息关系三元组元组，顺序与 edge_index_dict 一致。"""
        return tuple(self.edge_index_dict)

    @property
    def num_nodes_dict(self):
        """返回节点类型到其特征矩阵行数的字典。"""
        return {key: int(value.shape[0]) for key, value in self.x_dict.items()}

    def __len__(self):
        return sum(self.num_nodes_dict.values())


def as_graph_data(value):
    """将建模或报告入口收到的图转换成 hscredit 图对象。

    **参数**

    :param value: GraphData、HeteroGraphData、含构造字段的字典或 PyG Data/HeteroData。

    **输出结果**

    :return: GraphData 或 HeteroGraphData，已有 hscredit 图对象直接返回。

    **参考引用**

    :func:`hscredit.core.models.graph.from_pyg`。

    **参考样例**

    >>> import numpy as np
    >>> from hscredit import GraphData
    >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
    >>> from hscredit.core.models.graph import as_graph_data
    >>> as_graph_data(graph) is graph
    True
    """
    if isinstance(value, (GraphData, HeteroGraphData)):
        return value
    if isinstance(value, Mapping):
        if "x_dict" in value or "edge_index_dict" in value:
            return HeteroGraphData(**value)
        return GraphData(**value)
    if hasattr(value, "x_dict") or (hasattr(value, "x") and hasattr(value, "edge_index")):
        from .pyg_adapter import from_pyg

        return from_pyg(value)
    raise TypeError("图输入必须是 GraphData、HeteroGraphData、PyG Data 或 PyG HeteroData")


__all__ = ["GraphData", "HeteroGraphData", "as_graph_data"]
