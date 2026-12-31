"""PyG GCN、GAT、GraphSAGE、GIN 与异构 HGT 模型入口。"""

from .base import BaseGraphModel


class GraphModel(BaseGraphModel):
    """通过 architecture 选择同构或异构编码器，训练所选任务的分类或回归头。

    **参数**

    完整输入参数继承自 :class:`~hscredit.core.models.graph.BaseGraphModel`。architecture 默认为 graphsage，task 默认为 node。
    默认分类，设置 objective="regression" 预测连续目标。

    **属性**

    :ivar classes_: 分类时从 0 开始的类别列表。
    :ivar embedding_dim_: 图编码器的输出维数。

    **输出结果**

    GraphModel 实例，构造签名和每个参数的默认值见 :class:`~hscredit.core.models.graph.BaseGraphModel`。

    **参考引用**

    `PyG 模型与算子 <https://pytorch-geometric.readthedocs.io/en/2.7.0/modules/nn.html>`_。

    **参考样例**

    >>> import numpy as np
    >>> from hscredit import GraphData
    >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
    >>> from hscredit import GraphModel
    >>> model = GraphModel(architecture="gin", task="node", max_epochs=1)
    >>> model.fit(graph).predict(graph).shape
    (4,)
    """


PyGGraphModel = GraphModel


class GCN(BaseGraphModel):
    """对含自环的邻接矩阵做度归一化，聚合相邻节点表示。 适合将邻接同质性作为比较基线。

    **参数**

    :param kwargs: 转给 :class:`~hscredit.core.models.graph.BaseGraphModel` 的构造参数，包括 task、objective、hidden_dim、num_layers、loss 和 operator_kwargs。

    **属性**

    :ivar embedding_dim_: 编码器输出宽度。
    :ivar classes_: 分类时概率列对应的整数类别。

    **输出结果**

    fit 返回已训练的 GCN 实例。分类时 predict_proba 返回 (目标数, 类别数) 的概率矩阵。
    使用 objective="regression" 时 predict 返回长度等于目标数的一维回归预测。

    **参考引用**

    `PyG GCNConv 算子及论文 <https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.nn.conv.GCNConv.html>`_。

    **参考样例**

    >>> import numpy as np
    >>> from hscredit import GraphData
    >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
    >>> from hscredit import GCN
    >>> model = GCN(hidden_dim=8, num_layers=1, max_epochs=1, validation_fraction=0)
    >>> probabilities = model.fit(graph).predict_proba(graph)
    >>> probabilities.shape
    (4, 2)
    >>> model = GCN(task="node", objective="regression", hidden_dim=8, max_epochs=1)
    >>> model.fit(graph, y=[-0.2, 0.9, 2.4, 1.1]).predict(graph).shape
    (4,)
    """

    def __init__(self, **kwargs):
        kwargs.pop("architecture", None)
        super().__init__(architecture="gcn", **kwargs)


class GraphSAGE(BaseGraphModel):
    """分别变换本节点特征和邻居聚合结果，在独立新图上复用学到的聚合器。 本实现使用给定图的完整邻域，operator_kwargs 可传 aggr。

    **参数**

    :param kwargs: 转给 :class:`~hscredit.core.models.graph.BaseGraphModel` 的构造参数，包括 task、hidden_dim、num_layers、loss 和 operator_kwargs。

    **属性**

    :ivar embedding_dim_: 编码器输出宽度。
    :ivar classes_: 概率列对应的整数类别。

    **输出结果**

    构造返回 GraphSAGE 估计器。fit 返回已训练的当前实例，predict_proba 返回 (目标数, 类别数) 的 NumPy 数组。

    **参考引用**

    `PyG SAGEConv 算子及论文 <https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.nn.conv.SAGEConv.html>`_。

    **参考样例**

    >>> import numpy as np
    >>> from hscredit import GraphData
    >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
    >>> from hscredit import GraphSAGE
    >>> model = GraphSAGE(hidden_dim=8, num_layers=1, max_epochs=1, validation_fraction=0, operator_kwargs={"aggr": "mean"})
    >>> probabilities = model.fit(graph).predict_proba(graph)
    >>> probabilities.shape
    (4, 2)
    """

    def __init__(self, **kwargs):
        kwargs.pop("architecture", None)
        super().__init__(architecture="graphsage", **kwargs)


class GAT(BaseGraphModel):
    """对邻接边计算注意力，按权重更新每个目标节点。 heads 指定注意力头数，各头取均值，输出维度为 hidden_dim。

    **参数**

    :param kwargs: 转给 :class:`~hscredit.core.models.graph.BaseGraphModel` 的构造参数，包括 task、hidden_dim、num_layers、loss 和 operator_kwargs。

    **属性**

    :ivar embedding_dim_: 编码器输出宽度。
    :ivar classes_: 概率列对应的整数类别。

    **输出结果**

    构造返回 GAT 估计器。fit 返回已训练的当前实例，predict_proba 返回 (目标数, 类别数) 的 NumPy 数组。

    **参考引用**

    `PyG GATConv 算子及论文 <https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.nn.conv.GATConv.html>`_。

    **参考样例**

    >>> import numpy as np
    >>> from hscredit import GraphData
    >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
    >>> from hscredit import GAT
    >>> model = GAT(hidden_dim=8, num_layers=1, max_epochs=1, validation_fraction=0, heads=2)
    >>> probabilities = model.fit(graph).predict_proba(graph)
    >>> probabilities.shape
    (4, 2)
    """

    def __init__(self, **kwargs):
        kwargs.pop("architecture", None)
        super().__init__(architecture="gat", **kwargs)


class GIN(BaseGraphModel):
    """对邻居表示求和，再用多层感知机编码自身及邻居特征。 在 operator_kwargs 设置 train_eps=True 可学习自身特征的系数。

    **参数**

    :param kwargs: 转给 :class:`~hscredit.core.models.graph.BaseGraphModel` 的构造参数，包括 task、hidden_dim、num_layers、loss 和 operator_kwargs。

    **属性**

    :ivar embedding_dim_: 编码器输出宽度。
    :ivar classes_: 概率列对应的整数类别。

    **输出结果**

    构造返回 GIN 估计器。fit 返回已训练的当前实例，predict_proba 返回 (目标数, 类别数) 的 NumPy 数组。

    **参考引用**

    `PyG GINConv 算子及论文 <https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.nn.conv.GINConv.html>`_。

    **参考样例**

    >>> import numpy as np
    >>> from hscredit import GraphData
    >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
    >>> from hscredit import GIN
    >>> model = GIN(hidden_dim=8, num_layers=1, max_epochs=1, validation_fraction=0, operator_kwargs={"train_eps": True})
    >>> probabilities = model.fit(graph).predict_proba(graph)
    >>> probabilities.shape
    (4, 2)
    """

    def __init__(self, **kwargs):
        kwargs.pop("architecture", None)
        super().__init__(architecture="gin", **kwargs)


class HGT(BaseGraphModel):
    """按节点类型投影特征，按规范关系计算异构 Transformer 注意力。 hidden_dim 须能被 heads 整除。节点分类选择 target_type，边分类选择 target_edge_type。

    **参数**

    :param kwargs: 转给 :class:`~hscredit.core.models.graph.BaseGraphModel` 的构造参数，包括 task、hidden_dim、num_layers、loss 和 operator_kwargs。

    **属性**

    :ivar embedding_dim_: 编码器输出宽度。
    :ivar classes_: 概率列对应的整数类别。

    **输出结果**

    构造返回 HGT 估计器。fit 返回已训练的当前实例，predict_proba 返回 (目标数, 类别数) 的 NumPy 数组。

    **参考引用**

    `PyG HGTConv 算子及论文 <https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.nn.conv.HGTConv.html>`_。

    **参考样例**

    >>> import numpy as np
    >>> from hscredit import HeteroGraphData
    >>> x = {"客户": np.eye(4, dtype="float32"), "设备": np.eye(2, dtype="float32")}
    >>> edges = {("设备", "关联", "客户"): [[0, 0, 1, 1], [0, 1, 2, 3]]}
    >>> graph = HeteroGraphData(x, edges, y_dict={"客户": [0, 1, 0, 1]})
    >>> from hscredit import HGT
    >>> model = HGT(hidden_dim=8, num_layers=1, max_epochs=1, validation_fraction=0, heads=2, target_type="客户")
    >>> probabilities = model.fit(graph).predict_proba(graph)
    >>> probabilities.shape
    (4, 2)
    """

    def __init__(self, **kwargs):
        kwargs.pop("architecture", None)
        kwargs.setdefault("graph_type", "heterogeneous")
        super().__init__(architecture="hgt", **kwargs)


class HAN(BaseGraphModel):
    """分别聚合不同关系的邻居，并通过语义注意力合并表示。 可将业务元路径预先构造为边类型。hidden_dim 须能被 heads 整除。

    **参数**

    :param kwargs: 转给 :class:`~hscredit.core.models.graph.BaseGraphModel` 的构造参数，包括 task、hidden_dim、num_layers、loss 和 operator_kwargs。

    **属性**

    :ivar embedding_dim_: 编码器输出宽度。
    :ivar classes_: 概率列对应的整数类别。

    **输出结果**

    构造返回 HAN 估计器。fit 返回已训练的当前实例，predict_proba 返回 (目标数, 类别数) 的 NumPy 数组。

    **参考引用**

    `PyG HANConv 算子及论文 <https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.nn.conv.HANConv.html>`_。

    **参考样例**

    >>> import numpy as np
    >>> from hscredit import HeteroGraphData
    >>> x = {"客户": np.eye(4, dtype="float32"), "设备": np.eye(2, dtype="float32")}
    >>> edges = {("设备", "关联", "客户"): [[0, 0, 1, 1], [0, 1, 2, 3]]}
    >>> graph = HeteroGraphData(x, edges, y_dict={"客户": [0, 1, 0, 1]})
    >>> from hscredit import HAN
    >>> model = HAN(hidden_dim=8, num_layers=1, max_epochs=1, validation_fraction=0, heads=2, target_type="客户")
    >>> probabilities = model.fit(graph).predict_proba(graph)
    >>> probabilities.shape
    (4, 2)
    """

    def __init__(self, **kwargs):
        kwargs.pop("architecture", None)
        kwargs.setdefault("graph_type", "heterogeneous")
        super().__init__(architecture="han", **kwargs)


class GATv2(BaseGraphModel):
    """使用 GATv2 动态注意力，根据源节点与目的节点的组合计算邻居权重。 heads 控制并行注意力头数，dropout 用于注意力系数和层间正则化。

    **参数**

    :param kwargs: 转给 :class:`~hscredit.core.models.graph.BaseGraphModel` 的构造参数，包括 task、hidden_dim、num_layers、loss 和 operator_kwargs。

    **属性**

    :ivar embedding_dim_: 编码器输出宽度。
    :ivar classes_: 概率列对应的整数类别。

    **输出结果**

    构造返回 GATv2 估计器。fit 返回已训练的当前实例，predict_proba 返回 (目标数, 类别数) 的 NumPy 数组。

    **参考引用**

    `PyG GATv2Conv 算子及论文 <https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.nn.conv.GATv2Conv.html>`_。

    **参考样例**

    >>> import numpy as np
    >>> from hscredit import GraphData
    >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
    >>> from hscredit import GATv2
    >>> model = GATv2(hidden_dim=8, num_layers=1, max_epochs=1, validation_fraction=0, heads=2)
    >>> probabilities = model.fit(graph).predict_proba(graph)
    >>> probabilities.shape
    (4, 2)
    """

    def __init__(self, **kwargs):
        kwargs.pop("architecture", None)
        super().__init__(architecture="gatv2", **kwargs)


class GraphTransformer(BaseGraphModel):
    """在已有邻接边上计算多头点积注意力，聚合目的节点的邻域。 operator_kwargs 可传 beta=True，在根节点与消息表示之间学习门控。

    **参数**

    :param kwargs: 转给 :class:`~hscredit.core.models.graph.BaseGraphModel` 的构造参数，包括 task、hidden_dim、num_layers、loss 和 operator_kwargs。

    **属性**

    :ivar embedding_dim_: 编码器输出宽度。
    :ivar classes_: 概率列对应的整数类别。

    **输出结果**

    构造返回 GraphTransformer 估计器。fit 返回已训练的当前实例，predict_proba 返回 (目标数, 类别数) 的 NumPy 数组。

    **参考引用**

    `PyG TransformerConv 算子及论文 <https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.nn.conv.TransformerConv.html>`_。

    **参考样例**

    >>> import numpy as np
    >>> from hscredit import GraphData
    >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
    >>> from hscredit import GraphTransformer
    >>> model = GraphTransformer(hidden_dim=8, num_layers=1, max_epochs=1, validation_fraction=0, heads=2, operator_kwargs={"beta": True})
    >>> probabilities = model.fit(graph).predict_proba(graph)
    >>> probabilities.shape
    (4, 2)
    """

    def __init__(self, **kwargs):
        kwargs.pop("architecture", None)
        super().__init__(architecture="transformer", **kwargs)


class GPS(BaseGraphModel):
    """结合局部 GraphSAGE 消息传递与图内全局注意力。 hidden_dim 须能被 heads 整除。整图任务用 batch 标记全局注意力的边界。位置或结构编码可事先拼入 x。

    **参数**

    :param kwargs: 转给 :class:`~hscredit.core.models.graph.BaseGraphModel` 的构造参数，包括 task、hidden_dim、num_layers、loss 和 operator_kwargs。

    **属性**

    :ivar embedding_dim_: 编码器输出宽度。
    :ivar classes_: 概率列对应的整数类别。

    **输出结果**

    构造返回 GPS 估计器。fit 返回已训练的当前实例，predict_proba 返回 (目标数, 类别数) 的 NumPy 数组。

    **参考引用**

    `PyG GPSConv 算子及论文 <https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.nn.conv.GPSConv.html>`_。

    **参考样例**

    >>> import numpy as np
    >>> from hscredit import GraphData
    >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
    >>> from hscredit import GPS
    >>> model = GPS(hidden_dim=8, num_layers=1, max_epochs=1, validation_fraction=0, heads=2)
    >>> probabilities = model.fit(graph).predict_proba(graph)
    >>> probabilities.shape
    (4, 2)
    """

    def __init__(self, **kwargs):
        kwargs.pop("architecture", None)
        super().__init__(architecture="gps", **kwargs)


class PNA(BaseGraphModel):
    """按多种统计量聚合邻居，并用训练图的入度直方图缩放消息。 operator_kwargs 接收 aggregators 和 scalers 等 PNAConv 参数。

    **参数**

    :param kwargs: 转给 :class:`~hscredit.core.models.graph.BaseGraphModel` 的构造参数，包括 task、hidden_dim、num_layers、loss 和 operator_kwargs。

    **属性**

    :ivar embedding_dim_: 编码器输出宽度。
    :ivar classes_: 概率列对应的整数类别。

    **输出结果**

    构造返回 PNA 估计器。fit 返回已训练的当前实例，predict_proba 返回 (目标数, 类别数) 的 NumPy 数组。

    **参考引用**

    `PyG PNAConv 算子及论文 <https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.nn.conv.PNAConv.html>`_。

    **参考样例**

    >>> import numpy as np
    >>> from hscredit import GraphData
    >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
    >>> from hscredit import PNA
    >>> model = PNA(hidden_dim=8, num_layers=1, max_epochs=1, validation_fraction=0, operator_kwargs={"aggregators": ["mean", "max"]})
    >>> probabilities = model.fit(graph).predict_proba(graph)
    >>> probabilities.shape
    (4, 2)
    """

    def __init__(self, **kwargs):
        kwargs.pop("architecture", None)
        super().__init__(architecture="pna", **kwargs)


class GINE(BaseGraphModel):
    """将消息边的特征纳入 GIN 的邻域聚合。 edge_attr 与消息边按行对齐，默认从其最后一维推断 edge_dim。

    **参数**

    :param kwargs: 转给 :class:`~hscredit.core.models.graph.BaseGraphModel` 的构造参数，包括 task、hidden_dim、num_layers、loss 和 operator_kwargs。

    **属性**

    :ivar embedding_dim_: 编码器输出宽度。
    :ivar classes_: 概率列对应的整数类别。

    **输出结果**

    构造返回 GINE 估计器。fit 返回已训练的当前实例，predict_proba 返回 (目标数, 类别数) 的 NumPy 数组。

    **参考引用**

    `PyG GINEConv 算子及论文 <https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.nn.conv.GINEConv.html>`_。

    **参考样例**

    >>> import numpy as np
    >>> from hscredit import GraphData
    >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
    >>> graph.edge_attr = np.ones((graph.num_edges, 2), dtype="float32")
    >>> from hscredit import GINE
    >>> model = GINE(hidden_dim=8, num_layers=1, max_epochs=1, validation_fraction=0)
    >>> probabilities = model.fit(graph).predict_proba(graph)
    >>> probabilities.shape
    (4, 2)
    """

    def __init__(self, **kwargs):
        kwargs.pop("architecture", None)
        super().__init__(architecture="gine", **kwargs)


class GravNet(BaseGraphModel):
    """将节点投影到可学习空间，在近邻上聚合特征。 operator_kwargs 的 k 指定近邻数。整图任务按 batch 建立邻域。PyG 2.7 安装与 Torch 匹配的 torch-cluster。

    **参数**

    :param kwargs: 转给 :class:`~hscredit.core.models.graph.BaseGraphModel` 的构造参数，包括 task、hidden_dim、num_layers、loss 和 operator_kwargs。

    **属性**

    :ivar embedding_dim_: 编码器输出宽度。
    :ivar classes_: 概率列对应的整数类别。

    **输出结果**

    构造返回 GravNet 估计器。fit 返回已训练的当前实例，predict_proba 返回 (目标数, 类别数) 的 NumPy 数组。

    **参考引用**

    `PyG GravNetConv 算子及论文 <https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.nn.conv.GravNetConv.html>`_。

    **参考样例**

    >>> import numpy as np
    >>> from hscredit import GraphData
    >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
    >>> from hscredit import GravNet
    >>> model = GravNet(hidden_dim=8, num_layers=1, max_epochs=1, validation_fraction=0, operator_kwargs={"k": 2})
    >>> probabilities = model.fit(graph).predict_proba(graph)
    >>> probabilities.shape
    (4, 2)
    """

    def __init__(self, **kwargs):
        kwargs.pop("architecture", None)
        super().__init__(architecture="gravnet", **kwargs)


class SGC(BaseGraphModel):
    """执行 K 步归一化图传播并线性投影。 K 通过 operator_kwargs 传入，默认每一层传播两步。

    **参数**

    :param kwargs: 转给 :class:`~hscredit.core.models.graph.BaseGraphModel` 的构造参数，包括 task、hidden_dim、num_layers、loss 和 operator_kwargs。

    **属性**

    :ivar embedding_dim_: 编码器输出宽度。
    :ivar classes_: 概率列对应的整数类别。

    **输出结果**

    构造返回 SGC 估计器。fit 返回已训练的当前实例，predict_proba 返回 (目标数, 类别数) 的 NumPy 数组。

    **参考引用**

    `PyG SGConv 算子及论文 <https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.nn.conv.SGConv.html>`_。

    **参考样例**

    >>> import numpy as np
    >>> from hscredit import GraphData
    >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
    >>> from hscredit import SGC
    >>> model = SGC(hidden_dim=8, num_layers=1, max_epochs=1, validation_fraction=0, operator_kwargs={"K": 1})
    >>> probabilities = model.fit(graph).predict_proba(graph)
    >>> probabilities.shape
    (4, 2)
    """

    def __init__(self, **kwargs):
        kwargs.pop("architecture", None)
        super().__init__(architecture="sgc", **kwargs)


class SGFormer(BaseGraphModel):
    """用 PyG SGFormer 融合全局注意力和局部图卷积分支。 num_layers 指定封装堆叠的模块数；模块内深度由 trans_num_layers 和 gnn_num_layers 控制。

    **参数**

    :param kwargs: 转给 :class:`~hscredit.core.models.graph.BaseGraphModel` 的构造参数，包括 task、hidden_dim、num_layers、loss 和 operator_kwargs。

    **属性**

    :ivar embedding_dim_: 编码器输出宽度。
    :ivar classes_: 概率列对应的整数类别。

    **输出结果**

    构造返回 SGFormer 估计器。fit 返回已训练的当前实例，predict_proba 返回 (目标数, 类别数) 的 NumPy 数组。

    **参考引用**

    `PyG models.SGFormer 算子及论文 <https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.nn.models.SGFormer.html>`_。

    **参考样例**

    >>> import numpy as np
    >>> from hscredit import GraphData
    >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
    >>> from hscredit import SGFormer
    >>> model = SGFormer(hidden_dim=8, num_layers=1, max_epochs=1, validation_fraction=0, operator_kwargs={"trans_num_layers": 1, "gnn_num_layers": 1})
    >>> probabilities = model.fit(graph).predict_proba(graph)
    >>> probabilities.shape
    (4, 2)
    """

    def __init__(self, **kwargs):
        kwargs.pop("architecture", None)
        super().__init__(architecture="sgformer", **kwargs)


class Polynormer(BaseGraphModel):
    """用局部多项式表示进行编码，可启用图内的线性全局注意力。 operator_kwargs 接收 local_layers、global_layers、beta 及 global_attention。PyG 2.7 的局部分支默认启用。

    **参数**

    :param kwargs: 转给 :class:`~hscredit.core.models.graph.BaseGraphModel` 的构造参数，包括 task、hidden_dim、num_layers、loss 和 operator_kwargs。

    **属性**

    :ivar embedding_dim_: 编码器输出宽度。
    :ivar classes_: 概率列对应的整数类别。

    **输出结果**

    构造返回 Polynormer 估计器。fit 返回已训练的当前实例，predict_proba 返回 (目标数, 类别数) 的 NumPy 数组。

    **参考引用**

    `PyG models.Polynormer 算子及论文 <https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.nn.models.Polynormer.html>`_。

    **参考样例**

    >>> import numpy as np
    >>> from hscredit import GraphData
    >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
    >>> from hscredit import Polynormer
    >>> model = Polynormer(hidden_dim=8, num_layers=1, max_epochs=1, validation_fraction=0, operator_kwargs={"local_layers": 2, "global_layers": 1, "global_attention": True})
    >>> probabilities = model.fit(graph).predict_proba(graph)
    >>> probabilities.shape
    (4, 2)
    """

    def __init__(self, **kwargs):
        kwargs.pop("architecture", None)
        super().__init__(architecture="polynormer", **kwargs)


class DUALFormer(BaseGraphModel):
    """在每个图内对特征通道计算全局注意力，再沿原图做局部传播。多个图可共用一个批次。

    **参数**

    :param kwargs: 继承 BaseGraphModel。num_layers 指注意力层数，heads 指独立头数。
        operator_kwargs 的 alpha 为注意力残差混合比例，local_steps 为传播步数，
        propagation 可选 sgc、gcn 或 appnp，teleport 为 APPNP 的回跳概率。

    **属性**

    :ivar embedding_dim_: 每个节点的表示宽度，等于 hidden_dim。

    **输出结果**

    predict_proba 返回每个监督目标的类别概率。全局注意力按图分组，其内存取决于通道宽度。

    **参考引用**

    Zhuo 等，`DUALFormer (ICLR 2025) <https://openreview.net/forum?id=4v4RcAODj9>`_；
    `DUALFormer 作者实现 <https://github.com/JiamingZhuo/DUALFormer>`_。

    **参考样例**

    >>> import numpy as np
    >>> from hscredit import DUALFormer, GraphData
    >>> g = GraphData(np.eye(4), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
    >>> model = DUALFormer(hidden_dim=8, heads=2, max_epochs=1, loss="brier_loss")
    >>> model.fit(g).predict_proba(g).shape
    (4, 2)
    """

    def __init__(self, **kwargs):
        kwargs.pop("architecture", None)
        kwargs.setdefault("normalization", "layer")
        super().__init__(architecture="dualformer", **kwargs)


class KAAGAT(BaseGraphModel):
    """KAA-GAT 在每个注意力头内学习端点特征的 B 样条打分，再按入边归一化并聚合邻居。

    **参数**

    :param kwargs: 继承 BaseGraphModel。heads 指独立 KAN 的数量；
        operator_kwargs 可设置 grid_size、spline_order 和 kan_layers，默认分别为 1、1 和 2。
        此编码器使用节点特征。边分类头还可接收与消息边逐行对应的边属性。

    **属性**

    :ivar embedding_dim_: 输出节点表示的宽度。

    **输出结果**

    predict_proba 为节点、候选边、子图或整图输出一行类别概率。

    **参考引用**

    Fang 等，`KAA (ICLR 2025) <https://arxiv.org/abs/2501.13456>`_；
    `KAA 作者实现 <https://github.com/LuckyTiger123/KAA>`_。

    **参考样例**

    >>> import numpy as np
    >>> from hscredit import GraphData, KAAGAT
    >>> g = GraphData(np.eye(3), [[0, 1], [1, 2]], edge_y=[0, 1])
    >>> model = KAAGAT(task="edge", hidden_dim=4, max_epochs=1, gradient_clip_norm=1.0)
    >>> model.fit(g).predict_proba(g).shape
    (2, 2)
    """

    def __init__(self, **kwargs):
        kwargs.pop("architecture", None)
        super().__init__(architecture="kaa_gat", **kwargs)


class RelGNN(BaseGraphModel):
    """关系型异构图的复合消息传递。将实体到记录的聚合和记录到实体的注意力合并为一层。

    **参数**

    :param kwargs: 继承 BaseGraphModel。operator_kwargs 的 foreign_keys 是一组从记录到实体的
        (源类型, 外键, 目的类型)。自动识别 f2p 开头的关系。反向边优先匹配 rev_ 加外键名。
        同一记录类型的多个外键形成有向两跳路径。普通关系使用单跳注意力。
        aggr 可取 sum 或 mean，控制路径内及多路径的聚合。

    **属性**

    :ivar target_type_: 已学习的目标节点类型，预测无标签新图时沿用。
    :ivar embedding_dim_: 各类型节点的输出宽度。

    **输出结果**

    predict_proba 按目标节点、候选边、子图或整图返回类别概率。

    **参考引用**

    Chen 等，`RelGNN (ICML 2025) <https://proceedings.mlr.press/v267/chen25ad.html>`_；
    `RelGNN 作者实现 <https://github.com/snap-stanford/RelGNN>`_。

    **参考样例**

    >>> import numpy as np
    >>> from hscredit import HeteroGraphData, RelGNN
    >>> g = HeteroGraphData({"人": np.eye(3), "账户": np.eye(2)},
    ...     {("人", "拥有", "账户"): [[0, 1], [0, 1]], ("账户", "属于", "人"): [[0, 1], [0, 1]]},
    ...     y_dict={"人": [0, 1, 0]})
    >>> RelGNN(hidden_dim=4, max_epochs=1).fit(g).predict_proba(g).shape
    (3, 2)
    """

    def __init__(self, **kwargs):
        kwargs.pop("architecture", None)
        kwargs.setdefault("graph_type", "heterogeneous")
        kwargs.setdefault("normalization", "layer")
        super().__init__(architecture="relgnn", **kwargs)


class WLKS(BaseGraphModel):
    """用 WLKS-{0,D} 提取结构特征，以 PyTorch 分类头学习子图类别。

    **参数**

    :param kwargs: 继承 BaseGraphModel。task 默认为 subgraph，也可选 graph。
        num_layers 为 1-WL 颜色细化次数，hidden_dim 为分类表示的宽度。operator_kwargs 的
        mixing 是全图直方图的核权重，默认 0.5；normalize=True 分别对局部和全图直方图做 L2 归一化。
        输入拓扑按简单无向图处理，各节点从同一种颜色开始。特征仅由拓扑与子图成员关系决定。

    **属性**

    :ivar embedding_dim_: 可训练分类头的表示宽度。

    **输出结果**

    每个子图或整图对应一行概率。训练图中出现的颜色构成固定词表，新图独立转换。

    **参考引用**

    Kim 与 Oh，`Generalizing Weisfeiler-Lehman Kernels to Subgraphs (ICLR 2025)
    <https://arxiv.org/abs/2412.02181>`_。本实现使用论文的局部和全图直方图显式特征，
    通过稀疏投影和 hscredit 的分类损失训练。`作者的核分类器 <https://dongkwan-kim.github.io/WLKS/>`_。

    **参考样例**

    >>> from hscredit import GraphData, WLKS
    >>> import numpy as np
    >>> g = GraphData(np.ones((3, 1)), [[0, 1], [1, 2]],
    ...               subgraph_index=[[0, 1, 1, 2], [0, 0, 1, 1]], y=[0, 1])
    >>> WLKS(max_epochs=1, loss="brier_loss").fit(g).predict_proba(g).shape
    (2, 2)
    """

    def __init__(self, **kwargs):
        kwargs.pop("architecture", None)
        kwargs.setdefault("task", "subgraph")
        super().__init__(architecture="wlks", **kwargs)


GraphSage = GraphSAGE
GraphGPS = GPS


__all__ = [
    "BaseGraphModel",
    "GraphModel",
    "PyGGraphModel",
    "GCN",
    "GraphSAGE",
    "GraphSage",
    "GAT",
    "GATv2",
    "GraphTransformer",
    "GPS",
    "GraphGPS",
    "GIN",
    "GINE",
    "PNA",
    "GravNet",
    "SGC",
    "SGFormer",
    "DUALFormer",
    "KAAGAT",
    "WLKS",
    "Polynormer",
    "RelGNN",
    "HGT",
    "HAN",
]
