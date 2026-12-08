"""基于 PyTorch Geometric 的同构与异构消息传递编码器。"""

from ...._compat import prepare_dependency
from ....exceptions import DependencyError, ValidationError


def _require_pyg():
    try:
        import torch
        from torch import nn
        import torch_geometric.nn as pyg_nn
    except ImportError as exc:
        raise DependencyError('图模型需要 PyTorch Geometric，请安装 pip install "hscredit[graph]"') from exc
    prepare_dependency("torch_geometric")
    return torch, nn, pyg_nn


def _operator(pyg_nn, name):
    operator = getattr(pyg_nn, name, None)
    if operator is None:
        models = getattr(pyg_nn, "models", None)
        operator = getattr(models, name, None) if models is not None else None
    if operator is None:
        raise DependencyError(f"当前 PyG 版本未提供 {name}，请升级 torch-geometric")
    return operator


def build_homogeneous_encoder(
    architecture,
    input_dim,
    hidden_dim,
    num_layers,
    dropout,
    heads=1,
    operator_kwargs=None,
    degree_histogram=None,
    residual=False,
    normalization="none",
    input_dropout=0.0,
):
    """构造全批同构图编码器，将节点矩阵映射为分类头使用的表示。

    **参数**

    :param architecture: 编码器名称，如 graphsage、gine 或 gps。
    :param input_dim: 每个节点的输入特征数。
    :param hidden_dim: 节点表示的输出宽度。
    :param num_layers: 堆叠的外层数。
    :param dropout: 层间及相应注意力算子的丢弃概率。
    :param heads: 并行注意力头数。
    :param operator_kwargs: 算子专有配置，如 GPS 的 attn_type。
    :param degree_histogram: PNA 使用训练图入度的频数直方图。
    :param residual: 是否叠加形状相同的层输入与输出。
    :param normalization: none、layer 或 batch。
    :param input_dropout: 对输入施加的 dropout 概率。

    **输出结果**

    :return: torch.nn.Module，接收 x、edge_index 以及可选 edge_attr、batch，输出 (N, hidden_dim) 张量。

    **参考引用**

    `PyG 图算子 <https://pytorch-geometric.readthedocs.io/en/2.7.0/modules/nn.html>`_。

    **参考样例**

    >>> import torch
    >>> from hscredit.core.models.graph._layers import build_homogeneous_encoder
    >>> encoder = build_homogeneous_encoder("graphsage", 3, 8, 1, 0)
    >>> tuple(encoder(torch.eye(3), torch.tensor([[0, 1], [1, 2]])).shape)
    (3, 8)
    """
    torch, nn, pyg_nn = _require_pyg()
    if num_layers < 1:
        raise ValidationError("num_layers 必须为正整数")
    if hidden_dim < 1:
        raise ValidationError("hidden_dim 必须为正整数")
    if isinstance(heads, bool) or not isinstance(heads, int) or heads < 1:
        raise ValidationError("heads 必须为正整数")
    architecture = architecture.lower()
    supported = {"gcn", "graphsage", "gat", "gatv2", "gin", "gine", "transformer", "gps", "pna", "gravnet", "sgc", "sgformer", "polynormer", "dualformer", "kaa_gat"}
    if architecture not in supported:
        raise ValidationError(f"同构图 architecture 必须为 {sorted(supported)}")
    if architecture in {"gat", "gatv2", "transformer"} and hidden_dim < heads:
        raise ValidationError("注意力模型的 hidden_dim 必须不小于 heads")
    if architecture in {"gps", "sgformer", "polynormer"} and hidden_dim % heads != 0:
        raise ValidationError(f"{architecture} 的 hidden_dim 必须能被 heads 整除")
    options = dict(operator_kwargs or {})
    if architecture == "dualformer":
        from ._attention import DualEncoder

        return DualEncoder(input_dim, hidden_dim, num_layers, heads, dropout, input_dropout, normalization, residual, **options)
    if architecture == "gravnet" and int(options.get("k", 8)) < 1:
        raise ValidationError("operator_kwargs['k'] 必须为正整数")
    edge_dim = int(options.pop("edge_dim", 1))
    if edge_dim < 1:
        raise ValidationError("operator_kwargs['edge_dim'] 必须为正整数")
    from ._encoders import _HomogeneousEncoder

    return _HomogeneousEncoder(
        architecture=architecture,
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        heads=heads,
        options=options,
        edge_dim=edge_dim,
        degree_histogram=degree_histogram,
        residual=residual,
        normalization=normalization,
        input_dropout=input_dropout,
    )


def build_heterogeneous_encoder(node_dims, node_types, edge_types, hidden_dim, num_layers, dropout, heads=1, architecture="hgt", operator_kwargs=None, residual=False, normalization="none", input_dropout=0.0):
    """为各类节点投影不同宽度的特征，按规范关系执行异构注意力。

    **参数**

    :param node_dims: 节点类型与特征宽度的映射。
    :param node_types: 节点类型名称序列。
    :param edge_types: 源类型、关系、目的类型构成的三元组序列。
    :param hidden_dim: 各类型共享的表示宽度。
    :param num_layers: 外层异构卷积层数量。
    :param dropout: 层间 dropout 概率。
    :param heads: 整除 hidden_dim 的注意力头数。
    :param architecture: hgt、han 或 relgnn。
    :param operator_kwargs: 对应 PyG 算子的额外选项。
    :param residual: 是否加上上一层同类节点的表示。
    :param normalization: none、layer 或 batch。
    :param input_dropout: 各类型节点投影的 dropout 概率。

    **输出结果**

    :return: torch.nn.Module，输入 x_dict 和 edge_index_dict，输出各类型对应的 (节点数, hidden_dim) 张量字典。

    **参考引用**

    `PyG 异构图教程 <https://pytorch-geometric.readthedocs.io/en/2.7.0/tutorial/heterogeneous.html>`_。

    **参考样例**

    >>> import torch
    >>> from hscredit.core.models.graph._layers import build_heterogeneous_encoder
    >>> key = ("客户", "关联", "客户")
    >>> encoder = build_heterogeneous_encoder({"客户": 3}, ["客户"], [key], 8, 1, 0)
    >>> z = encoder({"客户": torch.eye(3)}, {key: torch.tensor([[0, 1], [1, 2]])})
    >>> tuple(z["客户"].shape)
    (3, 8)
    """
    torch, nn, pyg_nn = _require_pyg()
    if num_layers < 1:
        raise ValidationError("num_layers 必须为正整数")
    if hidden_dim < 1:
        raise ValidationError("hidden_dim 必须为正整数")
    if isinstance(heads, bool) or not isinstance(heads, int) or heads < 1:
        raise ValidationError("heads 必须为正整数")
    architecture = architecture.lower()
    if architecture not in {"hgt", "han", "relgnn"}:
        raise ValidationError("异构图 architecture 可选 hgt、han 或 relgnn")
    if architecture in {"hgt", "han"} and hidden_dim % heads != 0:
        raise ValidationError(f"{architecture.upper()} 的 hidden_dim 必须能被 heads 整除")
    node_types = tuple(node_types)
    options = dict(operator_kwargs or {})
    from ._encoders import _HeterogeneousEncoder

    return _HeterogeneousEncoder(
        node_dims=node_dims,
        node_types=node_types,
        edge_types=edge_types,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        heads=heads,
        architecture=architecture,
        options=options,
        residual=residual,
        normalization=normalization,
        input_dropout=input_dropout,
    )


__all__ = ["build_homogeneous_encoder", "build_heterogeneous_encoder"]
