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
    if architecture in {"gat", "gatv2", "transformer", "gps", "sgformer", "polynormer"} and hidden_dim < heads:
        raise ValidationError("注意力模型的 hidden_dim 必须不小于 heads")
    options = dict(operator_kwargs or {})
    if architecture == "dualformer":
        from ._attention import DualEncoder

        return DualEncoder(input_dim, hidden_dim, num_layers, heads, dropout, input_dropout, normalization, residual, **options)
    edge_dim = int(options.pop("edge_dim", 1))
    if edge_dim < 1:
        raise ValidationError("operator_kwargs['edge_dim'] 必须为正整数")

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            dimensions = [input_dim] + [hidden_dim] * num_layers
            layers = []
            for index in range(num_layers):
                in_dim, out_dim = dimensions[index], dimensions[index + 1]
                if architecture == "gcn":
                    layer = _operator(pyg_nn, "GCNConv")(in_dim, out_dim, **options)
                elif architecture == "graphsage":
                    layer = _operator(pyg_nn, "SAGEConv")(in_dim, out_dim, **options)
                elif architecture == "gat":
                    layer = _operator(pyg_nn, "GATConv")(in_dim, out_dim, heads=heads, concat=False, dropout=dropout, **options)
                elif architecture == "kaa_gat":
                    from ._attention import KAAConv

                    layer = KAAConv(in_dim, out_dim, heads, dropout, **options)
                elif architecture == "gatv2":
                    layer = _operator(pyg_nn, "GATv2Conv")(in_dim, out_dim, heads=heads, concat=False, dropout=dropout, **options)
                elif architecture == "gin":
                    layer = _operator(pyg_nn, "GINConv")(nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Linear(out_dim, out_dim)), **options)
                elif architecture == "gine":
                    layer = _operator(pyg_nn, "GINEConv")(
                        nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Linear(out_dim, out_dim)),
                        edge_dim=edge_dim,
                        **options,
                    )
                elif architecture == "transformer":
                    layer = _operator(pyg_nn, "TransformerConv")(in_dim, out_dim, heads=heads, concat=False, dropout=dropout, **options)
                elif architecture == "gps":
                    local = _operator(pyg_nn, "SAGEConv")(out_dim, out_dim)
                    layer = _operator(pyg_nn, "GPSConv")(out_dim, local, heads=heads, dropout=dropout, **options)
                elif architecture == "pna":
                    layer_options = dict(options)
                    aggregators = layer_options.pop("aggregators", ["mean", "min", "max", "std"])
                    scalers = layer_options.pop("scalers", ["identity", "amplification", "attenuation"])
                    if degree_histogram is None:
                        raise ValidationError("PNA 需要 degree_histogram，模型会在 fit 时自动计算")
                    layer = _operator(pyg_nn, "PNAConv")(
                        in_dim,
                        out_dim,
                        aggregators=aggregators,
                        scalers=scalers,
                        deg=degree_histogram,
                        **layer_options,
                    )
                elif architecture == "gravnet":
                    layer = _operator(pyg_nn, "GravNetConv")(
                        in_dim,
                        out_dim,
                        space_dimensions=int(options.get("space_dimensions", min(8, out_dim))),
                        propagate_dimensions=int(options.get("propagate_dimensions", out_dim)),
                        k=int(options.get("k", 8)),
                    )
                elif architecture == "sgc":
                    layer = _operator(pyg_nn, "SGConv")(in_dim, out_dim, K=int(options.get("K", 2)), cached=False)
                elif architecture == "sgformer":
                    layer = _operator(pyg_nn, "SGFormer")(
                        in_dim,
                        out_dim,
                        out_dim,
                        trans_num_layers=int(options.get("trans_num_layers", 2)),
                        trans_num_heads=heads,
                        trans_dropout=dropout,
                        gnn_num_layers=int(options.get("gnn_num_layers", 3)),
                        gnn_dropout=dropout,
                        graph_weight=float(options.get("graph_weight", 0.5)),
                    )
                else:
                    layer = _operator(pyg_nn, "Polynormer")(
                        in_dim,
                        out_dim,
                        out_dim,
                        local_layers=int(options.get("local_layers", 3)),
                        global_layers=int(options.get("global_layers", 1)),
                        in_dropout=dropout,
                        dropout=dropout,
                        global_dropout=dropout,
                        heads=heads,
                        beta=float(options.get("beta", 0.9)),
                    )
                    # PyG 2.7 默认仅启用局部分支，作者的全局阶段由此开关控制。
                    if options.get("global_attention", False):
                        if not hasattr(layer, "_global"):
                            raise DependencyError("当前 Polynormer 实现缺少全局阶段开关")
                        layer._global = True
                layers.append(layer)
            self.layers = nn.ModuleList(layers)
            self.input_projection = nn.Linear(input_dim, hidden_dim) if architecture == "gps" and input_dim != hidden_dim else nn.Identity()
            if normalization == "batch":
                self.norms = nn.ModuleList(nn.BatchNorm1d(hidden_dim) for _ in range(num_layers))
            elif normalization == "layer":
                self.norms = nn.ModuleList(nn.LayerNorm(hidden_dim) for _ in range(num_layers))
            else:
                self.norms = nn.ModuleList(nn.Identity() for _ in range(num_layers))
            self.dropout = nn.Dropout(dropout)
            self.input_dropout = nn.Dropout(input_dropout)

        def forward(self, x, edge_index, edge_attr=None, batch=None):
            x = self.input_dropout(self.input_projection(x))
            for index, layer in enumerate(self.layers):
                previous = x
                if architecture == "gine":
                    if edge_attr is None:
                        edge_attr = torch.zeros((edge_index.shape[1], edge_dim), dtype=x.dtype, device=x.device)
                    x = layer(x, edge_index, edge_attr)
                elif architecture == "gravnet":
                    x = layer(x, batch=batch)
                elif architecture == "gps":
                    x = layer(x, edge_index, batch=batch)
                elif architecture in {"sgformer", "polynormer"}:
                    if batch is None:
                        batch = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
                    x = layer(x, edge_index, batch)
                else:
                    x = layer(x, edge_index)
                x = self.norms[index](x)
                if residual and x.shape == previous.shape:
                    x = x + previous
                if index + 1 < len(self.layers):
                    x = torch.relu(x)
                    x = self.dropout(x)
            return x

    return Encoder()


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
    node_types = tuple(node_types)
    metadata = (list(node_types), list(edge_types))
    options = dict(operator_kwargs or {})

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_projection = nn.ModuleDict({name: nn.Linear(node_dims[name], hidden_dim) for name in node_types})
            if architecture == "relgnn":
                from ._relgnn import RelationalLayer

                self.layers = nn.ModuleList(RelationalLayer(edge_types, hidden_dim, heads, **options) for _ in range(num_layers))
            else:
                conv = _operator(pyg_nn, "HGTConv" if architecture == "hgt" else "HANConv")
                self.layers = nn.ModuleList(conv(hidden_dim, hidden_dim, metadata, heads=heads, **options) for _ in range(num_layers))
            self.dropout = nn.Dropout(dropout)
            self.input_dropout = nn.Dropout(input_dropout)
            if normalization == "batch":
                self.norms = nn.ModuleDict({name: nn.BatchNorm1d(hidden_dim) for name in node_types})
            elif normalization == "layer":
                self.norms = nn.ModuleDict({name: nn.LayerNorm(hidden_dim) for name in node_types})
            else:
                self.norms = nn.ModuleDict({name: nn.Identity() for name in node_types})

        def forward(self, x_dict, edge_index_dict, edge_attr_dict=None):
            x_dict = {name: self.input_dropout(self.input_projection[name](x_dict[name])) for name in node_types}
            for index, layer in enumerate(self.layers):
                previous = x_dict
                updated = layer(x_dict, edge_index_dict)
                x_dict = {name: self.norms[name](updated[name]) if updated.get(name) is not None else previous[name] for name in node_types}
                if residual:
                    x_dict = {name: value + previous[name] for name, value in x_dict.items()}
                if architecture == "relgnn" or index + 1 < len(self.layers):
                    x_dict = {name: self.dropout(torch.relu(value)) for name, value in x_dict.items()}
            return x_dict

    return Encoder()


__all__ = ["build_homogeneous_encoder", "build_heterogeneous_encoder"]
