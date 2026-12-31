"""可序列化的顶层 PyG 同构与异构图编码器模块（按需懒加载）。"""

import torch
from torch import nn
import torch_geometric.nn as pyg_nn

from ...._compat import prepare_dependency
from ....exceptions import DependencyError, ValidationError

prepare_dependency("torch_geometric")


def _operator(name):
    operator = getattr(pyg_nn, name, None)
    if operator is None:
        models = getattr(pyg_nn, "models", None)
        operator = getattr(models, name, None) if models is not None else None
    if operator is None:
        raise DependencyError(f"当前 PyG 版本未提供 {name}，请升级 torch-geometric")
    return operator


class _HomogeneousEncoder(nn.Module):
    """可被 pickle / joblib 直接序列化的同构消息传递编码器。"""

    def __init__(
        self,
        architecture,
        input_dim,
        hidden_dim,
        num_layers,
        dropout,
        heads,
        options,
        edge_dim,
        degree_histogram,
        residual,
        normalization,
        input_dropout,
    ):
        super().__init__()
        self.architecture = architecture
        self.edge_dim = edge_dim
        self.residual = residual
        self._gravnet_k = int(options.get("k", 8)) if architecture == "gravnet" else None
        dimensions = [input_dim] + [hidden_dim] * num_layers
        layers = []
        for index in range(num_layers):
            in_dim, out_dim = dimensions[index], dimensions[index + 1]
            if architecture == "gcn":
                layer = _operator("GCNConv")(in_dim, out_dim, **options)
            elif architecture == "graphsage":
                layer = _operator("SAGEConv")(in_dim, out_dim, **options)
            elif architecture == "gat":
                layer = _operator("GATConv")(in_dim, out_dim, heads=heads, concat=False, dropout=dropout, **options)
            elif architecture == "kaa_gat":
                from ._attention import KAAConv

                layer = KAAConv(in_dim, out_dim, heads, dropout, **options)
            elif architecture == "gatv2":
                layer = _operator("GATv2Conv")(in_dim, out_dim, heads=heads, concat=False, dropout=dropout, **options)
            elif architecture == "gin":
                layer = _operator("GINConv")(
                    nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Linear(out_dim, out_dim)),
                    **options,
                )
            elif architecture == "gine":
                layer = _operator("GINEConv")(
                    nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Linear(out_dim, out_dim)),
                    edge_dim=edge_dim,
                    **options,
                )
            elif architecture == "transformer":
                layer = _operator("TransformerConv")(in_dim, out_dim, heads=heads, concat=False, dropout=dropout, **options)
            elif architecture == "gps":
                local = _operator("SAGEConv")(out_dim, out_dim)
                layer = _operator("GPSConv")(out_dim, local, heads=heads, dropout=dropout, **options)
            elif architecture == "pna":
                layer_options = dict(options)
                aggregators = layer_options.pop("aggregators", ["mean", "min", "max", "std"])
                scalers = layer_options.pop("scalers", ["identity", "amplification", "attenuation"])
                if degree_histogram is None:
                    raise ValidationError("PNA 需要 degree_histogram，模型会在 fit 时自动计算")
                layer = _operator("PNAConv")(
                    in_dim,
                    out_dim,
                    aggregators=aggregators,
                    scalers=scalers,
                    deg=degree_histogram,
                    **layer_options,
                )
            elif architecture == "gravnet":
                try:
                    layer = _operator("GravNetConv")(
                        in_dim,
                        out_dim,
                        space_dimensions=int(options.get("space_dimensions", min(8, out_dim))),
                        propagate_dimensions=int(options.get("propagate_dimensions", out_dim)),
                        k=self._gravnet_k,
                    )
                except ImportError as exc:
                    raise DependencyError("GravNet 需要安装与当前 PyTorch 匹配的 torch-cluster") from exc
            elif architecture == "sgc":
                layer = _operator("SGConv")(in_dim, out_dim, K=int(options.get("K", 2)), cached=False)
            elif architecture == "sgformer":
                layer = _operator("SGFormer")(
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
                layer = _operator("Polynormer")(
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
        architecture = self.architecture
        x = self.input_dropout(self.input_projection(x))
        for index, layer in enumerate(self.layers):
            previous = x
            if architecture == "gcn" and hasattr(self, "temporal_features"):
                x = layer(x, edge_index, edge_weight=edge_attr.reshape(-1))
            elif architecture == "gine":
                if edge_attr is None:
                    edge_attr = torch.zeros((edge_index.shape[1], self.edge_dim), dtype=x.dtype, device=x.device)
                x = layer(x, edge_index, edge_attr)
            elif architecture == "gravnet":
                min_nodes = int(torch.bincount(batch)[batch].min().item()) if batch is not None and x.size(0) else int(x.size(0))
                configured_k = getattr(layer, "k", self._gravnet_k or 8)
                effective_k = min(int(self._gravnet_k or configured_k), max(1, min_nodes - 1))
                try:
                    layer.k = effective_k
                    x = layer(x, batch=batch)
                except ImportError as exc:
                    raise DependencyError("GravNet 需要安装与当前 PyTorch 匹配的 torch-cluster") from exc
                finally:
                    layer.k = configured_k
            elif architecture == "gps":
                x = layer(x, edge_index, batch=batch)
            elif architecture in {"sgformer", "polynormer"}:
                if batch is None:
                    batch = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
                x = layer(x, edge_index, batch)
            else:
                x = layer(x, edge_index)
            x = self.norms[index](x)
            if self.residual and x.shape == previous.shape:
                x = x + previous
            if index + 1 < len(self.layers):
                x = torch.relu(x)
                x = self.dropout(x)
        return x


class _HeterogeneousEncoder(nn.Module):
    """可被 pickle / joblib 直接序列化的异构消息传递编码器。"""

    def __init__(
        self,
        node_dims,
        node_types,
        edge_types,
        hidden_dim,
        num_layers,
        dropout,
        heads,
        architecture,
        options,
        residual,
        normalization,
        input_dropout,
    ):
        super().__init__()
        self.node_types = tuple(node_types)
        self.architecture = architecture
        self.residual = residual
        metadata = (list(self.node_types), list(edge_types))
        self.input_projection = nn.ModuleDict({name: nn.Linear(node_dims[name], hidden_dim) for name in self.node_types})
        if architecture == "relgnn":
            from ._relgnn import RelationalLayer

            self.layers = nn.ModuleList(RelationalLayer(edge_types, hidden_dim, heads, **options) for _ in range(num_layers))
        else:
            conv = _operator("HGTConv" if architecture == "hgt" else "HANConv")
            self.layers = nn.ModuleList(conv(hidden_dim, hidden_dim, metadata, heads=heads, **options) for _ in range(num_layers))
        self.dropout = nn.Dropout(dropout)
        self.input_dropout = nn.Dropout(input_dropout)
        if normalization == "batch":
            self.norms = nn.ModuleDict({name: nn.BatchNorm1d(hidden_dim) for name in self.node_types})
        elif normalization == "layer":
            self.norms = nn.ModuleDict({name: nn.LayerNorm(hidden_dim) for name in self.node_types})
        else:
            self.norms = nn.ModuleDict({name: nn.Identity() for name in self.node_types})

    def forward(self, x_dict, edge_index_dict, edge_attr_dict=None):
        x_dict = {name: self.input_dropout(self.input_projection[name](x_dict[name])) for name in self.node_types}
        for index, layer in enumerate(self.layers):
            previous = x_dict
            updated = layer(x_dict, edge_index_dict)
            x_dict = {name: self.norms[name](updated[name]) if updated.get(name) is not None else previous[name] for name in self.node_types}
            if self.residual:
                x_dict = {name: value + previous[name] for name, value in x_dict.items()}
            if self.architecture == "relgnn" or index + 1 < len(self.layers):
                x_dict = {name: self.dropout(torch.relu(value)) for name, value in x_dict.items()}
        return x_dict


__all__ = ["_HomogeneousEncoder", "_HeterogeneousEncoder"]
