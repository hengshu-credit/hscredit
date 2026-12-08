"""DUALFormer 的特征通道注意力与 KAA-GAT 的样条打分，只在构造相应编码器时导入。"""

import math
from numbers import Integral

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import APPNP, GCNConv, SimpleConv
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import add_self_loops, remove_self_loops, scatter, softmax

from ...._compat import prepare_dependency
from ....exceptions import ValidationError

prepare_dependency("torch_geometric")


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValidationError(f"{name} 必须为正整数")
    return value


class _DualAttention(nn.Module):
    """对单图的 KᵀV 按输入通道归一化，用 Q 混合通道并平均多个头。"""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * heads * width)

    def forward(self, x):
        n, width = x.shape
        q, k, v = self.qkv(x).reshape(n, 3, self.heads, width).permute(1, 2, 0, 3)
        attention = (k.transpose(-2, -1) @ v / math.sqrt(n)).softmax(dim=-2)
        return (q @ attention).mean(dim=0)


class DualEncoder(nn.Module):
    """先在图内学习特征间注意力，再按图拓扑进行局部传播。"""

    def __init__(self, input_dim, width, num_layers, heads, dropout, input_dropout, normalization, residual, alpha=0.1, local_steps=2, propagation="sgc", teleport=0.1):
        super().__init__()
        if not 0 <= alpha <= 1 or not 0 < teleport <= 1:
            raise ValidationError("alpha 必须在 [0, 1] 内，teleport 必须在 (0, 1] 内")
        self.steps = _positive_int(local_steps, "local_steps")
        self.propagation = propagation
        if propagation == "sgc":
            self.local = SimpleConv(aggr="sum")
        elif propagation == "gcn":
            self.local = nn.ModuleList(GCNConv(width, width) for _ in range(self.steps))
        elif propagation == "appnp":
            self.local = APPNP(self.steps, teleport)
        else:
            raise ValidationError("propagation 必须为 sgc、gcn 或 appnp")
        self.input = nn.Linear(input_dim, width)
        self.attention = nn.ModuleList(_DualAttention(width, heads) for _ in range(num_layers))
        norm = {"none": lambda: nn.Identity(), "layer": lambda: nn.LayerNorm(width), "batch": lambda: nn.BatchNorm1d(width)}
        self.norms = nn.ModuleList(norm[normalization]() for _ in range(num_layers + 1))
        self.dropout = nn.Dropout(dropout)
        self.input_dropout = nn.Dropout(input_dropout)
        self.alpha = alpha
        self.residual = residual

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        x = self.dropout(self.norms[0](self.input(self.input_dropout(x))).relu())
        groups = None if batch is None else [torch.where(batch == group)[0] for group in batch.unique()]
        for layer, norm in zip(self.attention, self.norms[1:]):
            if groups is None:
                message = layer(x)
            else:
                message = torch.empty_like(x)
                for index in groups:
                    message[index] = layer(x[index])
            x = self.dropout(norm(self.alpha * message + (1 - self.alpha) * x).relu())
        previous = x
        if self.propagation == "sgc":
            index, weights = gcn_norm(edge_index, num_nodes=x.size(0), dtype=x.dtype)
            for _ in range(self.steps):
                x = self.local(x, index, edge_weight=weights)
        elif self.propagation == "gcn":
            for conv in self.local:
                x = conv(x, edge_index)
        else:
            x = self.local(x, edge_index)
        return self.dropout(x + previous if self.residual else x)


class _SplineScore(nn.Module):
    """每一输入通道学习 SiLU 基项与均匀网格上的 B 样条，再线性求和。"""

    def __init__(self, inputs, outputs, grid_size, order):
        super().__init__()
        self.grid_size, self.order = grid_size, order
        knots = (torch.arange(-order, grid_size + order + 1) * (2 / grid_size)) - 1
        self.register_buffer("knots", knots)
        self.base = nn.Linear(inputs, outputs, bias=False)
        self.spline = nn.Linear(inputs * (grid_size + order), outputs, bias=False)

    def forward(self, x):
        t = x.unsqueeze(-1)
        knots = self.knots
        basis = ((t >= knots[:-1]) & (t < knots[1:])).to(x.dtype)
        for degree in range(1, self.order + 1):
            gap = 2 * degree / self.grid_size
            left = (t - knots[: -(degree + 1)]) / gap
            right = (knots[degree + 1 :] - t) / gap
            basis = left * basis[..., :-1] + right * basis[..., 1:]
        return self.base(F.silu(x)) + self.spline(basis.flatten(start_dim=1))


class KAAConv(nn.Module):
    """在每个头上使用独立 KAN 为目标端与源端的拼接表示打分。"""

    def __init__(self, inputs, outputs, heads, dropout, grid_size=1, spline_order=1, kan_layers=2):
        super().__init__()
        grid_size = _positive_int(grid_size, "grid_size")
        order = _positive_int(spline_order, "spline_order")
        if _positive_int(kan_layers, "kan_layers") < 2:
            raise ValidationError("kan_layers 含输入及输出，至少为 2")
        sizes = [2 * outputs] + [outputs] * (kan_layers - 2) + [1]
        self.project = nn.Linear(inputs, heads * outputs, bias=False)
        self.scores = nn.ModuleList(nn.Sequential(*(_SplineScore(i, o, grid_size, order) for i, o in zip(sizes, sizes[1:]))) for _ in range(heads))
        self.bias = nn.Parameter(torch.zeros(outputs))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        edge_index, _ = remove_self_loops(edge_index)
        (src, dst), _ = add_self_loops(edge_index, num_nodes=x.size(0))
        z = self.project(x).reshape(x.size(0), len(self.scores), -1)
        pair = torch.cat((z[dst], z[src]), dim=-1)
        scores = torch.cat([kan(pair[:, i]) for i, kan in enumerate(self.scores)], dim=1)
        weights = self.dropout(softmax(scores, dst, num_nodes=x.size(0)))
        messages = (weights.unsqueeze(-1) * z[src]).mean(dim=1)
        return scatter(messages, dst, dim=0, dim_size=x.size(0), reduce="sum") + self.bias
