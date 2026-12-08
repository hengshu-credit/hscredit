"""计算 WLKS-{0,D} 的显式稀疏直方图，复用训练词表对新子图做归纳推理。"""

from collections import Counter
from math import sqrt

import numpy as np
import torch
from torch import nn
from torch_geometric.utils import remove_self_loops, to_undirected

from ...._compat import prepare_dependency
from ....exceptions import ValidationError

prepare_dependency("torch_geometric")


def _color_histograms(graph, task, vocabularies):
    edges = torch.as_tensor(graph.edge_index, dtype=torch.long, device="cpu")
    edges, _ = remove_self_loops(edges)
    edges = to_undirected(edges, num_nodes=graph.num_nodes)
    neighbours = [[] for _ in range(graph.num_nodes)]
    for source, target in edges.T.tolist():
        neighbours[target].append(source)
    if task == "subgraph" and graph.subgraph_index is not None:
        nodes, group = np.asarray(graph.subgraph_index)
    else:
        nodes = np.arange(graph.num_nodes)
        group = graph.subgraph_batch if task == "subgraph" else graph.batch
        group = np.zeros(len(nodes), dtype=int) if group is None else np.asarray(group)
    members = [[] for _ in range(int(group.max()) + 1)]
    for node, target in zip(nodes, group):
        members[int(target)].append(int(node))

    def refine(adjacency):
        colors = [0] * len(adjacency)
        for vocabulary in vocabularies:
            signatures = [(colors[i], tuple(sorted(colors[j] for j in adjacent))) for i, adjacent in enumerate(adjacency)]
            colors = [vocabulary.setdefault(signature, len(vocabulary)) for signature in signatures]
        return colors

    full = refine(neighbours)
    histograms = []
    for subset in members:
        local_ids = {node: i for i, node in enumerate(subset)}
        internal = [[local_ids[j] for j in neighbours[node] if j in local_ids] for node in subset]
        histograms.append((Counter(refine(internal)), Counter(full[node] for node in subset)))
    return histograms


class WLKernelEncoder(nn.Module):
    """把内部拓扑与母图上下文的 WL 颜色直方图投影为可训练的分类表示。"""

    def __init__(self, graph, task, width, iterations, dropout, normalization, mixing=0.5, normalize=False):
        super().__init__()
        if not 0 <= mixing <= 1:
            raise ValidationError("WLKS 的 mixing 须在 [0, 1] 内")
        self.task, self.mixing, self.normalize = task, mixing, normalize
        self.vocabularies = [{} for _ in range(iterations)]
        _color_histograms(graph, task, self.vocabularies)
        self.n_colors = len(self.vocabularies[-1])
        self.projection = nn.Linear(2 * self.n_colors, width)
        self.norm = nn.Identity() if normalization == "none" else nn.LayerNorm(width) if normalization == "layer" else nn.BatchNorm1d(width)
        self.dropout = nn.Dropout(dropout)

    def features(self, graph):
        # 验证、测试图的新颜色在此次调用的局部词表中编号，模型词表保持固定。
        histograms = _color_histograms(graph, self.task, [v.copy() for v in self.vocabularies])
        rows, cols, values = [], [], []
        for row, pair in enumerate(histograms):
            for side, (hist, weight) in enumerate(zip(pair, (1 - self.mixing, self.mixing))):
                scale = sqrt(weight)
                if self.normalize:
                    scale /= sqrt(sum(n * n for n in hist.values()))
                for color, n in hist.items():
                    if color < self.n_colors and scale:
                        rows.append(row)
                        cols.append(side * self.n_colors + color)
                        values.append(n * scale)
        return torch.sparse_coo_tensor(torch.tensor([rows, cols], dtype=torch.long), torch.tensor(values, dtype=torch.float), (len(histograms), 2 * self.n_colors)).coalesce()

    def forward(self, x):
        projected = torch.sparse.mm(x, self.projection.weight.T) + self.projection.bias
        return self.dropout(self.norm(projected).relu())
