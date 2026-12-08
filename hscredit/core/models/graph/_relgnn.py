"""按外键模式构造 RelGNN 原子路径，在一次更新中合并实体与中间记录的信息。"""

from collections import defaultdict
from itertools import permutations

import torch
from torch import nn
from torch_geometric.nn import SAGEConv, TransformerConv

from ...._compat import prepare_dependency
from ....exceptions import ValidationError
from .data import HeteroGraphData

prepare_dependency("torch_geometric")


def _atomic_routes(edge_types, foreign_keys):
    edges = list(edge_types)
    keys = [edge for edge in edges if edge[1].startswith("f2p")] if foreign_keys is None else [HeteroGraphData._edge_type(edge) for edge in foreign_keys]
    by_table, reverse, used = defaultdict(list), {}, set()
    routes = []
    for fk in keys:
        if fk not in edges or fk in used:
            raise ValidationError(f"外键不存在或重复 {fk!r}")
        source, name, destination = fk
        backward = (destination, "rev_" + name, source)
        if backward not in edges:
            alternatives = [e for e in edges if e[0] == destination and e[2] == source and e != fk]
            if len(alternatives) != 1:
                raise ValidationError(f"请为外键 {fk!r} 提供名称为 rev_{name} 的反向关系")
            backward = alternatives[0]
        reverse[fk] = backward
        used.update([fk, backward])
        if source == destination:
            routes.extend([(None, fk), (None, backward)])
        else:
            by_table[source].append(fk)
    for keys in by_table.values():
        if len(keys) == 1:
            routes.extend([(None, keys[0]), (None, reverse[keys[0]])])
        else:
            routes.extend((reverse[left], right) for left, right in permutations(keys, 2))
    routes.extend((None, edge) for edge in edges if edge not in used)
    if not routes:
        raise ValidationError("RelGNN 至少需要一种关系")
    return routes


class RelationalLayer(nn.Module):
    """每条原子路径先聚合到记录节点，再以目标实体为查询执行多头注意力。"""

    def __init__(self, edge_types, width, heads, foreign_keys=None, aggr="sum"):
        super().__init__()
        if aggr not in {"sum", "mean"}:
            raise ValidationError("RelGNN 的 aggr 可选 sum 或 mean")
        self.routes = _atomic_routes(edge_types, foreign_keys)
        self.aggr = aggr
        self.bridge = nn.ModuleDict({str(i): SAGEConv((width, width), width, aggr=aggr) for i, (first, _) in enumerate(self.routes) if first is not None})
        self.attention = nn.ModuleList(TransformerConv((width, width), width, heads=heads) for _ in self.routes)
        self.project = nn.ModuleList(nn.Linear(heads * width, width) for _ in self.routes)

    def forward(self, x_dict, edge_index_dict):
        updates = defaultdict(list)
        for i, (first, last) in enumerate(self.routes):
            middle, _, target = last
            value = x_dict[middle]
            if first is not None:
                source = x_dict[first[0]]
                value = self.bridge[str(i)]((source, value), edge_index_dict[first])
                updates[middle].append(value)
            output = self.attention[i]((value, x_dict[target]), edge_index_dict[last])
            updates[target].append(self.project[i](output))
        return {kind: getattr(torch.stack(values), self.aggr)(dim=0) for kind, values in updates.items()}
