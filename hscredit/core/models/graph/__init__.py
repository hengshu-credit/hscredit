"""PyG 图学习模型入口，所有重依赖均在训练或转换时懒加载。"""

from .data import GraphData, HeteroGraphData, as_graph_data
from .temporal import TemporalGraphBuilder, TemporalGraphData
from .models import (
    BaseGraphModel,
    GAT,
    GATv2,
    GCN,
    GINE,
    GIN,
    GPS,
    GraphGPS,
    GraphModel,
    GraphSAGE,
    GraphSage,
    GraphTransformer,
    HAN,
    HGT,
    PNA,
    DUALFormer,
    KAAGAT,
    WLKS,
    Polynormer,
    RelGNN,
    PyGGraphModel,
    SGFormer,
    SGC,
    GravNet,
)
from .pyg_adapter import from_pyg, to_pyg


def __getattr__(name):
    if name not in {"plot_graph", "plot_embeddings"}:
        raise AttributeError(f"模块 {__name__!r} 不存在属性 {name!r}")
    from ...viz import graph_plots

    value = getattr(graph_plots, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "GraphData",
    "TemporalGraphBuilder",
    "TemporalGraphData",
    "HeteroGraphData",
    "as_graph_data",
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
    "from_pyg",
    "to_pyg",
    "plot_graph",
    "plot_embeddings",
]
