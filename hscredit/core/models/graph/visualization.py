"""图绘制函数的兼容导入入口，公开绘图 API 见 hscredit.core.viz。"""

from ...viz.graph_plots import plot_embeddings, plot_graph

__all__ = ["plot_graph", "plot_embeddings"]
