"""同构图、异构图的拓扑与分类目标表示的静态、交互式可视化。"""

from html import escape
from itertools import cycle
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from .style import apply_axis_grid, get_palette
from .utils import NEUTRAL_COLOR


def _category_styles(values):
    """返回逐点类别索引、类别及对应的品牌色。0、1 分别使用主题蓝和珊瑚红。"""
    codes, categories = pd.factorize(np.asarray(values, dtype=object), sort=True, use_na_sentinel=False)
    series_colors = get_palette("extended")
    colors = []
    for value in categories:
        if pd.isna(value) or value in (-1, "-1"):
            colors.append(NEUTRAL_COLOR)
            continue
        if isinstance(value, (bool, np.bool_)) or (isinstance(value, (float, np.floating)) and value.is_integer()):
            value = int(value)
        key = str(value)
        colors.append(series_colors[int(key) % len(series_colors)] if key.isdecimal() else None)

    # 文字类别按名称分配颜色，优先使用尚未被数字类别占用的色卡项。
    named_colors = cycle(sorted(series_colors, key=lambda color: color in colors))
    palette = np.asarray([next(named_colors) if color is None else color for color in colors])
    return codes, categories, palette


def _to_numpy(value):
    if value is None:
        return None
    if type(value).__module__.startswith("torch"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _resolve_size(figsize, width, height):
    if width is None:
        width = f"{int((figsize or (14, 9))[0] * 100)}px"
    if height is None:
        height = f"{int((figsize or (14, 9))[1] * 100)}px"
    return width, height


def _node_value(values, index):
    """读取节点的类别，兼容 PyG 的单列标签及显式向量标签。"""
    if values is None or index >= len(values):
        return None
    value = values[index]
    if isinstance(value, np.ndarray):
        return value.item() if value.size == 1 else str(value)
    return value


def _graph_records(graph, labels=None, predictions=None, max_nodes=300):
    """将同构或异构图转换成可视化节点和边记录。"""
    from ..models.graph.data import GraphData, as_graph_data

    graph = as_graph_data(graph)
    nodes = []
    links = []
    if isinstance(graph, GraphData):
        count = min(graph.num_nodes, max_nodes)
        selected = set(range(count))
        node_labels = None if labels is None else _to_numpy(labels)
        if node_labels is None and graph.y is not None:
            candidate = _to_numpy(graph.y)
            if candidate.shape in ((graph.num_nodes,), (graph.num_nodes, 1)):
                node_labels = candidate
        node_predictions = None if predictions is None else _to_numpy(predictions)
        edge_index = _to_numpy(graph.edge_index)
        degree = np.zeros(graph.num_nodes, dtype=int)
        for source, target in edge_index.T:
            source, target = int(source), int(target)
            degree[source] += 1
            degree[target] += 1
            if source in selected and target in selected:
                links.append({"source": str(source), "target": str(target), "value": "关系"})
        for index in range(count):
            label = _node_value(node_labels, index)
            prediction = _node_value(node_predictions, index)
            nodes.append(_node_record(str(index), "节点", degree[index], label, prediction, index))
        return nodes, links

    node_labels = labels if isinstance(labels, Mapping) else graph.y_dict
    node_predictions = predictions if isinstance(predictions, Mapping) else None
    selected = set()
    remaining = max_nodes
    for node_type, value in graph.x_dict.items():
        count = min(int(value.shape[0]), remaining)
        remaining -= count
        for index in range(count):
            selected.add((node_type, index))
    degree = {(node_type, index): 0 for node_type, value in graph.x_dict.items() for index in range(int(value.shape[0]))}
    for edge_type, edge_value in graph.edge_index_dict.items():
        source_type, relation, target_type = edge_type
        for source, target in _to_numpy(edge_value).T:
            source, target = int(source), int(target)
            degree[(source_type, source)] += 1
            degree[(target_type, target)] += 1
            if (source_type, source) in selected and (target_type, target) in selected:
                links.append({"source": escape(f"{source_type}:{source}"), "target": escape(f"{target_type}:{target}"), "value": escape(relation)})
    for node_type, value in graph.x_dict.items():
        count = min(int(value.shape[0]), max_nodes - len(nodes))
        label_values = None if node_labels is None else _to_numpy(node_labels.get(node_type))
        prediction_values = None if node_predictions is None else _to_numpy(node_predictions.get(node_type))
        for index in range(count):
            label = _node_value(label_values, index)
            prediction = _node_value(prediction_values, index)
            nodes.append(_node_record(f"{node_type}:{index}", node_type, degree[(node_type, index)], label, prediction, index))
    return nodes, links


def _node_record(name, node_type, degree, label, prediction, index):
    name = escape(name)
    tooltip = f"节点: {name}<br/>类型: {escape(node_type)}<br/>度: {int(degree)}"
    if label is not None:
        tooltip += f"<br/>标签: {escape(str(label))}"
    if prediction is not None:
        tooltip += f"<br/>预测: {escape(str(prediction))}"
    return {
        "name": name,
        "type": node_type,
        "degree": int(degree),
        "label": label,
        "prediction": prediction,
        "index": index,
        "tooltip": tooltip,
    }


def plot_graph(
    graph,
    *,
    labels=None,
    predictions=None,
    color_by="auto",
    backend="pyecharts",
    max_nodes=300,
    figsize=(14, 9),
    width=None,
    height=None,
    title="图结构可视化",
    save=None,
    seed=42,
):
    """绘制消息传递拓扑。导出 HTML 内嵌 ECharts。交互图支持拖动、缩放和悬停查看节点编号、类型、度及可用标签。

    **参数**

    :param graph: 同构或异构图，可直接传入 PyG Data 或 HeteroData。
    :param labels: 可选，节点标签或按节点类型组织的标签字典。省略时读取图内节点标签。
    :param predictions: 可选，按节点编号排列的预测类别。异构图使用节点类型到预测数组的映射。
    :param color_by: auto（默认）优先使用传入的预测，其次使用标签。还可指定 prediction、label、type 或 none。
        类别 0 用主题蓝，类别 1 用珊瑚红，未标注节点用中性灰，none 统一用主题蓝。
    :param backend: pyecharts（默认）生成 HTML 图表，matplotlib 生成静态 Figure。
    :param max_nodes: 展示的节点数上限，默认 300。按节点类型及原始编号依次取节点，仅绘制所选节点之间的边。度按完整消息图计算。
    :param figsize: 图宽和高，单位英寸，默认 (14, 9)。HTML 默认每英寸按 100 像素换算。
    :param width: 可选的 HTML 图宽 CSS 字符串，例如 '900px'，优先于 figsize。
    :param height: 可选的 HTML 图高 CSS 字符串。
    :param title: 图标题，默认“图结构可视化”。
    :param save: 可选的本地路径；交互后端写 HTML，静态后端按文件后缀保存图片。
    :param seed: 保留的布局参数。当前静态后端使用确定性圆周布局。

    **输出结果**

    :return: pyecharts Graph 或 matplotlib.figure.Figure。设置 save 后仍返回同一图对象。

    **参考引用**

    `ECharts 关系图 <https://echarts.apache.org/en/option.html#series-graph>`_。

    **参考样例**

    >>> import numpy as np
    >>> from hscredit import GraphData
    >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
    >>> from hscredit.core.viz import plot_graph
    >>> chart = plot_graph(graph, labels=graph.y, color_by="label")
    >>> len(chart.options["series"][0]["data"])
    4
    """
    if max_nodes < 1:
        raise ValueError("max_nodes 必须为正整数")
    nodes, links = _graph_records(graph, labels=labels, predictions=predictions, max_nodes=int(max_nodes))
    if not nodes:
        raise ValueError("图中没有可视化节点")
    if color_by not in {"auto", "prediction", "label", "type", "none"}:
        raise ValueError("节点着色方式须为 auto、prediction、label、type 或 none")
    field = ("prediction" if predictions is not None else "label") if color_by == "auto" else color_by
    codes, _, palette = _category_styles([0 if field == "none" else node.get(field) for node in nodes])
    for node, color in zip(nodes, palette[codes]):
        node["color"] = color
    backend = backend.lower()
    if backend == "pyecharts":
        chart = _plot_graph_pyecharts(nodes, links, figsize, width, height, title)
        if save is not None:
            output = Path(save)
            output.parent.mkdir(parents=True, exist_ok=True)
            chart.render(str(output))
        return chart
    if backend == "matplotlib":
        figure = _plot_graph_matplotlib(nodes, links, figsize, seed, title)
        if save is not None:
            output = Path(save)
            output.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(output, dpi=150, bbox_inches="tight")
        return figure
    raise ValueError("backend 必须为 pyecharts 或 matplotlib")


def _plot_graph_pyecharts(nodes, links, figsize, width, height, title):
    try:
        from pyecharts import options as opts
        from ._graph_charts import Graph
    except ImportError as exc:
        raise ImportError("需要安装 pyecharts 才能生成交互式图: pip install pyecharts") from exc
    width, height = _resolve_size(figsize, width, height)
    graph_nodes = [
        opts.GraphNode(
            name=node["name"],
            value=node["tooltip"],
            symbol_size=min(34, 8 + np.sqrt(node["degree"] + 1) * 5),
            itemstyle_opts=opts.ItemStyleOpts(color=node["color"]),
            tooltip_opts=opts.TooltipOpts(formatter=node["tooltip"]),
        )
        for node in nodes
    ]
    graph_links = [opts.GraphLink(source=link["source"], target=link["target"], value=link["value"]) for link in links]
    chart = Graph(opts.InitOpts(width=width, height=height, page_title=title, renderer="canvas"))
    chart.set_colors(get_palette("extended"))
    chart.add(
        series_name="图结构",
        nodes=graph_nodes,
        links=graph_links,
        layout="force",
        is_roam=True,
        is_draggable=True,
        is_focusnode=True,
        repulsion=180,
        gravity=0.15,
        edge_length=90,
        linestyle_opts=opts.LineStyleOpts(color=NEUTRAL_COLOR, opacity=0.5),
        label_opts=opts.LabelOpts(is_show=False),
    )
    chart.set_global_opts(
        title_opts=opts.TitleOpts(title=title, pos_left="center"),
        tooltip_opts=opts.TooltipOpts(trigger="item"),
        toolbox_opts=opts.ToolboxOpts(is_show=True),
    )
    return chart


def _plot_graph_matplotlib(nodes, links, figsize, seed, title):
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=figsize)
    angles = np.linspace(0, 2 * np.pi, len(nodes), endpoint=False)
    positions = {node["name"]: (np.cos(angle), np.sin(angle)) for node, angle in zip(nodes, angles)}
    for link in links:
        if link["source"] in positions and link["target"] in positions:
            x_values = [positions[link["source"]][0], positions[link["target"]][0]]
            y_values = [positions[link["source"]][1], positions[link["target"]][1]]
            axis.plot(x_values, y_values, color=NEUTRAL_COLOR, linewidth=0.8, alpha=0.5, zorder=1)
    axis.scatter(
        [positions[node["name"]][0] for node in nodes],
        [positions[node["name"]][1] for node in nodes],
        s=[60 + node["degree"] * 8 for node in nodes],
        c=[node["color"] for node in nodes],
        edgecolors="white",
        linewidths=0.8,
        zorder=2,
    )
    if len(nodes) <= 80:
        for node in nodes:
            x_value, y_value = positions[node["name"]]
            axis.text(x_value, y_value, node["name"], fontsize=7, ha="center", va="center", zorder=3)
    axis.set_title(title)
    axis.axis("off")
    return figure


def plot_embeddings(
    model,
    graph,
    *,
    labels=None,
    level="auto",
    target_mask=None,
    method="pca",
    backend="pyecharts",
    figsize=(10, 7),
    width=None,
    height=None,
    title="图表示投影",
    save=None,
    random_state=42,
):
    """将已训练图编码器的表示降至两个坐标，用颜色展示同一类别在表示空间的分布。

    **参数**

    :param model: 提供 get_embeddings(graph) 的已拟合分类器。异构字典取 target_type_，省略时取第一个节点类型。
    :param graph: 与拟合时特征、拓扑类型兼容的图。默认按监督目标排列。
    :param labels: 可选的一维着色数组，按实际展示的节点或池化对象顺序提供。数字及文字类别沿用图拓扑的品牌配色。
    :param level: auto 默认使用目标表示；边任务显式传入节点着色数组时沿用编码器坐标。target 使用分类头的输入，每个候选边或分组也各有一个点。encoder 使用 get_embeddings 的原始表示。
    :param target_mask: 可选，与投影前的行数等长的布尔掩码，先筛选再降维。
    :param method: pca（默认）或 tsne。PCA 缺少第二个成分时补零，t-SNE 至少需要两个样本。
    :param backend: pyecharts（默认）或 matplotlib。
    :param figsize: 默认 (10, 7)，宽高单位英寸。
    :param width: HTML 图表宽度，可传 CSS 字符串。
    :param height: HTML 图表高度，可传 CSS 字符串。
    :param title: 图标题。
    :param save: 可选 HTML 或静态图片保存路径。
    :param random_state: 降维随机种子，默认 42。

    **输出结果**

    :return: pyecharts Scatter 或 matplotlib.figure.Figure。投影仅用于展示，模型预测仍使用原表示。

    **参考引用**

    `PCA <https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html>`_、`t-SNE <https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html>`_。

    **参考样例**

    >>> import numpy as np
    >>> from hscredit import GraphData
    >>> graph = GraphData(np.eye(4, dtype="float32"), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
    >>> from hscredit import GraphSAGE
    >>> model = GraphSAGE(max_epochs=1, hidden_dim=8, validation_fraction=0).fit(graph)
    >>> from hscredit.core.viz import plot_embeddings
    >>> chart = plot_embeddings(model, graph, labels=graph.y, method="pca")
    """
    if level not in {"auto", "target", "encoder"}:
        raise ValueError("level 必须为 auto、target 或 encoder")
    if level == "auto":
        level = "target"
        if labels is not None and target_mask is None and getattr(model, "task", None) == "edge":
            from ..models.graph.data import GraphData, as_graph_data

            data = as_graph_data(graph)
            nodes = data.num_nodes if isinstance(data, GraphData) else len(next(iter(data.x_dict.values())))
            if len(labels) == nodes:
                level = "encoder"
    extract = getattr(model, "get_target_embeddings", model.get_embeddings) if level == "target" else model.get_embeddings
    embeddings = extract(graph)
    if isinstance(embeddings, Mapping):
        target_type = getattr(model, "target_type_", None) or next(iter(embeddings))
        embeddings = embeddings[target_type]
    embeddings = _to_numpy(embeddings)
    if embeddings.ndim != 2 or len(embeddings) < 1:
        raise ValueError("图模型表示必须是非空二维数组")
    count = len(embeddings)
    mask = np.ones(count, dtype=bool) if target_mask is None else np.asarray(target_mask)
    if mask.dtype.kind != "b" or mask.shape != (count,) or not mask.any():
        raise ValueError("嵌入掩码须与投影前的行数等长，且至少选中一行")
    if labels is None:
        if level == "target" and hasattr(model, "get_target_embeddings"):
            labels = model.predict(graph)
        elif level == "encoder" and getattr(model, "task", None) == "edge":
            labels = np.zeros(count, dtype=int)
        else:
            labels = _embedding_labels(model, graph, None, count)
    labels = _to_numpy(labels)
    if labels.shape not in ((count,), (int(mask.sum()),)):
        raise ValueError("着色标签必须与全部或选中表示的行数等长")
    codes, categories, palette = _category_styles(labels)
    if labels.shape == (count,):
        labels = labels[mask]
        codes = codes[mask]
    embeddings = embeddings[mask]
    method_key = method.lower().replace("-", "")
    if method_key == "pca":
        from sklearn.decomposition import PCA

        dims = min(2, *embeddings.shape)
        coordinates = PCA(n_components=dims, random_state=random_state).fit_transform(embeddings) if len(embeddings) > 1 else np.zeros((1, dims))
        coordinates = np.pad(coordinates, ((0, 0), (0, 2 - dims)))
    elif method_key in {"tsne", "t-sne"}:
        from sklearn.manifold import TSNE

        if len(embeddings) < 2:
            raise ValueError("t-SNE 至少需要两个目标表示")
        perplexity = min(30, len(embeddings) - 1)
        coordinates = TSNE(n_components=2, random_state=random_state, perplexity=perplexity, init="random").fit_transform(embeddings)
    else:
        raise ValueError("method 必须为 pca 或 tsne")
    backend = backend.lower()
    if backend == "pyecharts":
        chart = _plot_embeddings_pyecharts(coordinates, labels, palette[codes], figsize, width, height, title)
        if save is not None:
            output = Path(save)
            output.parent.mkdir(parents=True, exist_ok=True)
            chart.render(str(output))
        return chart
    if backend == "matplotlib":
        figure = _plot_embeddings_matplotlib(coordinates, codes, categories, palette, figsize, title)
        if save is not None:
            output = Path(save)
            output.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(output, dpi=150, bbox_inches="tight")
        return figure
    raise ValueError("backend 必须为 pyecharts 或 matplotlib")


def _embedding_labels(model, graph, labels, count):
    from ..models.graph.data import GraphData, as_graph_data

    if labels is not None:
        values = _to_numpy(labels)
        if len(values) == count:
            return values
    data = as_graph_data(graph)
    if isinstance(data, GraphData) and data.y is not None:
        values = _to_numpy(data.y)
        if len(values) == count:
            return values
    try:
        values = _to_numpy(model.predict(graph))
        if len(values) == count:
            return values
    except Exception:
        pass
    return np.zeros(count, dtype=int)


def _plot_embeddings_pyecharts(coordinates, labels, colors, figsize, width, height, title):
    try:
        from pyecharts import options as opts
        from ._graph_charts import Scatter
    except ImportError as exc:
        raise ImportError("需要安装 pyecharts 才能生成交互式嵌入图: pip install pyecharts") from exc
    width, height = _resolve_size(figsize, width, height)
    items = [opts.ScatterItem(name=f"样本 {index} · 标签 {label}", value=[float(point[0]), float(point[1])], itemstyle_opts=opts.ItemStyleOpts(color=color)) for index, (point, label, color) in enumerate(zip(coordinates, labels, colors))]
    chart = Scatter(opts.InitOpts(width=width, height=height, page_title=title, renderer="canvas"))
    chart.set_colors(get_palette("extended"))
    chart.add_xaxis([])
    chart.add_yaxis("嵌入", items, label_opts=opts.LabelOpts(is_show=False), symbol_size=9)
    chart.set_global_opts(
        title_opts=opts.TitleOpts(title=title, pos_left="center"),
        xaxis_opts=opts.AxisOpts(name="维度 1", type_="value", splitline_opts=opts.SplitLineOpts(is_show=False)),
        yaxis_opts=opts.AxisOpts(name="维度 2", type_="value", splitline_opts=opts.SplitLineOpts(is_show=False)),
        tooltip_opts=opts.TooltipOpts(trigger="item"),
        toolbox_opts=opts.ToolboxOpts(is_show=True),
    )
    return chart


def _plot_embeddings_matplotlib(coordinates, codes, categories, palette, figsize, title):
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=figsize)
    for code in np.unique(codes):
        mask = codes == code
        label = categories[code]
        axis.scatter(coordinates[mask, 0], coordinates[mask, 1], s=24, label="未标注" if pd.isna(label) else str(label), alpha=0.8, color=palette[code])
    axis.set_title(title)
    axis.set_xlabel("维度 1")
    axis.set_ylabel("维度 2")
    axis.legend(title="标签")
    apply_axis_grid(axis, color=NEUTRAL_COLOR, alpha=0.15)
    return figure


__all__ = ["plot_graph", "plot_embeddings"]
