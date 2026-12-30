"""决策树可视化模块 — AntV G6 组织结构图风格.

参考 https://ant-design-charts.antgroup.com/examples/relations/organization-chart/#complex-node
的卡片式节点布局，实现一套类 AntV 风格的决策树可视化。

**核心特点（AntV G6 风格）**：
- **卡片节点**：圆角矩形卡片，内含节点标题、分裂条件、统计指标
- **层级布局**：从上到下自动排版，父节点居中，子节点均匀分布
- **平滑连线**：曲线连接父子节点，分支标签（<= / >）清晰标注
- **颜色语义**：主题蓝=低坏账，粉紫/粉红=风险升高（hscredit 风控主题色）
- **双 API 支持**：支持 ManualTreeExtractor 和 sklearn DecisionTreeClassifier

**三种渲染后端**：
1. **matplotlib** — 纯 Python 无外部依赖，适合快速预览
2. **pyecharts** — 交互式 HTML，支持鼠标悬停tooltip、缩放、导出
3. **graphviz** — 高质量矢量图，适合嵌入报告

**参考样例**

>>> from hscredit.core.viz import DecisionTreeViz, plot_tree_matplotlib
>>> # matplotlib 快速绘图
>>> plot_tree_matplotlib(ext, save='tree.png')

>>> # pyecharts 交互式图表
>>> viz = DecisionTreeViz(backend='pyecharts')
>>> chart = viz.plot(ext)
>>> chart.render('tree.html')

>>> # graphviz 高质量图
>>> viz = DecisionTreeViz(backend='graphviz')
>>> chart = viz.plot(ext)
>>> chart.render('tree.pdf')
"""

from .style import apply_axis_grid
import html
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties

from ...utils.fonts import get_bundled_font_path
from .utils import (
    DEFAULT_COLORS,
    save_figure,
    setup_axis_style,
    STABLE_COLOR,
    CHANGING_COLOR,
    UNSTABLE_COLOR,
    make_risk_cmap,
)


def _tex_label(text: str) -> str:
    """将 ASCII 比较符号转换为 TeX math text，用于 matplotlib 渲染.

    使用 matplotlib 原生 math text 语法（无需 usetex），
    如 "x <= 600" → "x $\\leq$ 600"，">" → "$>$"。

    :param text: 原始文本
    :return: TeX math text 格式
    """
    # 使用 matplotlib 原生 math text（无需安装 LaTeX，兼容 Agg 后端）
    return text.replace("<=", r" $\leq$ ")


__all__ = [
    "DecisionTreeViz",
    "plot_tree_matplotlib",
    "plot_tree_pyecharts",
    "plot_tree_graphviz",
    "plot_tree",
    "tree_leaf_comparison_plot",
]

# ============================================================================
# 颜色主题（hscredit 风控主题 + AntV 设计语言）
# ============================================================================

# hscredit 风控主题色
_COLOR_PRIMARY = DEFAULT_COLORS[0]  # 主色蓝
_COLOR_SECONDARY = DEFAULT_COLORS[1]  # 副色红
_COLOR_ACCENT = DEFAULT_COLORS[2]  # 强调色
_COLOR_SUCCESS = STABLE_COLOR  # 低风险
_COLOR_WARNING = CHANGING_COLOR
_COLOR_DANGER = UNSTABLE_COLOR
_COLOR_BG = "#FFFFFF"  # 背景白
_COLOR_CARD_BG = "#FAFBFF"  # 卡片背景
_COLOR_BORDER = "#E8ECFF"  # 边框浅蓝
_COLOR_TEXT_DARK = "#1D2129"  # 深色文字
_COLOR_TEXT_MID = "#4B5563"  # 中等文字
_COLOR_TEXT_LIGHT = "#86909C"  # 浅色文字
_COLOR_GRID = "#F2F3F7"  # 网格线
_COLOR_MANUAL_BADGE = "#FFE8F1"  # 手工节点徽章浅粉底

# 节点宽度/高度（以 inch 为单位，转换为点数需乘 dpi）
_NODE_W_INCH = 2.8
_NODE_H_INCH = 1.6
_NODE_GAP_X = 0.6  # 节点间水平间距
_NODE_GAP_Y = 1.2  # 层级间垂直间距
_NODE_STROKE_WIDTH = 1.5


# ============================================================================
# 树结构提取工具函数
# ============================================================================


def _tree_metric_rows(node):
    """共享卡片指标，允许多分类树提供完整类别分布。"""
    return node.get(
        "metric_rows",
        [
            ("GINI指数", f"{node['gini']:.4f}"),
            ("样本总数", str(node["n_samples"])),
            ("样本占比", f"{node['sample_pct']:.2%}"),
            ("坏样本率", f"{node['bad_rate']:.2%}"),
            ("LIFT指标", f"{node['lift']:.2f}"),
        ],
    )


def _extract_tree_from_multiway(tree):
    """将多叉节点和任意数量的分支适配到已有卡片/边结构。"""
    tree._check_fitted()
    total = int(tree.nodes_[0].counts.sum())
    binary = len(tree.classes_) == 2 and set(tree.classes_) == {0, 1}
    base = float(tree._probabilities(0)[1]) if binary else 0.0
    nodes, edges = [], []
    for node_id, current in tree.nodes_.items():
        n = int(current.counts.sum())
        probability = tree._probabilities(node_id)
        risk = float(probability[1]) if binary else float(1 - probability.max())
        feature = (tree.feature_map or {}).get(current.feature, current.feature)
        leaf = not current.children
        node = dict(
            node_id=node_id,
            title=f"{'叶子' if leaf else '分裂'}节点 N{node_id}",
            condition="叶子节点" if leaf else f"{feature} ({len(current.children)} 路)",
            split_feature=feature or "",
            threshold_text=str(list(current.thresholds)),
            is_leaf=leaf,
            is_manual=current.manual,
            n_samples=n,
            sample_pct=n / total,
            good_count=int(current.counts[0]) if binary else 0,
            bad_count=int(current.counts[1]) if binary else 0,
            bad_rate=risk if n else 0.0,
            gini=float(1 - np.sum(probability**2)),
            lift=risk / base if base and n else 0.0,
            class_label=str(tree.classes_[probability.argmax()]),
            depth=current.depth,
            fill_color=_COLOR_BG,
        )
        if tree._is_missing_only(current):
            node.update(missing_only=True, condition=f"{feature} 是否缺失")
        if not binary:
            node["metric_rows"] = [("样本总数", str(n)), ("样本占比", f"{n / total:.2%}")]
            node["metric_rows"] += [(str(label), f"{int(count)} / {count / n:.2%}" if n else "0 / 0.00%") for label, count in zip(tree.classes_, current.counts)]
        nodes.append(node)
        for child, spec in zip(current.children, current.branches):
            label = tree._branch_label(current, spec, precision=5)
            edges.append(dict(source=node_id, target=child, label=label, label_pos=0.72))
    return dict(nodes=nodes, edges=edges, total_samples=total, overall_bad_rate=base)


def _extract_tree_from_mte(mte) -> Dict[str, Any]:
    """从 ManualTreeExtractor/DecisionTreeAnalyzer 提取树数据字典。"""
    ti = mte._tree_info
    if ti is None:
        raise RuntimeError("请先调用 fit() 方法训练决策树")
    children_left = ti.children_left
    children_right = ti.children_right
    feature = ti.feature
    threshold = ti.threshold
    n_samples = ti.n_node_samples
    values = ti.value
    impurity = ti.impurity
    # 仅对绘图副本使用业务名称，保留树结构中的原字段用于生成规则和预测。
    feature_map = getattr(mte, "feature_map", None) or {}
    feat_names = [feature_map.get(name, name) for name in ti.feature_names or []]
    n_classes = _normalize_n_classes(getattr(ti, "n_classes", 2))
    # 全部样本总数 = 根节点(node 0)样本数；样本占比 = 节点样本数 / 根节点样本数，
    # 故根节点占比为 100%，同层子节点占比之和为 100%。
    total_samples = n_samples[0] if n_samples and n_samples[0] > 0 else 1
    manual_nodes = mte._manual_split_nodes

    return _build_tree_data(
        children_left,
        children_right,
        feature,
        threshold,
        n_samples,
        values,
        impurity,
        feat_names,
        n_classes,
        total_samples,
        manual_nodes,
    )


def _extract_tree_from_sklearn(clf, feature_names: Optional[List[str]] = None) -> Dict[str, Any]:
    """从 sklearn DecisionTreeClassifier 提取树数据字典。"""
    tree = clf.tree_
    children_left = list(tree.children_left)
    children_right = list(tree.children_right)
    feature = list(tree.feature)
    threshold = list(tree.threshold)
    n_samples = list(tree.n_node_samples)
    values = [list(v) for v in tree.value]
    impurity = list(tree.impurity)
    feat_names = list(feature_names) if feature_names is not None else []
    n_features_in_ = getattr(clf, "n_features_in_", None) or getattr(tree, "n_features_in_", None) or getattr(tree, "n_features", 0)
    if not feat_names:
        feat_names = [f"特征[{i}]" for i in range(n_features_in_)]
    n_classes = _normalize_n_classes(getattr(clf, "n_classes_", getattr(tree, "n_classes", 2)))
    # 全部样本总数 = 根节点(node 0)样本数；样本占比 = 节点样本数 / 根节点样本数，
    # 故根节点占比为 100%，同层子节点占比之和为 100%。
    total_samples = n_samples[0] if n_samples and n_samples[0] > 0 else 1
    manual_nodes = set()

    return _build_tree_data(
        children_left,
        children_right,
        feature,
        threshold,
        n_samples,
        values,
        impurity,
        feat_names,
        n_classes,
        total_samples,
        manual_nodes,
    )


def _normalize_n_classes(n_classes: Any) -> int:
    """将 sklearn/内部树的 n_classes 统一为整数。"""
    arr = np.asarray(n_classes).ravel()
    if arr.size == 0:
        return 2
    try:
        return int(arr[0])
    except Exception:
        return 2


def _class_counts(raw_value: Any, n_samples: int, n_classes: int) -> List[float]:
    """将节点 value 统一为每个类别的样本数。

    sklearn 不同版本及本模块的人工树结构可能使用两类 value 口径：

    - 类别比例，形如 ``[[0.8, 0.2]]`` ；

    - 类别计数，形如 ``[[80, 20]]`` 。

    图表需要展示样本数和坏样本率，因此这里按节点样本数统一换算为类别计数。
    """
    if raw_value is None:
        return [0.0] * n_classes

    try:
        arr = np.asarray(raw_value, dtype=float).squeeze()
    except Exception:
        return [0.0] * n_classes

    if arr.ndim == 0:
        arr = np.array([float(arr)])
    if arr.ndim > 1:
        arr = arr.reshape(-1)

    vals = arr[:n_classes].astype(float).tolist()
    if len(vals) < n_classes:
        vals.extend([0.0] * (n_classes - len(vals)))

    total = float(np.nansum(vals))
    if total <= 1.0 + 1e-8 and n_samples > 0:
        vals = [v * n_samples for v in vals]
    return vals


def _build_tree_data(
    children_left: List[int],
    children_right: List[int],
    feature: List[int],
    threshold: List[float],
    n_samples: List[int],
    values: List,
    impurity: List[float],
    feat_names: List[str],
    n_classes: int,
    total_samples: int,
    manual_nodes: set,
) -> Dict[str, Any]:
    """构建统一的树数据字典。

    :return: 含 'nodes'（节点列表）和 'edges'（边列表）的字典
    """
    n_nodes = len(feature)
    nodes = []
    edges = []

    # 整体坏账率（用于 LIFT 计算）= 根节点(node 0)的坏账率，即全量样本坏账率。
    # 注意不能对所有节点的样本数/坏样本数求和——每一层都会重复计入全量样本，
    # 求和口径会随树深度放大而失真（仅对完全树恰好成立）。
    root_total = n_samples[0] if n_samples else 0
    root_vals = values[0] if values else None
    if n_classes == 2 and root_vals is not None and root_total > 0:
        root_counts = _class_counts(root_vals, root_total, n_classes)
        root_bad = root_counts[1] if len(root_counts) > 1 else 0.0
        overall_bad_rate = root_bad / root_total
    else:
        overall_bad_rate = 0.0

    # 计算每个节点的层级深度
    depths = _compute_node_depths(n_nodes, children_left, children_right)

    # 预计算节点颜色色阶
    all_node_br: List[float] = []
    for nid in range(n_nodes):
        n_s = n_samples[nid] if nid < len(n_samples) else 0
        v = values[nid] if nid < len(values) else [[0.5] * n_classes]
        if n_classes == 2 and n_s > 0:
            counts = _class_counts(v, n_s, n_classes)
            denom = counts[0] + counts[1]
            br = counts[1] / denom if denom > 0 else 0.0
        else:
            br = 0.0
        all_node_br.append(br)
    _node_stops = _build_gradient_stops(
        min(all_node_br) if all_node_br else 0.0,
        max(all_node_br) if all_node_br else 1.0,
        center_br=overall_bad_rate,
    )

    for node_id in range(n_nodes):
        vals = values[node_id] if node_id < len(values) else [[0.5] * n_classes]
        feat_idx = feature[node_id]
        is_leaf = feat_idx == -2
        is_manual = node_id in manual_nodes

        # 好/坏样本数
        if n_classes == 2:
            node_total = n_samples[node_id] if node_id < len(n_samples) else 0
            counts = _class_counts(vals, node_total, n_classes)
            good_count = int(round(counts[0])) if node_total > 0 else 0
            bad_count = int(round(counts[1])) if node_total > 0 else 0
            bad_rate = bad_count / node_total if node_total > 0 else 0.0
        else:
            good_count = 0
            bad_count = 0
            bad_rate = 0.0
            node_total = n_samples[node_id] if node_id < len(n_samples) else 0

        # LIFT = 节点坏账率 / 整体坏账率
        lift = bad_rate / overall_bad_rate if overall_bad_rate > 0 else 0.0

        # 节点标题（叶子 vs 分裂）
        if is_leaf:
            title_str = f"叶子节点 N{node_id}"
            class_label = "高风险" if bad_rate > 0.3 else ("中风险" if bad_rate > 0.1 else "低风险")
        else:
            title_str = f"分裂节点 N{node_id}"
            class_label = ""

        # 分裂条件文本
        missing_split = not is_leaf and node_id < len(threshold) and threshold[node_id] == np.inf
        if is_leaf:
            cond_text = "叶子节点"
            split_feat = ""
            th_text = ""
        else:
            feat_name = feat_names[feat_idx] if feat_idx < len(feat_names) else f"x[{feat_idx}]"
            th = threshold[node_id] if node_id < len(threshold) else 0.0
            cond_text = f"{feat_name} 是否缺失" if missing_split else f"{feat_name} <= {th:.4g}"
            split_feat = feat_name
            th_text = "" if missing_split else f"{th:.4g}"

        imp_val = impurity[node_id] if node_id < len(impurity) else 0.0

        # AntV 风格固定填充色（统一颜色语义）
        fill_color = _compute_fill_color(bad_rate, _node_stops)

        node_data = {
            "node_id": node_id,
            "title": title_str,
            "condition": cond_text,
            "split_feature": split_feat,
            "threshold_text": th_text,
            "is_leaf": is_leaf,
            "is_manual": is_manual,
            "n_samples": node_total,
            "sample_pct": node_total / total_samples if total_samples > 0 else 0,
            "good_count": good_count,
            "bad_count": bad_count,
            "bad_rate": bad_rate,
            "gini": imp_val,
            "lift": lift,
            "fill_color": fill_color,
            "class_label": class_label,
            "depth": depths.get(node_id, 0),
        }
        nodes.append(node_data)

        # 添加边
        left_child = children_left[node_id] if node_id < len(children_left) else -1
        right_child = children_right[node_id] if node_id < len(children_right) else -1
        if left_child != -1:
            edges.append(
                {
                    "source": node_id,
                    "target": left_child,
                    "label": "非缺失" if missing_split else "<=",
                    "label_pos": 0.5,
                }
            )
        if right_child != -1:
            edges.append(
                {
                    "source": node_id,
                    "target": right_child,
                    "label": "缺失" if missing_split else ">",
                    "label_pos": 0.5,
                }
            )

    return {
        "nodes": nodes,
        "edges": edges,
        "total_samples": total_samples,
        "overall_bad_rate": overall_bad_rate,
    }


def _compute_node_depths(n_nodes: int, children_left: List[int], children_right: List[int]) -> Dict[int, int]:
    """计算每个节点的深度（根节点=0）。"""
    depths: Dict[int, int] = {}

    def dfs(node: int, depth: int) -> None:
        if node >= n_nodes or node < 0:
            return
        if node in depths:
            return
        depths[node] = depth
        left = children_left[node] if node < len(children_left) else -1
        right = children_right[node] if node < len(children_right) else -1
        if left != -1:
            dfs(left, depth + 1)
        if right != -1:
            dfs(right, depth + 1)

    dfs(0, 0)
    return depths


def _build_gradient_stops(min_br: float, max_br: float, center_br: Optional[float] = None) -> List[Tuple[float, Tuple[int, int, int]]]:
    """根据实际坏账率区间生成色阶。

    浅蓝（低风险） → 浅蓝白（整体坏账率附近） → 浅粉红（高风险）

    :param min_br: 观察到的最小坏账率
    :param max_br: 观察到的最大坏账率
    :param center_br: 色阶中点对应的坏账率（通常为整体坏账率），默认取
        min_br、max_br 的中点
    """
    # 柔和色阶：低风险=主题色 #2639E9 浅色调，高风险=副主题色 #F76E6C 浅色调，
    # 中点为接近白的浅蓝白过渡，整体源自 hscredit 主题，保证与其它图表风格统一
    C_LIGHT_BLUE = (190, 196, 248)  # 主题蓝浅色调 #BEC4F8（低风险）
    C_LIGHT_BLUE_WHITE = (228, 230, 252)  # 浅蓝白 #E4E6FC（整体坏账率附近）
    C_LIGHT_PINK = (252, 200, 199)  # 副色珊瑚浅色调 #FCC8C7（高风险）

    # 确保有区分度
    if max_br <= min_br:
        min_br = 0.0
        max_br = 1.0
    if max_br - min_br < 0.01:
        max_br = min_br + 0.5

    if center_br is None:
        center_br = (min_br + max_br) / 2
    # 中点必须落在 (min_br, max_br) 内部，否则退化为简单两段插值
    center_br = max(min_br + 1e-9, min(max_br - 1e-9, center_br))
    center_t = (center_br - min_br) / (max_br - min_br)

    def blend_color(t: float) -> Tuple[int, int, int]:
        """t=0→浅蓝, t=center_t→浅蓝白, t=1→浅粉红"""
        if t <= center_t:
            s = t / center_t if center_t > 0 else 0.0
            c0, c1 = C_LIGHT_BLUE, C_LIGHT_BLUE_WHITE
        else:
            s = (t - center_t) / (1 - center_t) if center_t < 1 else 1.0
            c0, c1 = C_LIGHT_BLUE_WHITE, C_LIGHT_PINK
        r = int(round(c0[0] + s * (c1[0] - c0[0])))
        g = int(round(c0[1] + s * (c1[1] - c0[1])))
        b = int(round(c0[2] + s * (c1[2] - c0[2])))
        return (max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b)))

    # 生成 11 个采样点
    n = 11
    stops = []
    for i in range(n):
        t = i / (n - 1)
        color = blend_color(t)
        br_val = min_br + t * (max_br - min_br)
        stops.append((br_val, color))
    return stops


def _measure_text_width(text: str, fontsize: float, fontweight: str = "normal", use_tex: bool = False) -> float:
    """测量文本在数据坐标系下的宽度（inch）。

    基于 matplotlib text 渲染器测量，使用当前 figure 的 dpi，
    假设 ax.set_aspect('equal') 后 x 轴 1 unit = 1 inch。

    :param text: 文本内容
    :param fontsize: 字号（points）
    :param fontweight: 粗细
    :param use_tex: 是否将 text 先通过 _tex_label 转换再测量（用于渲染时的精确布局）
    :return: 文本宽度（inch）
    """
    if use_tex:
        text = _tex_label(text)
    fig_tmp = plt.figure(figsize=(1, 1))
    ax_tmp = fig_tmp.add_axes([0, 0, 1, 1])
    # 布局测量与最终图形使用同一字体文件，后台任务无需安装系统字体。
    t = ax_tmp.text(0, 0, text, fontproperties=FontProperties(fname=get_bundled_font_path()), fontsize=fontsize, fontweight=fontweight, ha="left", va="center")
    renderer = fig_tmp.canvas.get_renderer()
    bb = t.get_window_extent(renderer)
    fig_tmp.clf()
    plt.close(fig_tmp)
    # 宽度 = (right - left) / dpi，即 inch
    return (bb.x1 - bb.x0) / fig_tmp.dpi


def _wrap_condition_text(text: str, max_width: float, fontsize: float) -> List[str]:
    """将切分条件文本智能换行，使其不超过 max_width（inch）。

    换行策略：

    1. 尝试整行

    2. 尝试在 "<=" 处拆分（特征名一行，阈值一行）

    3. 强制在空格处拆分（多行）

    :param text: 条件文本（如 "衡枢鉴真分老客版 <= 600"）
    :param max_width: 最大可用宽度（inch）
    :param fontsize: 字号（points）
    :return: 换行后的文本行列表
    """
    # 测量整行宽度（TeX 渲染后宽度，用于准确布局）
    if _measure_text_width(text, fontsize, use_tex=True) <= max_width:
        return [text]

    # 策略1：在 "<=" 处拆分
    if "<=" in text:
        feat_part, th_part = text.split("<=", 1)
        feat_w = _measure_text_width(feat_part, fontsize, use_tex=True)
        th_w = _measure_text_width(th_part, fontsize, use_tex=True)
        # 如果两部分各自能放下，分两行
        if feat_w <= max_width and th_w <= max_width:
            return [feat_part.strip(), f"<= {th_part.strip()}"]

    # 策略2：强制按空格拆分（单词换行）
    words = text.split(" ")
    lines: List[str] = []
    current = ""
    for word in words:
        test = (current + " " + word).strip()
        if _measure_text_width(test, fontsize, use_tex=True) <= max_width:
            current = test
        else:
            if current:
                lines.append(current)
            # 如果单词本身就超宽，直接截断（单字符单词不会太宽）
            if _measure_text_width(word, fontsize, use_tex=True) > max_width:
                # 在单词内部找能放下的前缀
                for i in range(1, len(word) + 1):
                    if _measure_text_width(word[:i] + "-", fontsize, use_tex=True) > max_width:
                        break
                # 放能放下的部分，剩余的继续
                prefix = word[: max(1, i - 1)]
                current = prefix
            else:
                current = word
    if current:
        lines.append(current)
    return lines if lines else [text]


def _compute_fill_color(bad_rate, stops):
    """根据预计算的色阶，对给定坏账率返回对应颜色.

    :param bad_rate: 坏账率（0~1）
    :param stops: 由 _build_gradient_stops 生成的色阶列表
    """
    if bad_rate < 0:
        bad_rate = 0.0
    br = min(bad_rate, 1.0)

    if not stops or len(stops) < 2:
        return "#F0F4FF"

    # 线性插值
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t0 <= br <= t1:
            alpha = (br - t0) / (t1 - t0) if t1 > t0 else 0.0
            r = int(round(c0[0] + alpha * (c1[0] - c0[0])))
            g = int(round(c0[1] + alpha * (c1[1] - c0[1])))
            b = int(round(c0[2] + alpha * (c1[2] - c0[2])))
            return f"#{r:02X}{g:02X}{b:02X}"
    # 兜底
    return f"#{stops[-1][1][0]:02X}{stops[-1][1][1]:02X}{stops[-1][1][2]:02X}"


def _compute_manual_branch_flags(nodes: List[Dict[str, Any]], edges: List[Dict[str, Any]]) -> Dict[int, bool]:
    """计算每个节点是否位于人工修改节点（is_manual）及其后续子树范围内。

    用于决定连接线/边框颜色：从某个人工修改节点开始，其自身及所有后续
    子节点都应使用副主题色，其余节点使用主题色。

    :param nodes: 节点数据列表
    :param edges: 边数据列表
    :return: 节点ID到「是否位于人工修改子树内」的映射
    """
    node_by_id = {n["node_id"]: n for n in nodes}
    parent_of = {e["target"]: e["source"] for e in edges}

    def _is_in_manual_branch(nid: int) -> bool:
        cur = nid
        while True:
            if node_by_id.get(cur, {}).get("is_manual"):
                return True
            if cur not in parent_of:
                return False
            cur = parent_of[cur]

    return {n["node_id"]: _is_in_manual_branch(n["node_id"]) for n in nodes}


# ============================================================================
# AntV 节点样式定义
# ============================================================================


class _AntVNodeStyle:
    """AntV G6 风格的节点样式生成器。"""

    @staticmethod
    def card_style(node: Dict[str, Any], fill_color: str) -> Dict[str, Any]:
        is_leaf = node["is_leaf"]
        is_manual = node["is_manual"]

        if is_manual:
            border_color = _COLOR_SECONDARY
            stroke_w = 2.5
        elif is_leaf:
            border_color = _COLOR_BORDER
            stroke_w = _NODE_STROKE_WIDTH
        else:
            border_color = _COLOR_PRIMARY
            stroke_w = _NODE_STROKE_WIDTH

        return {
            "width": _NODE_W_INCH,
            "height": _NODE_H_INCH,
            "fill": fill_color,
            "stroke": border_color,
            "linewidth": stroke_w,
        }


# ============================================================================
# 布局算法（Reingold-Tilford 风格，适配 AntV 层级树）
# ============================================================================


def _reingold_tilford_layout(
    nodes: List[Dict[str, Any]],
    edges: List[Dict[str, Any]],
    node_width_override: Optional[float] = None,
    node_height_override: Optional[float] = None,
) -> Dict[int, Tuple[float, float]]:
    """简化版 Reingold-Tilford 树布局算法，计算每个节点的 (x, y) 坐标。

    AntV G6 风格的垂直布局：根节点在顶部，子节点向下延伸。
    自底向上计算每个节点子树所需的水平宽度，再自顶向下分配坐标，
    保证每个父节点都精确位于其所有子节点水平范围的正中间（递归地对每一层都成立），
    且兄弟子树之间不会重叠。

    :param nodes: 节点数据列表
    :param edges: 边数据列表
    :param node_width_override: 全局节点宽度覆盖值（可选，所有节点统一宽度，缺省使用默认宽度）
    :return: 节点ID到坐标的映射 {node_id: (x, y)}
    """
    n_nodes = len(nodes)
    if n_nodes == 0:
        return {}

    # 构建父子关系（children 按边的原始顺序排列，即 "<=" 分支在前，">" 分支在后）
    children: Dict[int, List[int]] = {n["node_id"]: [] for n in nodes}
    parent: Dict[int, int] = {}
    for edge in edges:
        src = edge["source"]
        tgt = edge["target"]
        children[src].append(tgt)
        parent[tgt] = src

    # 根节点
    root = 0
    for n in nodes:
        nid = n["node_id"]
        if nid not in parent:
            root = nid
            break

    # 确定节点宽度：优先使用 node_width_override（全树统一），否则使用默认值
    def get_node_width(nid: int) -> float:
        if node_width_override is not None:
            return node_width_override
        return _NODE_W_INCH

    height_step = (node_height_override or _NODE_H_INCH) + _NODE_GAP_Y

    # 第一步：自底向上递归计算每个节点子树所需的水平宽度
    # （子树宽度 = 自身宽度 与 「所有子节点子树宽度之和 + 子节点间间距」 取较大值）
    subtree_width: Dict[int, float] = {}

    def compute_subtree_width(nid: int) -> float:
        kids = children.get(nid, [])
        own_w = get_node_width(nid)
        if not kids:
            w = own_w
        else:
            kids_w = sum(compute_subtree_width(c) for c in kids) + _NODE_GAP_X * (len(kids) - 1)
            w = max(own_w, kids_w)
        subtree_width[nid] = w
        return w

    compute_subtree_width(root)

    # 第二步：自顶向下分配坐标——每个节点的子节点在其分配到的子树宽度范围内
    # 居中排列，从而保证父节点始终位于子节点水平范围的正中间
    coords: Dict[int, Tuple[float, float]] = {}

    def assign(nid: int, x_center: float, depth: int) -> None:
        coords[nid] = (x_center, -depth * height_step)
        kids = children.get(nid, [])
        if not kids:
            return
        total_w = sum(subtree_width[c] for c in kids) + _NODE_GAP_X * (len(kids) - 1)
        x_offset = x_center - total_w / 2
        for c in kids:
            cw = subtree_width[c]
            assign(c, x_offset + cw / 2, depth + 1)
            x_offset += cw + _NODE_GAP_X

    assign(root, 0.0, 0)
    return coords


# ============================================================================
# matplotlib 渲染器
# ============================================================================


def plot_tree_matplotlib(
    tree_obj: Any,
    figsize: Tuple[float, float] = (18, 12),
    dpi: int = 150,
    save: Optional[str] = None,
    title: str = "",
    show_stats: bool = True,
    show_gini: bool = True,
    node_color_scheme: str = "risk",  # "risk" | "depth"
    feature_names: Optional[List[str]] = None,
) -> plt.Figure:
    """使用 matplotlib 绘制 AntV G6 风格的决策树。

    **AntV G6 风格特点** ：

    - 卡片式节点：圆角矩形，内含标题、统计信息

    - 平滑曲线连线：子节点从父节点底部中点出发

    - 颜色语义：按坏账率从浅蓝→浅红渐变

    **参数**

    :param tree_obj: ManualTreeExtractor 或 sklearn DecisionTreeClassifier
    :type tree_obj: Any
    :param figsize: 默认值为 ``(18, 12)`` 。初始画布大小（宽, 高），单位英寸；实际画布会按节点统一宽度/树形结构
        自动重新计算并覆盖该值，以保证 1 个数据坐标单位严格等于 1 inch（否则节点框
        与文字字号的相对比例会被意外缩放，导致文字溢出节点）

    :type figsize: Tuple[float, float]
    :param dpi: 默认值为 ``150`` 。图像分辨率
    :type dpi: int
    :param save: 保存路径（如 'tree.png'），如传入路径中有文件夹不存在，会自动创建，默认 None
    :type save: Optional[str]
    :param title: 默认值为 ``''`` 。图表标题
    :type title: str
    :param show_stats: 默认值为 ``True`` 。是否显示节点统计信息（样本数、坏账率等）
    :type show_stats: bool
    :param show_gini: 默认值为 ``True`` 。是否显示 Gini 不纯度
    :type show_gini: bool
    :param node_color_scheme: 默认值为 ``'risk'`` 。配色方案，'risk'=按坏账率，'depth'=按深度
    :type node_color_scheme: str
    :return: matplotlib Figure 对象

    **参考样例**

    >>> fig = plot_tree_matplotlib(ext, figsize=(20, 14), dpi=200)
    >>> plt.show()
    >>> fig.savefig('tree.png', dpi=200, bbox_inches='tight')

    :param feature_names: 按训练列顺序提供的特征名序列，用于还原 sklearn 树节点的字段名称。 默认 ``None``。
    """
    font = FontProperties(fname=get_bundled_font_path())
    # 提取树数据（feature_names 仅对 sklearn 树有效，ManualTreeExtractor 自行读取）
    tree_data = _extract_tree_data(tree_obj, feature_names=feature_names)
    nodes = tree_data["nodes"]
    edges = tree_data["edges"]

    if not nodes:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "树为空或未拟合", ha="center", va="center", fontproperties=font, fontsize=14)
        ax.axis("off")
        return fig

    # 创建图形（后续会根据布局更新坐标范围）
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ax.set_facecolor("#FAFBFF")
    fig.patch.set_facecolor("#FAFBFF")

    # 动态色阶：低风险→浅蓝，整体坏账率附近→浅蓝白，高风险→浅粉红
    all_br = [n["bad_rate"] for n in nodes]
    min_br = min(all_br)
    max_br = max(all_br)
    gradient_stops = _build_gradient_stops(min_br, max_br, center_br=tree_data["overall_bad_rate"])

    # 为每个节点计算填充色
    node_fill_colors: Dict[int, str] = {}
    for n in nodes:
        node_fill_colors[n["node_id"]] = _compute_fill_color(n["bad_rate"], gradient_stops)

    # ============================================================
    # 全树统一节点宽度 + 标题行换行 + padding 计算
    # ============================================================
    # 固定参数（内容字体与标题字体保持一致大小）
    FONT_TITLE = 10
    FONT_BODY = FONT_TITLE
    CONTENT_LINES = max(5, max(len(_tree_metric_rows(node)) for node in nodes))

    # 圆徽章参数（单位：inch）
    BADGE_R = 0.16
    BADGE_DIAM = BADGE_R * 2  # = 0.32
    BADGE_MARGIN = 0.05  # 徽章与标题栏边框之间的留白，避免徽章与边框刚好相切

    # 单行标题高度 = 徽章直径 + 上下留白，保证徽章上下与标题栏边缘之间留有间隙
    TITLE_H = BADGE_DIAM + 2 * BADGE_MARGIN

    # 标题行左右 padding：
    # 左侧 = 边框留白 + 圆徽章直径 + 徽章与文字间距，徽章不贴边、条件文本不与徽章重叠；
    # 右侧采用相同宽度，使条件文本在节点内整体居中（视觉对称）
    TITLE_PAD_LEFT = BADGE_MARGIN + BADGE_DIAM + BADGE_MARGIN
    TITLE_PAD_RIGHT = TITLE_PAD_LEFT

    NODE_W_MIN = 2.0  # 节点宽度下限（inch）
    NODE_W_MAX = 5.0  # 节点宽度上限（inch），防止单个超长特征名把节点撑得过宽

    # 第一步：测量全树每个节点标题内容（分裂条件 / "叶子节点"）的单行宽度，
    # 取全树最大值作为统一节点宽度的依据（含上限），保证所有节点等宽、整齐排列
    title_font_size = FONT_TITLE
    node_id_to_idx: Dict[int, int] = {}  # 节点ID到nodes列表索引的映射
    max_content_w = 0.0

    for idx, node in enumerate(nodes):
        node_id_to_idx[node["node_id"]] = idx
        if node["is_leaf"]:
            content_w = _measure_text_width("叶子节点", title_font_size, "bold")
        else:
            content_w = _measure_text_width(node["condition"], title_font_size, "bold", use_tex=True)
        max_content_w = max(max_content_w, content_w)

    # 第二步：全树统一节点宽度 = 最大内容宽度 + 左右 padding，并裁剪到 [下限, 上限]
    uniform_node_w = min(max(max_content_w + TITLE_PAD_LEFT + TITLE_PAD_RIGHT, NODE_W_MIN), NODE_W_MAX)

    # 第三步：基于统一宽度对应的可用文本区域，对每个分裂节点的条件文本换行
    # （仅当条件文本宽度超过上限对应的可用宽度时才会真正换行为多行）
    available_w = uniform_node_w - TITLE_PAD_LEFT - TITLE_PAD_RIGHT
    cond_lines: List[List[str]] = []  # 每个节点换行后的行列表
    for idx, node in enumerate(nodes):
        if node["is_leaf"]:
            cond_lines.append([])
        else:
            wrapped = _wrap_condition_text(node["condition"], available_w, title_font_size)
            cond_lines.append(wrapped)

    # Reingold-Tilford 布局（全树统一节点宽度）
    max_card_height = TITLE_H + 0.08 + CONTENT_LINES * 0.28 + max(0, max(map(len, cond_lines)) - 1) * TITLE_H
    coords = _reingold_tilford_layout(
        nodes,
        edges,
        node_width_override=uniform_node_w,
        node_height_override=max_card_height if any("metric_rows" in node for node in nodes) else None,
    )
    if not coords:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "布局计算失败", ha="center", va="center", fontproperties=font, fontsize=14)
        ax.axis("off")
        return fig

    # ============================================================
    # 绘制边和节点的参数预计算
    # ============================================================
    # 内容区起始 y（从标题行底部往上，减去额外标题行高度）
    # 额外标题行高度 = (n_lines - 1) * TITLE_H
    CONTENT_START_Y_OFFSET = TITLE_H + 0.08  # 标题行底部 + padding

    # 每个节点是否位于人工修改节点（is_manual）及其后续子树范围内，
    # 用于决定连接线颜色
    manual_branch = _compute_manual_branch_flags(nodes, edges)

    # ============================================================
    # 绘制边（直线连接 + 主题色，人工修改节点及其后续子树统一换为副主题色）
    # ============================================================
    ROOT_ID = 0
    for edge in edges:
        src_id = edge["source"]
        tgt_id = edge["target"]
        x1, y1 = coords[src_id]
        x2, y2 = coords[tgt_id]

        # 获取节点的高度（需要计算标题行数）
        src_idx = node_id_to_idx[src_id]
        src_n_title_lines = len(cond_lines[src_idx])
        src_extra_title_h = max(0, (src_n_title_lines - 1)) * TITLE_H
        src_total_node_h = CONTENT_START_Y_OFFSET + CONTENT_LINES * 0.28 + src_extra_title_h

        tgt_idx = node_id_to_idx[tgt_id]
        tgt_n_title_lines = len(cond_lines[tgt_idx])
        tgt_extra_title_h = max(0, (tgt_n_title_lines - 1)) * TITLE_H
        tgt_total_node_h = CONTENT_START_Y_OFFSET + CONTENT_LINES * 0.28 + tgt_extra_title_h

        label_text = edge["label"]
        # 连接线颜色统一为主题色；若该边位于人工修改节点（is_manual）及其
        # 后续子树范围内，则从该节点开始的所有连接线统一换为副主题色
        edge_color = _COLOR_SECONDARY if manual_branch.get(src_id) else _COLOR_PRIMARY

        # 直线连接：从父节点底边中点 → 子节点顶边中点
        ax.plot(
            [x1, x2],
            [y1 - src_total_node_h / 2, y2 + tgt_total_node_h / 2],
            color=edge_color,
            linewidth=2.0,
            zorder=1,
        )

        # 边标签：放在线段中点，非根节点边字号更小
        fraction = edge.get("label_pos", 0.5)
        mid_x = x1 + (x2 - x1) * fraction
        mid_y = (y1 - src_total_node_h / 2) * (1 - fraction) + (y2 + tgt_total_node_h / 2) * fraction
        label_bg = "#FFF1F0" if manual_branch.get(src_id) else "#E8F0FF"
        is_root_edge = src_id == ROOT_ID
        label_fontsize = 9 if is_root_edge else 8
        label_pad = 0.2 if is_root_edge else 0.12
        bbox_props = dict(
            boxstyle=f"square,pad={label_pad}",
            facecolor=label_bg,
            edgecolor=edge_color,
            linewidth=1.2,
        )
        ax.text(
            mid_x,
            mid_y,
            "\n".join(_wrap_condition_text(label_text, uniform_node_w * 0.9, label_fontsize)),
            ha="center",
            va="center",
            fontproperties=font,
            fontsize=label_fontsize,
            fontweight="bold",
            color=edge_color,
            bbox=bbox_props,
            zorder=3,
        )

    # ============================================================
    # 绘制节点
    # ============================================================
    node_id_to_total_h: Dict[int, float] = {}  # 记录每个节点的实际高度，供后续画布尺寸计算复用
    for idx, node in enumerate(nodes):
        nid = node["node_id"]
        node_w = uniform_node_w
        x, y = coords[nid]
        is_leaf = node["is_leaf"]
        is_manual = node["is_manual"]
        fill_color = node_fill_colors[nid]
        n_title_lines = len(cond_lines[idx])
        extra_title_h = max(0, (n_title_lines - 1)) * TITLE_H
        total_title_h = TITLE_H + extra_title_h

        # 边框颜色
        if is_manual:
            edge_color = _COLOR_SECONDARY
            lw = 2.5
        elif is_leaf:
            edge_color = _COLOR_BORDER
            lw = 1.5
        else:
            edge_color = _COLOR_PRIMARY
            lw = 1.5

        # 节点高度 = 内容区 + 总标题高度
        total_node_h = CONTENT_START_Y_OFFSET + CONTENT_LINES * 0.28 + extra_title_h
        node_id_to_total_h[nid] = total_node_h

        # 画节点矩形（动态宽高）
        rect = plt.Rectangle(
            (x - node_w / 2, y - total_node_h / 2),
            node_w,
            total_node_h,
            linewidth=lw,
            edgecolor=edge_color,
            facecolor=fill_color,
            zorder=2,
        )
        ax.add_patch(rect)

        # ========== 标题行背景 ==========
        title_bar_y_top = y + total_node_h / 2
        title_bar_y_bottom = title_bar_y_top - total_title_h

        title_bg_color = edge_color if is_manual else (edge_color if not is_leaf else "#4B5563")
        title_bar = plt.Rectangle(
            (x - node_w / 2, title_bar_y_bottom),
            node_w,
            total_title_h,
            linewidth=0,
            facecolor=title_bg_color,
            zorder=3,
        )
        ax.add_patch(title_bar)

        # ========== 圆形徽章（节点编号）==========
        # 徽章放置在左侧 padding 区域内，与节点左边框、标题栏上下边缘均留有
        # BADGE_MARGIN 的间隙（不与边框相切），右侧与条件文本区域之间也留有同样间隙
        badge_y_center = (title_bar_y_top + title_bar_y_bottom) / 2
        badge_x = x - node_w / 2 + BADGE_MARGIN + BADGE_R
        badge_bg = "#FFFFFF" if not is_manual else _COLOR_MANUAL_BADGE
        circle = plt.Circle((badge_x, badge_y_center), BADGE_R, color=badge_bg, zorder=4)
        ax.add_patch(circle)
        ax.text(
            badge_x,
            badge_y_center,
            f"{nid}",
            ha="center",
            va="center",
            fontproperties=font,
            fontsize=FONT_TITLE - 1,
            fontweight="bold",
            color=title_bg_color,
            zorder=5,
        )

        # ========== 标题行文字（条件文本，含多行）==========
        # 条件文本区域：从徽章右边到节点右边
        cond_text_left = x - node_w / 2 + TITLE_PAD_LEFT
        cond_text_right = x + node_w / 2 - TITLE_PAD_RIGHT
        cond_text_center_x = (cond_text_left + cond_text_right) / 2

        if is_leaf:
            title_lines = ["叶子节点"]
        else:
            title_lines = cond_lines[idx]

        if len(title_lines) == 1:
            # 单行：居中
            ax.text(
                cond_text_center_x,
                badge_y_center,
                _tex_label(title_lines[0]),
                ha="center",
                va="center",
                fontproperties=font,
                fontsize=FONT_TITLE,
                fontweight="bold",
                color="#FFFFFF",
                zorder=5,
            )
        else:
            # 多行：从上到下排列
            line_h = TITLE_H
            top_y = title_bar_y_top - line_h / 2
            for li, line_text in enumerate(title_lines):
                line_y = top_y - li * line_h
                ax.text(
                    cond_text_center_x,
                    line_y,
                    _tex_label(line_text),
                    ha="center",
                    va="center",
                    fontproperties=font,
                    fontsize=FONT_TITLE,
                    fontweight="bold",
                    color="#FFFFFF",
                    zorder=5,
                )

        # ========== 内容行（无表头两列表格：第一列右对齐，第二列左对齐） ==========
        content_top = title_bar_y_bottom
        content_bottom = y - total_node_h / 2 + 0.08
        row_step = (content_top - content_bottom) / CONTENT_LINES

        rows = _tree_metric_rows(node)

        COL_GAP = 0.08  # 两列之间的间距（inch）
        label_col_x = x - COL_GAP / 2  # 第一列（指标名）右边界
        value_col_x = x + COL_GAP / 2  # 第二列（指标值）左边界

        for i, (label, value) in enumerate(rows):
            ry = content_top - row_step * (i + 0.5)
            ax.text(
                label_col_x,
                ry,
                label,
                ha="right",
                va="center",
                fontproperties=font,
                fontsize=FONT_BODY,
                color="#1D2129",
                zorder=4,
            )
            ax.text(
                value_col_x,
                ry,
                value,
                ha="left",
                va="center",
                fontproperties=font,
                fontsize=FONT_BODY,
                color="#1D2129",
                zorder=4,
            )

    # ============================================================
    # 按内容真实尺寸设置画布大小（而非沿用传入的 figsize）
    # ============================================================
    # 整个布局都是按照「1 个数据坐标单位 = 1 inch」计算节点宽高/padding/徽章半径的。
    # 如果直接用传入的 figsize 配合 ax.set_aspect("equal")，
    # 一旦树的实际数据宽高比与 figsize 的宽高比不一致，matplotlib 会整体缩放
    # 数据坐标系以适配画布（即 1 单位 != 1 inch 了）；但文字字号是物理绝对大小，
    # 不会跟着缩放，于是节点框（随之缩小）就可能比文字还窄，导致文字溢出/与徽章重叠。
    # 因此这里改为：以内容的真实数据范围反推画布尺寸，强制保证 1 单位 = 1 inch。
    x_pad = uniform_node_w * 0.15
    y_pad = 0.3
    x_min = min(coords[nid][0] - uniform_node_w / 2 for nid in coords) - x_pad
    x_max = max(coords[nid][0] + uniform_node_w / 2 for nid in coords) + x_pad
    y_min = min(coords[nid][1] - node_id_to_total_h[nid] / 2 for nid in coords) - y_pad
    y_max = max(coords[nid][1] + node_id_to_total_h[nid] / 2 for nid in coords) + y_pad

    data_w = x_max - x_min
    data_h = y_max - y_min

    # 标题预留高度（图形坐标，不占用数据区域，因此不影响 1 单位 = 1 inch 的换算）
    title_margin = 0.7 if title else 0.0
    fig.set_size_inches(data_w, data_h + title_margin)

    # 主坐标区铺满整张画布的数据区域部分（顶部留给标题），从而让坐标轴的物理尺寸
    # 与 (data_w, data_h) 精确一致，set_aspect("equal") 不再需要做任何缩放
    axes_h_frac = data_h / (data_h + title_margin)
    ax.set_position([0.0, 0.0, 1.0, axes_h_frac])
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.axis("off")
    ax.set_aspect("equal")

    # 标题：用 figure 级别坐标绘制，与数据坐标轴的缩放彼此独立
    if title:
        fig.text(
            0.5,
            axes_h_frac + (1 - axes_h_frac) * 0.45,
            title,
            ha="center",
            va="center",
            fontproperties=font,
            fontsize=18,
            fontweight="bold",
            color=_COLOR_TEXT_DARK,
        )

    if save:
        save_dir = os.path.dirname(save)
        if save_dir and not os.path.exists(save_dir):
            os.makedirs(save_dir, exist_ok=True)
        fig.savefig(save, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())

    return fig


# ============================================================================
# pyecharts 渲染器（交互式 HTML）
# ============================================================================


def plot_tree_pyecharts(
    tree_obj: Any,
    figsize: Optional[Tuple[float, float]] = None,
    dpi: int = 100,
    title: str = "",
    width: Optional[str] = None,
    height: Optional[str] = None,
    save: Optional[str] = None,
    page_title: str = "决策树可视化",
    feature_names: Optional[List[str]] = None,
) -> Any:
    """使用 pyecharts 绘制 AntV G6 风格的交互式决策树。

    **交互功能** ：

    - 鼠标悬停 tooltip 显示节点详细信息

    - 支持缩放和平移

    - 可导出为 HTML

    **参数**

    :param tree_obj: ManualTreeExtractor 或 sklearn DecisionTreeClassifier
    :type tree_obj: Any
    :param figsize: 画布尺寸（宽, 高），单位英寸（与  :func:`plot_tree_matplotlib`  同名参数
        对齐）；最终像素 = figsize × dpi。默认 None 时回退到默认画布 1400×900 px

    :type figsize: Optional[Tuple[float, float]]
    :param dpi: 每英寸像素数，与 figsize 配合换算画布像素尺寸，默认 100
    :type dpi: int
    :param title: 默认值为 ``''`` 。图表标题
    :type title: str
    :param width: 默认值为 ``None`` 。画布宽度（CSS 格式，如 '1400px'）；显式给出时优先于 figsize/dpi
    :type width: Optional[str]
    :param height: 默认值为 ``None`` 。画布高度（CSS 格式）；显式给出时优先于 figsize/dpi
    :type height: Optional[str]
    :param save: 保存路径（如 'tree.html'），如传入路径中有文件夹不存在，会自动创建，默认 None
    :type save: Optional[str]
    :param page_title: 默认值为 ``'决策树可视化'`` 。HTML 页面标题
    :type page_title: str
    :return: pyecharts Graph 对象

    **参考样例**

    >>> chart = plot_tree_pyecharts(ext, figsize=(14, 9))
    >>> chart.render('tree.html')
    >>> chart.render_notebook()  # 在 Jupyter 中直接显示

    :param feature_names: 按训练列顺序提供的特征名序列，用于还原 sklearn 树节点的字段名称。 默认 ``None``。
    """
    try:
        from pyecharts import options as opts
        from pyecharts.charts import Graph
    except ImportError:
        raise ImportError("需要安装 pyecharts: pip install pyecharts\n" "pyecharts 用于生成交互式 HTML 决策树图")

    # 画布尺寸：显式 width/height（CSS）优先；否则由 figsize×dpi 换算像素；
    # 二者都未给出时回退到默认 1400×900 px（与 :func:`plot_tree_matplotlib` 的
    # figsize/dpi 命名保持一致，便于三种后端统一传参）
    if width is None:
        width = f"{int(figsize[0] * dpi)}px" if figsize else "1400px"
    if height is None:
        height = f"{int(figsize[1] * dpi)}px" if figsize else "900px"

    # 提取树数据（feature_names 仅对 sklearn 树有效，ManualTreeExtractor 自行读取）
    tree_data = _extract_tree_data(tree_obj, feature_names=feature_names)
    nodes = tree_data["nodes"]
    edges = tree_data["edges"]

    # 动态色阶：从实际节点坏账率区间生成
    all_br = [n["bad_rate"] for n in nodes]
    min_br = min(all_br)
    max_br = max(all_br)
    gradient_stops = _build_gradient_stops(min_br, max_br, center_br=tree_data["overall_bad_rate"])
    node_fill_colors: Dict[int, str] = {n["node_id"]: _compute_fill_color(n["bad_rate"], gradient_stops) for n in nodes}

    if not nodes:
        from pyecharts.charts import Bar

        bar = Bar()
        bar.set_global_opts(title_opts=opts.TitleOpts(title="树为空或未拟合"))
        return bar

    # Reingold-Tilford 布局（根节点 y=0，子节点 y<0）
    # pyecharts y轴向上，negate y 使根节点位于顶部
    coords = _reingold_tilford_layout(nodes, edges)

    # 构建 pyecharts 节点
    graph_nodes = []
    for node in nodes:
        nid = node["node_id"]
        x, y = coords.get(nid, (0, 0))
        # negate y：根节点(0) → 顶部，子节点(负) → 底部
        x_float, y_float = float(x), float(-y)

        is_leaf = node["is_leaf"]
        is_manual = node["is_manual"]
        fill = node_fill_colors[nid]
        bad_rate = node["bad_rate"]
        n_samples = node["n_samples"]
        good = node["good_count"]
        bad = node["bad_count"]

        # AntV 风格颜色
        if is_manual:
            border_color = _COLOR_SECONDARY  # #F76E6C
        elif is_leaf:
            if bad_rate < 0.1:
                border_color = _COLOR_SUCCESS
            elif bad_rate < 0.3:
                border_color = _COLOR_WARNING
            else:
                border_color = _COLOR_DANGER
        else:
            border_color = _COLOR_PRIMARY

        # 节点标题
        title_text = node["title"]
        if is_leaf and node["class_label"]:
            title_text += f" [{node['class_label']}]"

        # tooltip 内容（AntV 风格）
        _tip_color = _COLOR_DANGER if bad_rate > 0.3 else (_COLOR_WARNING if bad_rate > 0.1 else _COLOR_SUCCESS)
        _gini_line = f"<b>Gini:</b> {node['gini']:.4f}<br/>" if not is_leaf else ""
        _manual_line = "<span style='color:#F76E6C'>★ 人工分裂节点</span>" if is_manual else ""
        tooltip = "<div style='font-family:Arial,sans-serif;font-size:12px;'>" f"<b style='color:#1D2129'>{title_text}</b><br/>" "<hr style='margin:4px 0'/>" f"<b>条件:</b> {node['condition']}<br/>" f"<b>样本总数:</b> {n_samples:,} ({node['sample_pct']:.1%})<br/>" f"<b>好样本数:</b> {good:,}<br/>" f"<b>坏样本数:</b> {bad:,}<br/>" f"<b>坏样本率:</b> <span style='color:{_tip_color};font-weight:bold'>{bad_rate:.2%}</span><br/>" f"{_gini_line}{_manual_line}</div>"
        if "metric_rows" in node:
            tooltip = "<br/>".join(f"{html.escape(str(k))}: {html.escape(str(v))}" for k, v in _tree_metric_rows(node))

        # 节点大小（叶子节点稍大）
        node_size = 60 if is_leaf else 50

        graph_nodes.append(
            opts.GraphNode(
                name=str(nid),
                x=x_float,
                y=y_float,
                symbol_size=node_size,
                itemstyle_opts=opts.ItemStyleOpts(
                    color=fill,
                    border_color=border_color,
                    border_width=2.5 if is_manual else 1.5,
                ),
                label_opts=opts.LabelOpts(
                    formatter=node["condition"] + "\n" + "\n".join(f"{k}: {v}" for k, v in _tree_metric_rows(node)),
                    font_size=7,
                    color="#1D2129",
                ),
                tooltip_opts=opts.TooltipOpts(
                    trigger_on="mousemove",
                    background_color="#FFFFFF",
                    border_color="#E8ECFF",
                    border_width=1,
                    textstyle_opts=opts.TextStyleOpts(color="#1D2129"),
                    formatter=tooltip,
                ),
            )
        )

    # 构建 pyecharts 边（贝塞尔曲线 + 主题色 + 所有边显示分支标签）
    graph_edges = []
    manual_branch = _compute_manual_branch_flags(nodes, edges)
    ROOT_ID = "0"
    for edge in edges:
        label_text = edge["label"]
        edge_color = _COLOR_SECONDARY if manual_branch.get(edge["source"]) else _COLOR_PRIMARY
        is_root_edge = str(edge["source"]) == ROOT_ID

        graph_edges.append(
            opts.GraphLink(
                source=str(edge["source"]),
                target=str(edge["target"]),
                linestyle_opts=opts.LineStyleOpts(
                    color=edge_color,
                    width=2.5,
                    opacity=0.85,
                    curve=0.0,  # 直线连接
                ),
                label_opts=opts.LabelOpts(
                    formatter=edge["label"],
                    font_size=9 if is_root_edge else 8,
                    font_weight="bold",
                    color=edge_color,
                    background_color=("#E8F0FF" if label_text == "<=" else "#FFF1F0"),
                    border_color=edge_color,
                    border_width=1.0,
                    border_radius=3,
                    padding=2,
                    position="middle",
                    is_show=True,
                ),
            )
        )

    # 构建 Graph（标题可有可无）
    base_opts = opts.InitOpts(
        width=width,
        height=height,
        page_title=page_title,
        renderer="canvas",
    )
    if title:
        graph = Graph(base_opts)
        graph.add(
            series_name="决策树",
            nodes=graph_nodes,
            links=graph_edges,
            layout="none",
            is_roam=True,
            edge_symbol=["circle", "arrow"],
            edge_symbol_size=6,
        )
        graph.set_colors([_COLOR_PRIMARY, _COLOR_SECONDARY, _COLOR_ACCENT, _COLOR_WARNING, _COLOR_DANGER])
        graph.set_global_opts(
            title_opts=opts.TitleOpts(
                title=title,
                subtitle="AntV G6 风格 · 卡片式决策树可视化",
                pos_left="center",
                title_textstyle_opts=opts.TextStyleOpts(font_size=16, font_weight="bold", color="#1D2129"),
                subtitle_textstyle_opts=opts.TextStyleOpts(font_size=11, color="#86909C"),
            ),
            tooltip_opts=opts.TooltipOpts(
                trigger_on="mousemove",
                background_color="#FFFFFF",
                border_color="#E8ECFF",
                textstyle_opts=opts.TextStyleOpts(color="#1D2129"),
            ),
            legend_opts=opts.LegendOpts(
                is_show=True,
                pos_left="right",
                pos_top="top",
                orient="vertical",
                textstyle_opts=opts.TextStyleOpts(color="#4B5563", font_size=10),
            ),
            toolbox_opts=opts.ToolboxOpts(
                is_show=True,
                pos_left="right",
                pos_bottom="bottom",
                feature=opts.ToolBoxFeatureOpts(
                    save_as_image=opts.ToolBoxFeatureSaveAsImageOpts(
                        is_show=True,
                        type_="png",
                        name="决策树",
                        pixel_ratio=2,
                    ),
                    data_zoom=opts.ToolBoxFeatureDataZoomOpts(is_show=True),
                    restore=opts.ToolBoxFeatureRestoreOpts(is_show=True),
                ),
            ),
            xaxis_opts=opts.AxisOpts(is_show=False),
            yaxis_opts=opts.AxisOpts(is_show=False),
        )
    else:
        graph = Graph(base_opts)
        graph.add(
            series_name="决策树",
            nodes=graph_nodes,
            links=graph_edges,
            layout="none",
            is_roam=True,
            edge_symbol=["circle", "arrow"],
            edge_symbol_size=6,
        )
        graph.set_colors([_COLOR_PRIMARY, _COLOR_SECONDARY, _COLOR_ACCENT, _COLOR_WARNING, _COLOR_DANGER])
        graph.set_global_opts(
            tooltip_opts=opts.TooltipOpts(
                trigger_on="mousemove",
                background_color="#FFFFFF",
                border_color="#E8ECFF",
                textstyle_opts=opts.TextStyleOpts(color="#1D2129"),
            ),
            legend_opts=opts.LegendOpts(
                is_show=True,
                pos_left="right",
                pos_top="top",
                orient="vertical",
                textstyle_opts=opts.TextStyleOpts(color="#4B5563", font_size=10),
            ),
            toolbox_opts=opts.ToolboxOpts(
                is_show=True,
                pos_left="right",
                pos_bottom="bottom",
                feature=opts.ToolBoxFeatureOpts(
                    save_as_image=opts.ToolBoxFeatureSaveAsImageOpts(
                        is_show=True,
                        type_="png",
                        name="决策树",
                        pixel_ratio=2,
                    ),
                    data_zoom=opts.ToolBoxFeatureDataZoomOpts(is_show=True),
                    restore=opts.ToolBoxFeatureRestoreOpts(is_show=True),
                ),
            ),
            xaxis_opts=opts.AxisOpts(is_show=False),
            yaxis_opts=opts.AxisOpts(is_show=False),
        )
    chart = graph

    if save:
        save_dir = os.path.dirname(save)
        if save_dir and not os.path.exists(save_dir):
            os.makedirs(save_dir, exist_ok=True)
        chart.render(save)

    return chart


# ============================================================================
# graphviz 渲染器（高质量矢量图）
# ============================================================================


def plot_tree_graphviz(
    tree_obj: Any,
    figsize: Optional[Tuple[float, float]] = None,
    dpi: int = 150,
    save: Optional[str] = None,
    title: str = "",
    feature_names: Optional[List[str]] = None,
) -> Any:
    """使用 graphviz 绘制 AntV G6 风格的高质量决策树。

    样式与实现参考  :func:`plot_tree_matplotlib` ：圆形节点徽章 + 主题色标题栏 +
    无表头两列指标表格，全树统一节点宽度（含上限，超长切分条件自动换行），
    人工修改节点（is_manual）使用副主题色边框/标题/徽章，自其向下的连接线
    也统一换为副主题色。卡片采用与  :func:`plot_tree_matplotlib`  一致的直角矩形。

    **特点** ：

    - 高质量矢量图（SVG/PDF/PNG）

    - 支持中文

    - 适合嵌入报告

    **参数**

    :param tree_obj: ManualTreeExtractor 或 sklearn DecisionTreeClassifier
    :type tree_obj: Any
    :param figsize: 输出图像最大尺寸（宽, 高），单位英寸；graphviz 会在保持纵横比的
        前提下将整张图缩放到不超过该尺寸（与  :func:`plot_tree_matplotlib`  同名参数
        含义对齐）。默认 None 表示按内容自然尺寸输出（不缩放）

    :type figsize: Optional[Tuple[float, float]]
    :param dpi: 图像分辨率（每英寸像素数），用于控制位图（png 等）输出的像素大小，
        默认 150。配合 figsize 可灵活控制最终图片大小

    :type dpi: int
    :param save: 保存路径（如 'tree.png' / 'tree.pdf' / 'tree.svg'），渲染格式由文件名
        后缀自动推断；如传入路径中有文件夹不存在，会自动创建，默认 None

    :type save: Optional[str]
    :param title: 默认值为 ``''`` 。图表标题
    :type title: str
    :param feature_names: 默认值为 ``None`` 。特征名列表（sklearn clf 推荐传入）
    :type feature_names: Optional[List[str]]
    :return: graphviz.Source 对象

    **参考样例**

    >>> src = plot_tree_graphviz(ext, figsize=(12, 8), dpi=150, save='tree.pdf')
    """
    try:
        import graphviz
    except ImportError:
        raise ImportError("需要安装 graphviz: pip install graphviz")

    # 提取树数据
    tree_data = _extract_tree_data(tree_obj, feature_names)
    nodes = tree_data["nodes"]
    edges = tree_data["edges"]

    if not nodes:
        dot = graphviz.Digraph(comment=title)
        dot.node("empty", "树为空或未拟合", shape="box")
        return dot

    # 动态色阶 + 节点颜色
    all_br = [n["bad_rate"] for n in nodes]
    min_br = min(all_br)
    max_br = max(all_br)
    gradient_stops = _build_gradient_stops(min_br, max_br, center_br=tree_data["overall_bad_rate"])
    node_fill_colors: Dict[int, str] = {n["node_id"]: _compute_fill_color(n["bad_rate"], gradient_stops) for n in nodes}
    # 每个节点是否位于人工修改节点（is_manual）及其后续子树范围内，用于连接线配色
    manual_branch = _compute_manual_branch_flags(nodes, edges)

    # ============================================================
    # 全树统一节点宽度（含上限）+ 标题文本换行：与 plot_tree_matplotlib 一致，
    # 复用同一套文本测量/换行逻辑，保证两种渲染后端的排版规则一致
    # ============================================================
    TITLE_FONT_PT = 10
    BODY_FONT_PT = 9
    BADGE_DIAM_IN = 0.32  # 徽章直径（inch），与 plot_tree_matplotlib 的 BADGE_DIAM 一致
    BADGE_MARGIN_IN = 0.05
    TITLE_PAD_IN = BADGE_MARGIN_IN + BADGE_DIAM_IN + BADGE_MARGIN_IN  # 标题左右 padding
    NODE_W_MIN_IN = 2.0
    NODE_W_MAX_IN = 5.0
    PT_PER_INCH = 72

    # 与 _wrap_condition_text 内部测量方式保持一致（均按 use_tex=True 测量），
    # 否则两处测量口径不一致会导致即使是"全树最长"的那个条件，也会被
    # _wrap_condition_text 判定为超宽而换行
    max_content_w_in = 0.0
    for node in nodes:
        text = "叶子节点" if node["is_leaf"] else node["condition"]
        max_content_w_in = max(max_content_w_in, _measure_text_width(text, TITLE_FONT_PT, "bold", use_tex=True))

    uniform_w_in = min(max(max_content_w_in + 2 * TITLE_PAD_IN, NODE_W_MIN_IN), NODE_W_MAX_IN)
    uniform_w_pt = round(uniform_w_in * PT_PER_INCH)
    available_w_in = uniform_w_in - 2 * TITLE_PAD_IN
    badge_w_pt = round(BADGE_DIAM_IN * PT_PER_INCH)

    # 切分条件按统一宽度换行（超出上限对应可用宽度的条件会换为多行），
    # 叶子节点固定显示"叶子节点"
    title_html_by_id: Dict[int, str] = {}
    for node in nodes:
        if node["is_leaf"]:
            title_html_by_id[node["node_id"]] = "叶子节点"
        else:
            wrapped = _wrap_condition_text(node["condition"], available_w_in, TITLE_FONT_PT)
            title_html_by_id[node["node_id"]] = "<BR/>".join(html.escape(line) for line in wrapped)

    # 构建 DOT 图
    # figsize（英寸）→ graphviz 的 size 属性："w,h"（不加 "!" 时为「最大尺寸」，
    # graphviz 仅在图超出该尺寸时按比例缩小，从而控制最终图片不致过大）；
    # dpi 控制位图分辨率，二者共同决定输出像素尺寸
    size_attr = f' size="{figsize[0]},{figsize[1]}"' if figsize else ""
    dot_lines: List[str] = []
    dot_lines.append("digraph Tree {")
    dot_lines.append(f"    // {title}")
    dot_lines.append(f'    graph [ranksep=0.6, nodesep=0.35, splines=line, bgcolor="#FAFBFF", pad=0.5, dpi={dpi}{size_attr}, concentrate=false];')
    # shape=plaintext：完全由 HTML-like label 自行定义节点外观，避免节点自身的
    # 形状尺寸算法与 label 内嵌套表格的尺寸算法相互干扰（二者叠加会把徽章单元格
    # 异常拉宽），卡片边框改为在 label 的最外层 <TABLE> 上通过 BORDER/COLOR 绘制
    dot_lines.append("    node [shape=plaintext, fontname=helvetica, margin=0];")
    dot_lines.append("    edge [fontname=helvetica, arrowsize=0, penwidth=1.5, arrowhead=none];")

    for node in nodes:
        nid = node["node_id"]
        is_leaf = node["is_leaf"]
        is_manual = node["is_manual"]
        fill_color = node_fill_colors[nid]

        # 标题栏/徽章/边框配色：与 plot_tree_matplotlib 的 title_bg_color、
        # badge_bg、edge_color 逻辑保持一致
        if is_manual:
            theme_color = _COLOR_SECONDARY
            badge_bg = _COLOR_MANUAL_BADGE
            border_color = _COLOR_SECONDARY
            border_w = 2
        elif is_leaf:
            theme_color = "#4B5563"
            badge_bg = "#FFFFFF"
            border_color = _COLOR_BORDER
            border_w = 1
        else:
            theme_color = _COLOR_PRIMARY
            badge_bg = "#FFFFFF"
            border_color = _COLOR_PRIMARY
            border_w = 1

        # 无表头两列指标表格：第一列（指标名）右对齐，第二列（指标值）左对齐，
        # 内容、顺序与 plot_tree_matplotlib 完全一致
        metric_rows = _tree_metric_rows(node)
        rows_html = "".join(f"<TR>" f'<TD ALIGN="RIGHT"><FONT POINT-SIZE="{BODY_FONT_PT}" FACE="SimHei,Microsoft YaHei,Arial" COLOR="#1D2129">{html.escape(str(label))}</FONT></TD>' f'<TD ALIGN="LEFT"><FONT POINT-SIZE="{BODY_FONT_PT}" FACE="Arial" COLOR="#1D2129">{html.escape(str(value))}</FONT></TD>' f"</TR>" for label, value in metric_rows)

        # 卡片整体采用直角矩形（不加 STYLE="ROUNDED"），与 plot_tree_matplotlib 的
        # plt.Rectangle 直角节点风格一致（避免「外框圆角、内部矩形直角」的风格冲突）。
        # 徽章（节点编号）改为固定尺寸的圆形（FIXEDSIZE + ROUNDED + 等宽高），
        # 与 plot_tree_matplotlib 的 plt.Circle 圆形徽章一致——并在标题文字右侧追加
        # 一个主题色填充单元格（filler），吸收标题栏的多余宽度，避免徽章被拉宽。
        # 标题栏徽章与条件文本之间的间距用两个不换行空格（&#160;）实现，
        # 不再使用「POINT-SIZE=1 的空格占位单元格」——后者会触发 Pango 的
        # 「pango_cairo_show_layout: assertion 'PANGO_IS_LAYOUT (layout)' failed」告警
        badge_font_pt = TITLE_FONT_PT - 1
        label_html = (
            f'<TABLE BORDER="{border_w}" CELLBORDER="0" CELLSPACING="0" CELLPADDING="0" '
            f'WIDTH="{uniform_w_pt}" COLOR="{border_color}">'
            # 标题栏：徽章（节点编号）+ 切分条件，同一行，主题色背景。
            # 标题栏 TD 显式设置 WIDTH=uniform_w_pt，使其铺满全树统一宽度——
            # 因为 uniform_w_pt 基于 matplotlib 字体测量（偏大），graphviz/Pango 实际
            # 渲染同样文字更窄，若不强制铺满，标题/内容会缩在左侧、右侧留大片空白
            f'<TR><TD WIDTH="{uniform_w_pt}" BGCOLOR="{theme_color}" CELLPADDING="5">'
            f'<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0" CELLPADDING="0" WIDTH="{uniform_w_pt - 10}">'
            f"<TR>"
            f'<TD WIDTH="{badge_w_pt}" HEIGHT="{badge_w_pt}" FIXEDSIZE="TRUE" ALIGN="CENTER" VALIGN="MIDDLE" BGCOLOR="{badge_bg}" STYLE="ROUNDED">'
            f'<FONT POINT-SIZE="{badge_font_pt}" FACE="Arial" COLOR="{theme_color}"><B>{nid}</B></FONT>'
            f"</TD>"
            f'<TD ALIGN="LEFT" VALIGN="MIDDLE" BGCOLOR="{theme_color}">'
            f'<FONT POINT-SIZE="{TITLE_FONT_PT}" FACE="SimHei,Microsoft YaHei,Arial" COLOR="#FFFFFF"><B>&#160;&#160;{title_html_by_id[nid]}</B></FONT>'
            f"</TD>"
            # filler 单元格：主题色，吸收标题栏多余宽度，使徽章保持固定圆形尺寸
            f'<TD BGCOLOR="{theme_color}"></TD>'
            f"</TR>"
            f"</TABLE>"
            f"</TD></TR>"
            # 内容区：渐变色背景 + 无表头两列指标表格。同样显式设置 WIDTH=uniform_w_pt
            # 并 ALIGN=CENTER，使背景铺满整张卡片、指标表格在卡片内水平居中（与
            # plot_tree_matplotlib 的居中两列布局一致）
            f'<TR><TD WIDTH="{uniform_w_pt}" ALIGN="CENTER" BGCOLOR="{fill_color}">'
            f'<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0" CELLPADDING="4">'
            f"{rows_html}"
            f"</TABLE>"
            f"</TD></TR>"
            f"</TABLE>"
        )

        tooltip = json.dumps(f"{node['title']} | {node['condition']}", ensure_ascii=False)
        dot_lines.append(f"    {nid} [label=<{label_html}>, tooltip={tooltip}] ;")

    # 添加边（直线 + 无箭头 + 所有边显示分支标签；连接线统一为主题色，
    # 人工修改节点及其后续子树范围内的连接线统一换为副主题色）
    #
    # - 连接端点：用 graphviz 罗盘端口强制「父节点底边中点(:s) → 子节点顶边中点(:n)」，
    #   使所有连接线只从节点的正上方/正下方中央进出（而非从边角或两侧任意位置）
    # - 分支标签位置：标签框始终居中于连线中点，因此通过在标签文字一侧补空格来
    #   让可见符号偏离中点——「<=」(左分支) 右侧补空格 → 符号落在连线中点的左侧；
    #   「>」(右分支) 左侧补空格 → 符号落在连线中点的右侧
    ROOT_ID = 0
    LABEL_PAD = 8  # 分支标签的偏移空格数
    for edge in edges:
        label_text = edge["label"]
        is_root_edge = edge["source"] == ROOT_ID
        edge_color = _COLOR_SECONDARY if manual_branch.get(edge["source"]) else _COLOR_PRIMARY
        font_size = "10" if is_root_edge else "8"

        if label_text == "<=":
            label_str = label_text + " " * LABEL_PAD  # 右侧补空格 → 符号偏左
        else:
            label_str = " " * LABEL_PAD + label_text  # 左侧补空格 → 符号偏右

        dot_lines.append(f'    {edge["source"]}:s -> {edge["target"]}:n ' f'[label={json.dumps(label_str, ensure_ascii=False)}, fontcolor="{edge_color}", ' f'color="{edge_color}", style=solid, fontsize={font_size}] ;')

    dot_lines.append("}")

    dot_src = "\n".join(dot_lines)
    src = graphviz.Source(dot_src, engine="dot")

    if save:
        save_dir = os.path.dirname(save)
        if save_dir and not os.path.exists(save_dir):
            os.makedirs(save_dir, exist_ok=True)
        # 渲染格式通过 save 的文件后缀判断（与 plot_tree_matplotlib 的 save 约定一致），
        # 未带后缀时默认 'png'；graphviz 的 render() 会自动在文件名后追加 ".{format}"，
        # 所以这里需要先去掉 save 自带的后缀，否则会生成 "tree.png.png" 这种重复文件
        save_base, ext = os.path.splitext(save)
        fmt = ext[1:].lower() if ext else "png"
        if not save_base:
            save_base = save
        src.render(save_base, format=fmt, cleanup=True)

    return src


# ============================================================================
# 统一 API：DecisionTreeViz
# ============================================================================


class DecisionTreeViz:
    """AntV G6 风格决策树可视化器。

    支持 matplotlib / pyecharts / graphviz 三种渲染后端，
    统一 API 设计，按需切换。

    **参数**

    :param backend: 默认值为 ``'matplotlib'`` 。渲染后端，可选 'matplotlib' | 'pyecharts' | 'graphviz'

        - 'matplotlib': 纯 Python，无需额外依赖，适合快速预览

        - 'pyecharts': 交互式 HTML，支持 tooltip、缩放

        - 'graphviz': 高质量矢量图，适合报告嵌入

    :type backend: str
    :param feature_names: 默认值为 ``None`` 。特征名列表（当 tree_obj 为 sklearn clf 时需要）
    :type feature_names: Optional[List[str]]
    :param title: 默认值为 ``''`` 。图表标题
    :type title: str
    :param figsize: 默认值为 ``(18, 12)`` 。matplotlib 画布大小
    :type figsize: Tuple[float, float]
    :param dpi: 默认值为 ``240`` 。matplotlib 分辨率
    :type dpi: int

    **参考样例**

    >>> # matplotlib 快速预览
    >>> viz = DecisionTreeViz(backend='matplotlib')
    >>> fig = viz.plot(ext, save='tree.png')
    >>> plt.show()

    >>> # pyecharts 交互式
    >>> viz = DecisionTreeViz(backend='pyecharts')
    >>> chart = viz.plot(ext)
    >>> chart.render('tree.html')

    >>> # graphviz 高质量
    >>> viz = DecisionTreeViz(backend='graphviz')
    >>> src = viz.plot(ext, save='tree.pdf')
    """

    SUPPORTED_BACKENDS = ["matplotlib", "pyecharts", "graphviz"]

    def __init__(
        self,
        backend: str = "matplotlib",
        feature_names: Optional[List[str]] = None,
        title: str = "",
        figsize: Tuple[float, float] = (18, 12),
        dpi: int = 240,
        **kwargs,
    ):
        if backend not in self.SUPPORTED_BACKENDS:
            raise ValueError(f"不支持的后端 '{backend}'，可选: {self.SUPPORTED_BACKENDS}")
        self.backend = backend
        self.feature_names = feature_names
        self.title = title
        self.figsize = figsize
        self.dpi = dpi
        # 透传其他参数
        self._kwargs = kwargs
        self._last_tree_obj = None
        self._last_result = None

    def plot(
        self,
        tree_obj: Any,
        save: Optional[str] = None,
        title: Optional[str] = None,
        **kwargs,
    ) -> Any:
        """绘制决策树。

        :param tree_obj: ManualTreeExtractor 或 sklearn DecisionTreeClassifier
        :type tree_obj: Any
        :param save: 默认值为 ``None`` 。保存路径
        :type save: Optional[str]
        :param title: 默认值为 ``None`` 。图表标题（覆盖构造时的 title）
        :type title: Optional[str]
        :return: 渲染结果（matplotlib Figure / pyecharts Chart / graphviz Source）
        """
        self._last_tree_obj = tree_obj
        kw = {**self._kwargs, **kwargs}
        _title = title if title is not None else self.title

        if self.backend == "matplotlib":
            result = plot_tree_matplotlib(
                tree_obj,
                figsize=kw.pop("figsize", self.figsize),
                dpi=kw.pop("dpi", self.dpi),
                title=kw.pop("title", _title),
                save=save,
                show_stats=kw.pop("show_stats", True),
                show_gini=kw.pop("show_gini", True),
                feature_names=kw.pop("feature_names", self.feature_names),
            )
            self._last_result = result
            return result

        elif self.backend == "pyecharts":
            result = plot_tree_pyecharts(
                tree_obj,
                figsize=kw.pop("figsize", None),
                title=kw.pop("title", _title),
                save=save,
                page_title=kw.pop("page_title", _title),
                width=kw.pop("width", None),
                height=kw.pop("height", None),
                feature_names=kw.pop("feature_names", self.feature_names),
            )
            self._last_result = result
            return result

        elif self.backend == "graphviz":
            result = plot_tree_graphviz(
                tree_obj,
                figsize=kw.pop("figsize", None),
                dpi=kw.pop("dpi", self.dpi),
                save=save,
                title=kw.pop("title", _title),
                feature_names=kw.pop("feature_names", self.feature_names),
            )
            self._last_result = result
            return result

    def render(self, path: str) -> Any:
        """保存/渲染当前树图到文件。

        :param path: 保存路径
        :type path: str
        :return: 渲染结果
        """
        return self.plot(self._last_tree_obj, save=path)


# ============================================================================
# 便捷函数
# ============================================================================


def _extract_tree_data(tree_obj: Any, feature_names: Optional[List[str]] = None) -> Dict[str, Any]:
    """统一提取接口：支持 ManualTreeExtractor / sklearn clf / DecisionTreeAnalyzer。

    :param tree_obj: 树对象
    :param feature_names: 特征名列表（sklearn clf 推荐传入，避免 x[0] 占位符）
    """
    from ...report.mining.multiway_tree import MultiwayTreeExtractor

    # 报告使用同一棵树的节点/边快照叠加数据集命中统计，不修改或重新训练模型。
    if isinstance(tree_obj, dict) and {"nodes", "edges", "total_samples", "overall_bad_rate"} <= tree_obj.keys():
        return tree_obj
    if isinstance(tree_obj, MultiwayTreeExtractor):
        return _extract_tree_from_multiway(tree_obj)
    if hasattr(tree_obj, "_check_fitted"):
        tree_obj._check_fitted()
    # ManualTreeExtractor 或 DecisionTreeAnalyzer（两者都有 _tree_info）
    if hasattr(tree_obj, "_tree_info"):
        return _extract_tree_from_mte(tree_obj)
    # sklearn DecisionTreeClassifier
    elif hasattr(tree_obj, "tree_"):
        # 优先用传入的 feature_names，否则用 clf 的 feature_names_in_
        fn = feature_names if feature_names is not None else getattr(tree_obj, "feature_names_in_", None)
        return _extract_tree_from_sklearn(tree_obj, fn)
    else:
        raise TypeError(f"不支持的树对象类型: {type(tree_obj).__name__}\n" "请传入 MultiwayTreeExtractor / ManualTreeExtractor / sklearn DecisionTreeClassifier / DecisionTreeAnalyzer")


def plot_tree(
    tree_obj: Any,
    backend: str = "matplotlib",
    save: Optional[str] = None,
    **kwargs,
) -> Any:
    """便捷函数：一行命令绘制决策树。

    **参数**

    :param tree_obj: ManualTreeExtractor 或 sklearn DecisionTreeClassifier
    :type tree_obj: Any
    :param backend: 渲染后端，默认 'matplotlib'
    :type backend: str
    :param save: 默认值为 ``None`` 。保存路径
    :type save: Optional[str]
    :param kwargs: 传给 DecisionTreeViz 的参数
    :return: 渲染结果

    **参考样例**

    >>> # matplotlib
    >>> fig = plot_tree(ext, backend='matplotlib', save='tree.png')

    >>> # pyecharts
    >>> chart = plot_tree(ext, backend='pyecharts', save='tree.html')

    >>> # graphviz
    >>> src = plot_tree(ext, backend='graphviz', save='tree.pdf')
    """
    viz = DecisionTreeViz(backend=backend, **kwargs)
    return viz.plot(tree_obj, save=save)


def tree_leaf_comparison_plot(
    evaluations: Dict[str, pd.DataFrame],
    overall_bad_rate: float,
    figsize: Optional[Tuple[float, float]] = None,
    title: str = "叶节点效果对比",
    save: Optional[str] = None,
    **kwargs,
):
    """对比多棵决策树的叶节点坏样本率与 LIFT.

    :param evaluations: ``{树名称: 叶节点评估表}`` ，表中需包含节点编号、坏样本率和LIFT值
    :type evaluations: Dict[str, pd.DataFrame]
    :param overall_bad_rate: 总体坏样本率
    :type overall_bad_rate: float
    :param figsize: 默认值为 ``None`` 。图像尺寸
    :type figsize: Optional[Tuple[float, float]]
    :param title: 默认值为 ``'叶节点效果对比'`` 。总标题
    :type title: str
    :param save: 默认值为 ``None`` 。保存路径
    :type save: Optional[str]
    :return: matplotlib Figure
    """
    if not evaluations:
        raise ValueError("evaluations 不能为空")
    required = {"节点编号", "坏样本率", "LIFT值"}
    for name, table in evaluations.items():
        missing = sorted(required.difference(table.columns))
        if missing:
            raise ValueError(f"{name} 评估表缺少必要列: {missing}")

    n_plots = len(evaluations)
    if figsize is None:
        figsize = (7 * n_plots, 5)
    fig, axes = plt.subplots(1, n_plots, figsize=figsize, squeeze=False)

    for ax, (name, table) in zip(axes[0], evaluations.items()):
        plot_data = table.sort_values("坏样本率", ascending=False).reset_index(drop=True)
        positions = np.arange(len(plot_data))
        bad_rates = pd.to_numeric(plot_data["坏样本率"], errors="coerce").fillna(0).to_numpy()
        colors = make_risk_cmap("hscredit_tree_leaf")(np.linspace(0.15, 0.85, max(len(plot_data), 1)))
        bars = ax.bar(positions, bad_rates, color=colors[: len(plot_data)], alpha=0.85)
        ax.axhline(overall_bad_rate, color=DEFAULT_COLORS[0], linestyle="--", label=f"总体坏样本率 {overall_bad_rate:.2%}")
        ax.set_xticks(positions)
        ax.set_xticklabels([f"N{int(node)}" for node in plot_data["节点编号"]], rotation=45)
        ax.set_xlabel("节点编号")
        ax.set_ylabel("坏样本率")
        ax.set_title(name)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
        ax.legend(fontsize=8)
        for bar, lift in zip(bars, plot_data["LIFT值"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"LIFT:{lift:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        setup_axis_style(ax, hide_top_right=True)
        apply_axis_grid(ax, alpha=0.3, axis="y")

    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, save)
    return fig
