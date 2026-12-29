"""复用 Matplotlib 树图的结构、布局和配色，为网页预览生成矢量图数据。"""

import math


def _binary_labels(tree, nodes, edges):
    """保留实际切点和缺失路由，避免将绘图用的四位有效数字误认成手工阈值。"""
    info = tree._tree_info
    for edge in edges:
        parent = edge["source"]
        node = nodes[parent]
        left = edge["target"] == info.children_left[parent]
        threshold = float(info.threshold[parent])
        if math.isinf(threshold):
            # sklearn 用正无穷切点单独分出缺失值。
            node["threshold_text"] = ""
            node["condition"] = f"{node['split_feature']} 是否缺失"
            edge["label"] = "非缺失" if left else "缺失"
            continue
        text = str(threshold).removesuffix(".0")
        node["threshold_text"] = text
        node["condition"] = f"{node['split_feature']} ≤ {text}"
        missing_left = tree.missing <= threshold if tree.missing is not None else bool(info.missing_go_to_left[parent])
        edge["label"] = ("≤ " if left else "> ") + text + ("（含缺失）" if left == missing_left else "")


def tree_preview(tree, mode):
    """在同一棵拟合树上布局全部节点，规则表的筛选条件不裁剪分支。"""
    from hscredit.core.viz.tree_plots import (
        _NODE_GAP_X,
        _NODE_W_INCH,
        _build_gradient_stops,
        _compute_fill_color,
        _compute_manual_branch_flags,
        _extract_tree_data,
        _reingold_tilford_layout,
    )

    data = _extract_tree_data(tree)
    nodes, edges = data["nodes"], data["edges"]
    if mode == "binary":
        _binary_labels(tree, nodes, edges)
    coords = _reingold_tilford_layout(nodes, edges)
    first = min(x for x, _ in coords.values())
    manual = _compute_manual_branch_flags(nodes, edges)
    base = float(data["overall_bad_rate"])
    rates = [float(node["bad_rate"]) for node in nodes]
    low, high = min(rates), max(rates)
    stops = _build_gradient_stops(low, high, center_br=base)
    cards = []
    for node, rate in zip(nodes, rates):
        key = int(node["node_id"])
        span = high - base if rate >= base else base - low
        # 二叉手工分裂的内部不纯度可能为占位值，按实际好坏样本展示二分类 Gini。
        cards.append(
            dict(
                node_id=key,
                depth=int(node["depth"]),
                column=round((coords[key][0] - first) / (_NODE_W_INCH + _NODE_GAP_X), 8),
                is_leaf=bool(node["is_leaf"]),
                is_manual=bool(node["is_manual"]),
                split_feature=node["split_feature"],
                threshold_text=node["threshold_text"],
                condition=node["condition"],
                n_samples=int(node["n_samples"]),
                sample_pct=float(node["sample_pct"]),
                good_count=int(node["good_count"]),
                bad_count=int(node["bad_count"]),
                bad_rate=rate,
                gini=2 * rate * (1 - rate),
                lift=float(node["lift"]),
                fill_color=_compute_fill_color(rate, stops),
                risk=(rate - base) / span if span else 0.0,
            )
        )
    links = [dict(source=int(edge["source"]), target=int(edge["target"]), label=edge["label"], manual=manual[edge["source"]]) for edge in edges]
    return {"nodes": cards, "edges": links}
