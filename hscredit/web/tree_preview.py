"""复用 Matplotlib 树图的结构、布局和配色，为网页预览生成矢量图数据。"""

import math

import numpy as np


def _node_split(tree, mode, key):
    """从拟合节点还原可编辑配置，不能用业务别名或已舍入的图上标签反推条件。"""
    if mode == "binary":
        info = tree._tree_info
        feature = info.feature_names[info.feature[key]]
        threshold = float(info.threshold[key])
        # 自动学习和手工指定的缺失分裂均按原条件回填，避免重新计算切点。
        if threshold == math.inf:
            return {"feature": feature, "split_mode": "missing"}
        if not math.isfinite(threshold):
            return {"feature": feature, "split_mode": "feature"}
        split = {"feature": feature, "threshold": threshold}
        if tree.missing is None and info.missing_go_to_left[key]:
            split["missing_left"] = True
        return split

    node = tree.nodes_[key]
    split = {"feature": node.feature}
    if node.missing_separate:
        split["missing_separate"] = True
    else:
        split["missing_branch"] = int(node.missing_branch)
    if not node.category_groups:
        split["thresholds"] = [float(cut) for cut in node.thresholds]
        return split

    groups = [[value.item() if isinstance(value, np.generic) else value for value in group] for group in node.category_groups]
    for group in groups:
        for value in group:
            # 非有限类别值与超出浏览器安全整数范围的编码无法无损地经过 JSON 编辑。
            if (isinstance(value, float) and not math.isfinite(value)) or (isinstance(value, int) and abs(value) > 2**53 - 1):
                return {**split, "split_mode": "feature"}
    if node.missing_separate:
        # 模型内部用空组表示独立缺失。末尾由 missing_separate 自动添加，其余位置须显式保留。
        if node.missing_branch == len(groups) - 1:
            groups.pop()
        else:
            groups[node.missing_branch] = [None]
    split["category_groups"] = groups
    return split


def _binary_labels(tree, nodes, edges):
    """保留实际切点和缺失路由，避免将绘图用的四位有效数字误认成手工阈值。"""
    info = tree._tree_info
    # 同一字段的祖先条件可能已排除缺失，标注以整条路径的实际规则为准。
    missing_fields = {row.node: {item[0] for item in row.rule_list if item[3]} for row in tree._df_rules.itertuples()}
    for edge in edges:
        parent = edge["source"]
        node = nodes[parent]
        left = edge["target"] == info.children_left[parent]
        threshold = float(info.threshold[parent])
        if threshold == math.inf:
            # 共用绘图层的「是否缺失」条件和分支标签。
            continue
        text = str(threshold).removesuffix(".0")
        node["threshold_text"] = text
        node["condition"] = f"{node['split_feature']} ≤ {text}"
        includes_missing = info.feature_names[info.feature[parent]] in missing_fields[edge["target"]]
        edge["label"] = ("≤ " if left else "> ") + text + ("（含缺失）" if includes_missing else "")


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
        if not node["is_leaf"]:
            cards[-1]["split"] = _node_split(tree, mode, key)
    links = [dict(source=int(edge["source"]), target=int(edge["target"]), label=edge["label"], manual=manual[edge["source"]]) for edge in edges]
    return {"nodes": cards, "edges": links}
