"""复用 Matplotlib 树图的结构、布局和配色，为网页预览生成矢量图数据。"""

import math
from dataclasses import replace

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


def _label_branches(tree, mode, cards, edges):
    """只标注当前节点实际接收的缺失样本，保留模型对未来缺失值的路由配置。"""
    splits = {card["node_id"]: card for card in cards if not card["is_leaf"]}
    if not splits:
        return
    incoming = {edge["target"]: edge for edge in edges}
    # 逐层传递命中行的位置，只读取当前分裂列。叶子不再筛选，宽表无需按节点复制。
    pending = [(0, np.arange(len(tree._data)))]
    while pending:
        key, positions = pending.pop()
        card = splits[key]
        values = tree._data[card["split"]["feature"]]
        if key != 0:
            values = values.iloc[positions]
        missing = values.isna()
        card["missing_count"] = int(missing.sum())
        if mode == "multiway":
            node = tree.nodes_[key]
            # 只将两个分支均命中且缺失在右的结构回填为专用分裂。其余保留原分组及其顺序。
            if node.missing_separate and len(node.children) == 2 and node.missing_branch == 1 and 0 < card["missing_count"] < card["n_samples"]:
                card["missing_only"] = True
                card["condition"] = f"{card['split_feature']} 是否缺失"
                incoming[node.children[0]]["label"] = "非缺失"
            for child, spec in zip(node.children, node.branches):
                if spec.include_missing and not card["missing_count"]:
                    # 从分支定义生成显示文本，不能误删类别名称中的「或缺失」。
                    label = replace(spec, include_missing=False).label(precision=5)
                    incoming[child]["label"] = label + (" 或未知类别" if spec.unknown else "")
                if child in splits:
                    pending.append((child, positions[spec.mask(values).to_numpy(dtype=bool)]))
            continue

        info = tree._tree_info
        left, right = info.children_left[key], info.children_right[key]
        threshold = float(info.threshold[key])
        missing_left = tree.missing <= threshold if tree.missing is not None else bool(info.missing_go_to_left[key])
        if threshold != math.inf:
            # 显式缺失分裂沿用原图的「非缺失」「缺失」，普通分裂保留完整阈值。
            text = str(threshold).removesuffix(".0")
            card["threshold_text"] = text
            card["condition"] = f"{card['split_feature']} ≤ {text}"
            incoming[left]["label"] = f"≤ {text}"
            incoming[right]["label"] = f"> {text}"
            if card["missing_count"]:
                incoming[left if missing_left else right]["label"] += "（含缺失）"
        if left in splits or right in splits:
            left_mask = ~missing if threshold == math.inf else values.le(threshold).where(~missing, missing_left)
            mask = left_mask.to_numpy(dtype=bool)
            if left in splits:
                pending.append((left, positions[mask]))
            if right in splits:
                pending.append((right, positions[~mask]))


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
    _label_branches(tree, mode, cards, edges)
    links = [dict(source=int(edge["source"]), target=int(edge["target"]), label=edge["label"], manual=manual[edge["source"]]) for edge in edges]
    return {"nodes": cards, "edges": links}
