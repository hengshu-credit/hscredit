"""复用 Matplotlib 树图的结构、布局和配色，为网页预览生成矢量图数据。"""

import math
from dataclasses import replace

import numpy as np

from hscredit.core.metrics._semantics import rejection_statistics
from hscredit.utils.arguments import validate_amount_column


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


def _visit_nodes(tree, mode, cards, edges, amount):
    """沿实际分裂路径传递行位置，同时统计当前节点的缺失样本与金额。"""
    active = {card["node_id"]: card for card in cards if amount is not None or not card["is_leaf"]}
    if not active:
        return
    if amount is not None:
        # 与正式报告共用校验（含 validate_amounts），只使用拟合时有效主标签对应的行。
        validate_amount_column(tree._data, amount)
        weights = tree._data[amount].to_numpy(dtype=float)
        bad = tree._data[tree.target].to_numpy() == 1
    incoming = {edge["target"]: edge for edge in edges}
    # 只读取当前分裂列，宽表无需按节点复制。未选金额时仍可跳过所有叶子。
    pending = [(0, np.arange(len(tree._data)))]
    while pending:
        key, positions = pending.pop()
        card = active[key]
        if amount is not None:
            selected = weights[positions]
            hits = bad[positions]
            with np.errstate(over="ignore"):
                good_sum = float(selected[~hits].sum())
                bad_sum = float(selected[hits].sum())
            if not math.isfinite(good_sum + bad_sum):
                raise ValueError("金额合计超出有效数值范围")
            card["amount"] = dict(n_samples=good_sum + bad_sum, good_count=good_sum, bad_count=bad_sum)
            if card["is_leaf"]:
                continue
        values = tree._data[card["split"]["feature"]]
        if key != 0:
            values = values.iloc[positions]
        missing = values.isna()
        card["missing_count"] = int(missing.sum())
        if mode == "multiway":
            node = tree.nodes_[key]
            for child, spec in zip(node.children, node.branches):
                if spec.include_missing and not card["missing_count"]:
                    # 从分支定义生成显示文本，不能误删类别名称中的「或缺失」。
                    incoming[child]["label"] = tree._branch_label(node, replace(spec, include_missing=False), precision=5)
                if child in active:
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
        if left in active or right in active:
            left_mask = ~missing if threshold == math.inf else values.le(threshold).where(~missing, missing_left)
            mask = left_mask.to_numpy(dtype=bool)
            if left in active:
                pending.append((left, positions[mask]))
            if right in active:
                pending.append((right, positions[~mask]))


def _set_risk_metrics(items):
    """每个口径独立使用根节点总量，父子节点命中样本不能累加。"""
    from hscredit.core.viz.tree_plots import _build_gradient_stops, _compute_fill_color

    totals = [item["n_samples"] for item in items]
    bad = [item["bad_count"] for item in items]
    rates = [b / n if n else 0.0 for b, n in zip(bad, totals)]
    total, base = totals[0], rates[0]
    _, improvements, ratios = rejection_statistics(total, bad[0], totals, bad)
    low, high = min(rates), max(rates)
    stops = _build_gradient_stops(low, high, center_br=base)
    for item, rate, improvement, ratio in zip(items, rates, improvements, ratios):
        span = high - base if rate >= base else base - low
        item.update(
            sample_pct=item["n_samples"] / total if total else 0.0,
            bad_rate=rate,
            gini=2 * rate * (1 - rate),
            lift=rate / base if base else 0.0,
            bad_improve=float(improvement) if math.isfinite(improvement) else None,
            risk_reject_ratio=float(ratio) if item is not items[0] and math.isfinite(ratio) else None,
            fill_color=_compute_fill_color(rate, stops),
            risk=(rate - base) / span if span else 0.0,
        )


def tree_preview(tree, mode, *, amount=None):
    """在同一棵拟合树上布局全部节点，规则表的筛选条件不裁剪分支。"""
    from hscredit.core.viz.tree_plots import (
        _NODE_GAP_X,
        _NODE_W_INCH,
        _compute_manual_branch_flags,
        _extract_tree_data,
        _reingold_tilford_layout,
    )

    data = _extract_tree_data(tree)
    nodes, edges = data["nodes"], data["edges"]
    coords = _reingold_tilford_layout(nodes, edges)
    first = min(x for x, _ in coords.values())
    manual = _compute_manual_branch_flags(nodes, edges)
    cards = []
    for node in nodes:
        key = int(node["node_id"])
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
                good_count=int(node["good_count"]),
                bad_count=int(node["bad_count"]),
            )
        )
        if not node["is_leaf"]:
            cards[-1]["split"] = _node_split(tree, mode, key)
            if node.get("missing_only"):
                cards[-1]["missing_only"] = True
    _visit_nodes(tree, mode, cards, edges, amount)
    _set_risk_metrics(cards)
    if amount is not None:
        _set_risk_metrics([card["amount"] for card in cards])
    links = [dict(source=int(edge["source"]), target=int(edge["target"]), label=edge["label"], manual=manual[edge["source"]]) for edge in edges]
    return {"nodes": cards, "edges": links}
