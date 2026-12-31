"""策略预览与正式结果共用的固定分箱、多标签和双口径统计。"""

import numpy as np
import pandas as pd

from hscredit.core.binning._contracts import MISSING_BIN, SPECIAL_BIN, UNKNOWN_BIN
from hscredit.core.binning.spec import BinSpec
from hscredit.core.metrics import add_margins, compute_bin_stats

from .dictionary_labels import bin_options
from .parameters import library_options

PAIR_GRID_KEYS = ["分箱", "分箱标签", "二维分箱", "二维分箱标签", "特征1分箱", "特征1标签", "特征2分箱", "特征2标签"]
_RESERVED = {MISSING_BIN: "缺失值", SPECIAL_BIN: "特殊值", UNKNOWN_BIN: "未知值"}
_COUNTS = ["样本总数", "好样本数", "坏样本数"]
_SHARES = ["样本占比", "好样本占比", "坏样本占比"]


def _layout(table, indices, name, desc, *, grid=False):
    """取训练时全部箱号，追加当前样本里首次出现的保留箱，不依赖区间显示精度。"""
    layout = table[PAIR_GRID_KEYS if grid else ["分箱", "分箱标签"]].copy().reset_index(drop=True)
    reserved = set(indices[indices < 0]).union(layout["分箱"])
    for code, label in _RESERVED.items():
        if code not in reserved:
            continue
        if code not in layout["分箱"].values:
            layout.loc[len(layout)] = {column: code if column.endswith("分箱") else label for column in layout}
        layout.loc[layout["分箱"] == code, "分箱标签"] = label
    layout.insert(0, "指标含义", desc or name)
    layout.insert(0, "指标名称", name)
    return layout


def _axis_layout(binner, feature, indices, desc):
    """一维表按实际轴分箱统计，另一轴命中特殊值的订单也要保留。"""
    labels = binner.get_bin_table(feature).set_index("分箱")["分箱标签"].to_dict()
    # 全缺失、全特殊或固定切点时，一维统计表可能没有普通箱的观测行。
    missing = set(range(binner.n_bins_[feature])).difference(labels)
    if missing:
        specs = BinSpec.from_binner(binner, feature)
        labels.update({code: specs[code].label() for code in missing})
    axis = pd.DataFrame(sorted(labels.items(), key=lambda item: (item[0] < 0, abs(item[0]))), columns=["分箱", "分箱标签"])
    return _layout(axis, indices, feature, desc)


def _bin_inputs(data, features, binner, options):
    """在各标签的有效行并集上仅转换一次，按原始行位置复用箱号。"""
    if len(features) == 1:
        axes = [binner]
        values = [data[features]]
    else:
        axes = [binner.binner_x_, binner.binner_y_]
        values = [binner._axis_input(data, is_x=is_x) for is_x in (True, False)]
    inputs = []
    for feature, axis, frame in zip(features, axes, values):
        indices = axis.transform(frame, metric="indices")[feature].to_numpy(dtype=int)
        desc = bin_options(options, data, [feature]).get("desc")
        inputs.append((indices, _axis_layout(axis, feature, indices, desc), axis.woe_clip))
    if len(features) == 1:
        return inputs

    x, y = inputs[0][0], inputs[1][0]
    merged = binner._map_grid_to_2d_bins(x, y)
    grid = binner.get_cross_table()
    # 明细编号按普通区、缺失列、缺失行、双缺失排列，不能用行号乘列数推断。
    lookup = grid.set_index(["特征1分箱", "特征2分箱"])["分箱"]
    cells = lookup.reindex(pd.MultiIndex.from_arrays([x, y]), fill_value=UNKNOWN_BIN).to_numpy(dtype=int, copy=True)
    cells[merged < 0] = merged[merged < 0]
    name = binner.feature_name_
    desc = bin_options(options, data, features).get("desc")
    return [
        (merged, _layout(binner.get_bin_table(), merged, name, desc), binner.woe_clip),
        (cells, _layout(grid, cells, name, desc, grid=True), binner.woe_clip),
        *inputs,
    ]


def fixed_bin_statistics(indices, layout, clip, valid, target, amount, margins):
    """保留完整指标精度，零样本箱只显示零计数与零占比。"""
    stats = compute_bin_stats(
        indices[valid],
        target,
        target_type="binary" if amount is None else "amount_weighted",
        amount=amount,
        round_digits=False,
        woe_clip=clip,
    )
    # 金额为零的整箱与该口径未命中的箱一致，不能把它的坏率等指标显示为 0。
    table = layout.join(stats.loc[stats["样本总数"] > 0].set_index("分箱"), on="分箱")
    table[_COUNTS + _SHARES] = table[_COUNTS + _SHARES].fillna(0)
    if amount is None:
        table[_COUNTS] = table[_COUNTS].astype(int)
    if margins:
        table = add_margins(table)
        # 合计行没有坐标，不能沿用首行的箱号。没有有效分母的标签不展示合计风险值。
        summary = table["分箱标签"] == "合计"
        table.loc[summary, [c for c in layout if c not in ("指标名称", "指标含义", "分箱标签")]] = None
        if not table["样本总数"].any():
            table.loc[summary, stats.columns.difference(["分箱", *_COUNTS, *_SHARES])] = np.nan
    return table.astype(object).where(table.notna(), None).to_dict(orient="records")


def strategy_bin_tables(data, config, labels, binner):
    """逐标签保留独立有效样本，所有口径共享训练集主标签的切点和二维区域。"""
    options = library_options(config, "bin_table")
    amount = config.get("amount")
    if amount and amount not in data:
        raise ValueError(f"金额字段不存在：{amount}")
    selected = np.logical_or.reduce([series.notna().to_numpy() for series in labels.values()])
    frame = data.loc[selected]
    inputs = _bin_inputs(frame, config["features"], binner, options)
    result = []
    for label, series in labels.items():
        values = series.loc[selected]
        valid = values.notna().to_numpy()
        target = values.loc[valid].to_numpy(dtype=int)
        entry = {"label": label}
        for basis in (("order", "amount") if amount else ("order",)):
            weights = frame.loc[valid, amount].to_numpy() if basis == "amount" else None
            tables = [fixed_bin_statistics(*item, valid, target, weights, options.get("margins")) for item in inputs]
            entry[basis] = {"rows": tables[0]}
            if len(tables) > 1:
                entry[basis].update(grid=tables[1], marginals=tables[2:])
        result.append(entry)
    return result
