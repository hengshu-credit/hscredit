"""模型对比报告的跨期间、分组及组内趋势图。仅使用任务已计算的指标。"""

from collections import defaultdict
from textwrap import fill

import numpy as np

from ._comparison_plots import _COLORS, _legend, _save_panel, _series_style, _style_axis

_METRICS = ("AUC", "KS", "PSI")
_GROUP_LIMIT = 12
_FACET_LIMIT = 3
_MISSING = "（缺失）"


def trend_sections(data):
    """按输入维度决定章节，不为历史任务生成空页。"""
    dimensions = {item["维度"] for item in data.get("trends", [])}
    sections = []
    if "时间" in dimensions or "分组时间" in dimensions:
        sections.append(("时间趋势", "各模型按时间及组内时间的 AUC、KS 和 PSI 变化"))
    if "分组" in dimensions:
        sections.append(("分组对比", "同一数据集与评估标签下不同客群的模型表现"))
    if sections:
        sections.append(("趋势明细", "各模型、标签、分组和期间的全量评估指标"))
    return sections


def _label(name, width=15):
    return fill(str(name), width=width, max_lines=2, placeholder="…").replace("$", r"\$")


def _largest(records, limit):
    # 各模型评估同一批样本，样本数按组及期间取一次，不能将各模型的分母加总。
    counts = {}
    for record in records:
        counts[record["分组"], record["期间"]] = record["样本数"]
    totals = defaultdict(int)
    for (group, _), count in counts.items():
        totals[group] += count
    return sorted(totals, key=lambda key: (-totals[key], key))[:limit]


def _chart(records, models, time):
    """横轴按实际期间排序。没有有效分母的点用 NaN 断线，分组柱图留空。"""
    from matplotlib.ticker import PercentFormatter

    from ..core.viz.utils import _create_subplots, _threaded_agg_rendering

    rows = [item for item in records if item["模型"] in models and (not time or item["期间"] not in (None, _MISSING))]
    if not rows or not any(item.get(key) is not None for item in rows for key in _METRICS):
        return None
    if time:
        ticks = sorted({item["期间"] for item in rows})
        facets = [None] if any(item["维度"] == "时间" for item in rows) else []
        facets += _largest((item for item in rows if item["维度"] == "分组时间"), _FACET_LIMIT)
        height = 0.9 + 2.75 * len(facets)
    else:
        ticks = _largest(rows, _GROUP_LIMIT)
        facets = [None]
        height = 1.4 + max(2.0, len(ticks) * (0.21 * len(models) + 0.24))
    values = {(item["分组"], item["期间"], item["模型"]): item for item in rows}
    with _threaded_agg_rendering():
        fig, axes = _create_subplots(len(facets), len(_METRICS), squeeze=False, figsize=(12, height), sharey=False if time else "row")
    positions = np.arange(len(ticks))
    for r, facet in enumerate(facets):
        for col, key in enumerate(_METRICS):
            ax = axes[r, col]
            _style_axis(ax)
            ax.set_title(key, color=_COLORS[0], fontweight="bold")
            for i, name in enumerate(models):
                series = [values.get((facet, tick, name) if time else (tick, None, name), {}).get(key) for tick in ticks]
                numbers = np.asarray(series, dtype=float)
                label = _legend(name, None, {})
                if time:
                    # 稀疏月份可能只有一个有值的点，按有效点的位置选标记，不能落在空值上。
                    valid = np.flatnonzero(np.isfinite(numbers))
                    style = _series_style(i, len(ticks))
                    style["markevery"] = valid[:: max(1, len(valid) // 22)].tolist()
                    ax.plot(positions, numbers, label=label, **style)
                else:
                    width = 0.8 / len(models)
                    centers = positions + width * (i - (len(models) - 1) / 2)
                    valid = np.isfinite(numbers)
                    ax.barh(centers[valid], numbers[valid], height=0.86 * width, label=label, color=_COLORS[i])
                    for pos, value in zip(centers[valid], numbers[valid]):
                        caption = format(value, ".4f" if key == "PSI" else ".2%")
                        ax.annotate(caption, (value, pos), xytext=(3, 0), textcoords="offset points", va="center", fontsize=8)
            if time:
                ax.set_xlim(-0.2, len(ticks) - 0.8)
                selected = np.unique(np.linspace(0, len(ticks) - 1, min(5, len(ticks)), dtype=int))
                ax.set_xticks(selected)
                ax.set_xticklabels([_label(ticks[i], 12) for i in selected], fontsize=8, ha="right", rotation=25)
                if col == 0:
                    ax.set_ylabel("总体" if facet is None else _label(facet, 9), rotation=0, ha="right", va="center", labelpad=9)
                if key != "PSI":
                    ax.set_ylim(-0.02, 1.02)
                else:
                    ax.set_ylim(bottom=0)
            else:
                ax.set_yticks(positions)
                ax.set_yticklabels([_label(tick, 12) for tick in ticks], fontsize=9)
                ax.set_ylim(len(ticks) - 0.5, -0.5)
                ax.set_xlim(0, 1.32 if key != "PSI" else max(0.01, ax.get_xlim()[1]) * 1.32)
                if key != "PSI":
                    ax.set_xticks(np.linspace(0, 1, 5))
            if key != "PSI":
                (ax.yaxis if time else ax.xaxis).set_major_formatter(PercentFormatter(1, decimals=0))
            else:
                ax.locator_params(axis="y" if time else "x", nbins=5)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=min(3, len(models)), frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 1 - (0.68 if len(models) > 3 else 0.4) / height), h_pad=1.3)
    return _save_panel(fig, dpi=140), (980, round(980 * height / 12))


def write_trend_charts(writer, ws, data, detail, *, time):
    """每个样本与标签分面，每六个模型一幅图。高基数分组限制图片规模，明细不裁剪。"""
    from openpyxl.utils import quote_sheetname

    from .model_comparison import _note, _section

    writer.insert_value2sheet(ws, "B3", value="查看全部趋势明细", style="middle", font_color=writer.theme_color, end_space="D3")
    writer.insert_hyperlink2sheet(ws, "B3", hyperlink=f"#{quote_sheetname(detail.title)}!B2")
    info = data["datasets"][0]
    if time:
        freq = info.get("时间频率", "M")
        period = {"M": "月", "D": "日", "W": "周", "Q": "季度", "Y": "年"}.get(freq, freq)
        note = f"按「{info.get('时间字段', '日期')}」分期统计，频率为{period}。"
        if any(item["维度"] == "分组时间" for item in data["trends"]):
            note += f"按有日期的样本量展示「{info.get('分组字段', '分组')}」前 {_FACET_LIMIT} 组。"
        note += "日期缺失的样本仅列入明细。"
    else:
        note = f"按{info.get('分组字段', '分组字段')}统计，图中展示样本量最多的 {_GROUP_LIMIT} 组，其余分组见明细。"
    _note(writer, ws, 4, note, end_col=9)
    panels = defaultdict(list)
    dimensions = ("时间", "分组时间") if time else ("分组",)
    for item in data["trends"]:
        if item["维度"] in dimensions:
            panels[item["数据集"], item["标签"]].append(item)
    row = 6
    for number, pair in enumerate(sorted(panels, key=lambda key: key[0] != data["preferred_dataset"]), 1):
        dataset, label = pair
        row = _section(writer, ws, row, f"{number}、{dataset}  /  评估标签 {label}")
        records = panels[pair]
        names = {item["模型"] for item in records}
        models = [entry["模型"] for entry in data["models"] if entry["模型"] in names]
        for offset in range(0, len(models), len(_COLORS)):
            chart = _chart(records, models[offset : offset + len(_COLORS)], time)
            if chart:
                image, size = chart
                row, _ = writer.insert_pic2sheet(ws, image, (row, 2), figsize=size)
                row += 1
    return row
