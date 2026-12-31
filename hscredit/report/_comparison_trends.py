"""模型对比报告的跨期间、分组及组内趋势图。仅使用任务已计算的指标。"""

from collections import defaultdict
from textwrap import fill

import numpy as np
import pandas as pd

from ._comparison_plots import _COLORS, _insert_panel, _legend, _panel_caption, _save_panel, _series_style, _style_axis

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


def _timeline(records, freq):
    """只在本数据集、当前评估标签的首末期间之间补齐自然月。"""
    ticks = sorted({item["期间"] for item in records if item["期间"] not in (None, _MISSING)})
    if freq == "M" and ticks:
        ticks = pd.period_range(ticks[0], ticks[-1], freq="M").astype(str).tolist()
    return ticks


def _plot_periods(ax, ticks, names, values, metric):
    """能形成连续区间时画折线，孤立点使用并列柱形。"""
    points = np.asarray(values, dtype=float)
    finite = np.isfinite(points)
    bars = not (finite[:, :-1] & finite[:, 1:]).any()
    x = np.arange(len(ticks))
    width = min(0.36, 0.82 / len(names))
    for i, (name, series) in enumerate(zip(names, points)):
        valid = np.flatnonzero(finite[i])
        if bars:
            centers = x[valid] + width * (i - (len(names) - 1) / 2)
            ax.bar(centers, series[valid], width=0.88 * width, color=_COLORS[i], label=name)
            if len(names) * len(ticks) <= 6:
                for pos, value in zip(centers, series[valid]):
                    text = format(value, ".4f" if metric == "PSI" else ".2%")
                    ax.annotate(text, (pos, value), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8)
        else:
            style = _series_style(i, len(ticks))
            style["markevery"] = valid[:: max(1, len(valid) // 22)].tolist()
            ax.plot(x, series, label=name, **style)
    margin = 0.55 if bars else 0.15
    ax.set_xlim(-margin, len(ticks) - 1 + margin)
    if metric == "PSI":
        ax.set_ylim(0, max(0.001, ax.get_ylim()[1]) * 1.15)
    else:
        ax.set_ylim((0, 1.16) if bars else (-0.02, 1.02))


def _chart(records, models, *, timeline=None):
    """仅绘制一份数据集、一个标签。单期将总体与客群合并为一排带数值的条形图。"""
    from matplotlib.ticker import PercentFormatter

    from ..core.viz.utils import _create_subplots, _threaded_agg_rendering

    if len({(item["数据集"], item["标签"]) for item in records}) > 1:
        raise ValueError("请按数据集和评估标签分别绘制趋势图")
    rows = [item for item in records if item["模型"] in models and (timeline is None or item["期间"] not in (None, _MISSING))]
    if not rows or not any(item.get(key) is not None for item in rows for key in _METRICS):
        return None
    names = [_legend(model, None, {}) for model in models]
    time = timeline is not None and len(timeline) > 1
    if timeline is not None:
        groups = [None] if any(item["维度"] == "时间" for item in rows) else []
        groups += _largest((item for item in rows if item["维度"] == "分组时间"), _FACET_LIMIT)
    else:
        groups = _largest(rows, _GROUP_LIMIT)
    if time:
        ticks, facets = timeline, groups
        height = 0.9 + 3.1 * len(facets)
        selected = np.unique(np.linspace(0, len(ticks) - 1, min(5, len(ticks)), dtype=int))
        tick_labels = [_label(ticks[i], 12) for i in selected]
    else:
        ticks, facets = groups, [None]
        period = timeline[0] if timeline else None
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
            if time:
                points = [[values.get((facet, tick, model), {}).get(key) for tick in ticks] for model in models]
                _plot_periods(ax, ticks, names, points, key)
                ax.set_xticks(selected)
                ax.set_xticklabels(tick_labels, fontsize=8, rotation=0 if len(ticks) <= 4 else 25)
                if col == 0:
                    ax.set_ylabel("总体" if facet is None else _label(facet, 9), rotation=0, ha="right", va="center", labelpad=9)
            else:
                for i, model in enumerate(models):
                    numbers = np.asarray([values.get((tick, period, model), {}).get(key) for tick in ticks], dtype=float)
                    width = 0.8 / len(models)
                    centers = positions + width * (i - (len(models) - 1) / 2)
                    valid = np.isfinite(numbers)
                    ax.barh(centers[valid], numbers[valid], height=0.86 * width, label=names[i], color=_COLORS[i])
                    for pos, value in zip(centers[valid], numbers[valid]):
                        caption = format(value, ".4f" if key == "PSI" else ".2%")
                        ax.annotate(caption, (value, pos), xytext=(3, 0), textcoords="offset points", va="center", fontsize=8)
                ax.set_yticks(positions)
                ax.set_yticklabels(["总体" if tick is None else _label(tick, 12) for tick in ticks], fontsize=9)
                ax.set_ylim(len(ticks) - 0.5, -0.5)
                ax.set_xlim(0, 1.32 if key != "PSI" else max(0.01, ax.get_xlim()[1]) * 1.32)
                if key != "PSI":
                    ax.set_xticks(np.linspace(0, 1, 5))
            if key != "PSI":
                (ax.yaxis if time else ax.xaxis).set_major_formatter(PercentFormatter(1, decimals=0))
            else:
                ax.locator_params(axis="y" if time else "x", nbins=5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(3, len(models)), frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 1 - (0.68 if len(models) > 3 else 0.4) / height), h_pad=1.3)
    return _save_panel(fig, dpi=140), (980, round(980 * height / 12))


def write_trend_charts(writer, ws, data, detail, *, time):
    """按任务中登记的数据集和标签顺序分别绘图，各自独立选取客群和时间轴。"""
    from openpyxl.utils import quote_sheetname

    from .model_comparison import _note, _text

    writer.insert_value2sheet(ws, "B3", value="查看全部趋势明细", style="middle", font_color=writer.theme_color, end_space="D3")
    writer.insert_hyperlink2sheet(ws, "B3", hyperlink=f"#{quote_sheetname(detail.title)}!B2")
    info = data["datasets"][0]
    freq = info.get("时间频率", "M")
    if time:
        period = {"M": "月", "D": "日", "W": "周", "Q": "季度", "Y": "年"}.get(freq, freq)
        note = f"各数据集按「{info.get('时间字段', '日期')}」独立展示（{period}）。单期用条形图比较模型。"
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
    number = 0
    for info in data["datasets"]:
        dataset = info["数据集"]
        for target in data["labels"]:
            label = target["标签"]
            records = panels.get((dataset, label))
            if not records:
                continue
            timeline = _timeline(records, info.get("时间频率", freq)) if time else None
            if time and not timeline:
                continue
            names = {item["模型"] for item in records}
            models = [item["模型"] for item in data["models"] if item["模型"] in names]
            title = f"{dataset}  /  评估标签 {label}"
            if time:
                title += f"    {timeline[0]}" if len(timeline) == 1 else f"    {timeline[0]} 至 {timeline[-1]}"
            for offset in range(0, len(models), len(_COLORS)):
                chart = _chart(records, models[offset : offset + len(_COLORS)], timeline=timeline)
                if chart is None:
                    continue
                number += 1
                suffix = f"（第 {offset // len(_COLORS) + 1} 组）" if len(models) > len(_COLORS) else ""
                row = _panel_caption(writer, ws, row, _text(f"{number}、{title}{suffix}"))
                image, size = chart
                row = _insert_panel(writer, ws, row, image, size)
    return row
