"""模型对比报告的跨期间、分组及组内趋势图。仅使用任务已计算的指标。"""

from collections import defaultdict
from textwrap import fill
from typing import NamedTuple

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
        counts[record["数据集"], record["分组"], record["期间"]] = record["样本数"]
    totals = defaultdict(int)
    for (_, group, _), count in counts.items():
        totals[group] += count
    return sorted(totals, key=lambda key: (-totals[key], key))[:limit]


class _Timeline(NamedTuple):
    ticks: list
    sources: dict
    datasets: list
    overlap: bool


def _timeline(records, freq):
    """同一期出现在多份样本时保留各自的指标；不对分组 AUC、KS 或 PSI 求平均。"""
    sources = defaultdict(set)
    for item in records:
        if item["期间"] not in (None, _MISSING):
            sources[item["期间"]].add(item["数据集"])
    ticks = sorted(sources)
    if freq == "M" and ticks:
        ticks = pd.period_range(ticks[0], ticks[-1], freq="M").astype(str).tolist()
    ranges = defaultdict(list)
    for tick in sorted(sources):
        for name in sources[tick]:
            ranges[name].append(tick)
    spans = sorted((periods[0], periods[-1]) for periods in ranges.values())
    overlap = any(right[0] <= left[1] for left, right in zip(spans, spans[1:]))
    return _Timeline(ticks, sources, list(ranges), overlap)


def _plot_periods(ax, ticks, names, values, metric, overlap):
    """能形成连续区间时画折线；单期、孤立点和重叠样本使用并列柱形。"""
    points = np.asarray(values, dtype=float)
    finite = np.isfinite(points)
    bars = overlap or not (finite[:, :-1] & finite[:, 1:]).any()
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


def _chart(records, series, *, timeline=None):
    """横轴按实际期间排序。没有有效分母的点用 NaN 断线，分组柱图留空。"""
    from matplotlib.ticker import PercentFormatter

    from ..core.viz.utils import _create_subplots, _threaded_agg_rendering

    time = timeline is not None
    overlap = time and timeline.overlap
    rows = [item for item in records if not time or item["期间"] not in (None, _MISSING)]
    if not rows or not any(item.get(key) is not None for item in rows for key in _METRICS):
        return None
    names = [_legend(f"{ds.partition(' · ')[0]} / {model}" if ds else model, None, {}) for ds, model in series]
    if time:
        ticks, sources = timeline.ticks, timeline.sources
        facets = [None] if any(item["维度"] == "时间" for item in rows) else []
        facets += _largest((item for item in rows if item["维度"] == "分组时间"), _FACET_LIMIT)
        height = 0.9 + 3.1 * len(facets)
        selected = np.unique(np.linspace(0, len(ticks) - 1, min(5, len(ticks)), dtype=int))
        tick_labels = [_label(ticks[i], 12) for i in selected]
        if not overlap and len(timeline.datasets) > 1:
            for j, i in enumerate(selected):
                dataset = next(iter(sources.get(ticks[i], ())), "")
                tick_labels[j] += "\n" + _label(dataset.partition(" · ")[0], 10)
    else:
        ticks = _largest(rows, _GROUP_LIMIT)
        facets = [None]
        height = 1.4 + max(2.0, len(ticks) * (0.21 * len(series) + 0.24))
    values = {(item["分组"], item["期间"], item["数据集"] if overlap else None, item["模型"]): item for item in rows}
    with _threaded_agg_rendering():
        fig, axes = _create_subplots(len(facets), len(_METRICS), squeeze=False, figsize=(12, height), sharey=False if time else "row")
    positions = np.arange(len(ticks))
    for r, facet in enumerate(facets):
        for col, key in enumerate(_METRICS):
            ax = axes[r, col]
            _style_axis(ax)
            ax.set_title(key, color=_COLORS[0], fontweight="bold")
            if time:
                points = [[values.get((facet, tick, ds, model), {}).get(key) for tick in ticks] for ds, model in series]
                _plot_periods(ax, ticks, names, points, key, overlap)
                ax.set_xticks(selected)
                ax.set_xticklabels(tick_labels, fontsize=8, rotation=0 if len(ticks) <= 4 else 25)
                if col == 0:
                    ax.set_ylabel("总体" if facet is None else _label(facet, 9), rotation=0, ha="right", va="center", labelpad=9)
            else:
                for i, (_, model) in enumerate(series):
                    numbers = np.asarray([values.get((tick, None, None, model), {}).get(key) for tick in ticks], dtype=float)
                    width = 0.8 / len(series)
                    centers = positions + width * (i - (len(series) - 1) / 2)
                    valid = np.isfinite(numbers)
                    ax.barh(centers[valid], numbers[valid], height=0.86 * width, label=names[i], color=_COLORS[i])
                    for pos, value in zip(centers[valid], numbers[valid]):
                        caption = format(value, ".4f" if key == "PSI" else ".2%")
                        ax.annotate(caption, (value, pos), xytext=(3, 0), textcoords="offset points", va="center", fontsize=8)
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
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(3, len(series)), frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 1 - (0.68 if len(series) > 3 else 0.4) / height), h_pad=1.3)
    return _save_panel(fig, dpi=140), (980, round(980 * height / 12))


def write_trend_charts(writer, ws, data, detail, *, time):
    """各标签按时间对齐所有样本。分组柱图保留样本分面，完整记录可查趋势明细。"""
    from openpyxl.utils import quote_sheetname

    from .model_comparison import _note, _text

    writer.insert_value2sheet(ws, "B3", value="查看全部趋势明细", style="middle", font_color=writer.theme_color, end_space="D3")
    writer.insert_hyperlink2sheet(ws, "B3", hyperlink=f"#{quote_sheetname(detail.title)}!B2")
    info = data["datasets"][0]
    freq = info.get("时间频率", "M")
    if time:
        period = {"M": "月", "D": "日", "W": "周", "Q": "季度", "Y": "年"}.get(freq, freq)
        note = f"按「{info.get('时间字段', '日期')}」展示各期表现（{period}）。时间范围重叠或只有一期时使用并列柱形。"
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
            panels[None if time else item["数据集"], item["标签"]].append(item)
    row = 6
    number = 0
    for pair in sorted(panels, key=lambda key: key[0] != data["preferred_dataset"]):
        dataset, label = pair
        records = panels[pair]
        timeline = _timeline(records, freq) if time else None
        if time and not timeline.ticks:
            continue
        sample_series = time and timeline.overlap
        keys = {(item["数据集"] if sample_series else None, item["模型"]) for item in records if not time or item["期间"] not in (None, _MISSING)}
        datasets = [entry["数据集"] for entry in data["datasets"]] if sample_series else [None]
        series = [(ds, model["模型"]) for ds in datasets for model in data["models"] if (ds, model["模型"]) in keys]
        title = f"评估标签 {label}" if time else f"{dataset}  /  评估标签 {label}"
        if time:
            ticks = timeline.ticks
            title += f"    {ticks[0]}" if len(ticks) == 1 else f"    {ticks[0]} 至 {ticks[-1]}"
            if len(timeline.datasets) == 1:
                title += "    " + timeline.datasets[0]
        for offset in range(0, len(series), len(_COLORS)):
            chart = _chart(records, series[offset : offset + len(_COLORS)], timeline=timeline)
            if chart:
                number += 1
                suffix = f"（第 {offset // len(_COLORS) + 1} 组）" if len(series) > len(_COLORS) else ""
                row = _panel_caption(writer, ws, row, _text(f"{number}、{title}{suffix}"))
                image, size = chart
                row = _insert_panel(writer, ws, row, image, size)
    return row
