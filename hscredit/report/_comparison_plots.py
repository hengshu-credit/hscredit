"""模型报告和对比报告共用的多模型、跨评估标签曲线。"""

from collections import defaultdict
from io import BytesIO
from math import ceil

import numpy as np
from openpyxl.drawing.spreadsheet_drawing import AnchorMarker, TwoCellAnchor
from openpyxl.utils.units import pixels_to_EMU

# 主题蓝、橙、黄绿、莓红、淡紫来自品牌色卡，青色补足第六个系列。
# 黄绿在白底上用同色相的深色线条。形状和线型辅助辨认相近或重合的曲线。
_COLORS = ("#2639E9", "#FE7715", "#819A3D", "#D4145A", "#C56CF0", "#008B8C")
_STYLES = ("-", "--", "-.", ":", (0, (6, 2, 1, 2)), (0, (3, 1, 1, 1)))
_MARKERS = ("o", "s", "^", "D", "P", "X")


def _style_axis(ax):
    """仅设置当前画布，沿用 HSCredit 默认的纯白无网格背景和主题色坐标轴。"""
    from ..core.viz.utils import setup_axis_style

    setup_axis_style(ax, hide_top_right=True)
    ax.set_facecolor("white")
    ax.grid(False, which="both")


def _save_panel(fig, *, dpi):
    """用显式不透明白底保存，避免 Notebook 主题及透明设置渗入工作簿。"""
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, facecolor="white", transparent=False, bbox_inches="tight")
    fig.clear()
    buffer.seek(0)
    return buffer


def _panel_caption(writer, ws, row, text, *, style="header_middle"):
    """先按合并后的宽度为多行标题计高，标题边框与图例之间另留间距。"""
    writer.insert_value2sheet(ws, (row, 2), text, style=style, end_space=(row, 9), horizontal="left", vertical="center", wrap_text=True)
    writer.adjust_rows_height(ws, rows=row, min_height=21, extra_padding=8)
    return row + 1


def _insert_panel(writer, ws, row, image, size):
    """在空白区域按图片实际显示高度排版，返回可写下一段标题的行号。"""
    writer.set_row_height(ws, row, 9)
    start = row + 1
    writer.insert_pic2sheet(ws, image, (start, 2), figsize=size)
    # 图片按 96 DPI 锚定，而工作表行高用磅。Excel 可能重算模板的默认行高，
    # 所以显式写入图占用的行，并将不足一行的余量与图后 12 磅留白放在同一行。
    picture = ws._images[-1]
    rows = int(picture.height // 16)
    tail = picture.height - rows * 16
    for index in range(start, start + rows):
        writer.set_row_height(ws, index, 12)
    bottom = start + rows
    writer.set_row_height(ws, bottom, 12 + ceil(tail) * 72 / 96)
    # 打印时 Excel 会按打印机的字体度量缩放列宽、行高。两端都锚定在单元格上，
    # 保证图底跟随行高变化，避免固定尺寸的图片遮盖下一节。模板常规字体的数字宽为 8 px。
    col, offset = 2, picture.width
    while True:
        width = max(1, round(writer._effective_column_width(ws, col) * 8))
        if offset < width:
            break
        col += 1
        offset -= width
    picture.anchor = TwoCellAnchor(
        editAs="twoCell",
        _from=AnchorMarker(col=1, row=start - 1),
        to=AnchorMarker(col=col - 1, colOff=pixels_to_EMU(offset), row=bottom - 1, rowOff=pixels_to_EMU(tail)),
    )
    # 最后一张图之后可能没有文字，仍让工作表的有效范围覆盖图底。
    ws.cell(bottom, 2)
    return bottom + 1


def _series_style(i, count, *, dense=False):
    stride = max(1, count // (9 if dense else 22))
    return dict(color=_COLORS[i], linestyle=_STYLES[i], marker=_MARKERS[i], markevery=(i % stride, stride), markersize=4.6, markeredgewidth=1.3, markerfacecolor="white", lw=1.9)


# 统计量均取全量评估结果，不从抽点后的图形反算。
_RANKING = (
    ("ROC", "假阳性率", "真阳性率", "AUC"),
    ("KS", "累计高风险样本占比", "累计分布绝对差", "KS"),
    ("PR", "召回率", "精确率", "平均精确率"),
    ("LIFT", "累计高风险样本占比", "累计提升倍数", "LIFT@10%"),
    ("增益", "累计高风险样本占比", "累计坏样本捕获率", None),
    ("校准", "平均预测坏样本概率", "实际坏样本率", "Brier"),
)
_DECISIONS = tuple((name, "分类阈值", name, name) for name in ("准确率", "精确率", "召回率", "F1"))


def _legend(name, metric, row):
    text = name if len(name) <= 23 else name[:14] + "…" + name[-7:]
    text = text.replace("$", r"\$")
    value = row.get(metric)
    if value is None:
        return text
    formatted = f"{value:.4f}" if metric in ("LIFT@10%", "Brier") else f"{value:.2%}"
    return f"{text}   {'AP' if metric == '平均精确率' else metric} {formatted}"


def _panel(lines, axis, specs, threshold):
    """以相同颜色标识同一模型或评估标签，使用独立画布避免修改全局绘图状态。"""
    from matplotlib.ticker import PercentFormatter
    from ..core.viz.utils import _create_subplots, _threaded_agg_rendering

    decisions = specs == _DECISIONS
    rows = len(specs) // 2
    height = rows * (3.9 + 0.20 * len(lines))
    with _threaded_agg_rendering():
        fig, axes = _create_subplots(rows, 2, figsize=(12.0, height))
    reference = dict(color="#8A8FA3", lw=1.1, ls="--", zorder=1)
    for ax, (key, xlabel, ylabel, metric) in zip(axes.flat, specs):
        _style_axis(ax)
        ax.set_xlim(0, 1)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        title = {"增益": "累计增益", "校准": "概率校准"}.get(key, key)
        ax.set_title(f"{title} 曲线", color=_COLORS[0], fontweight="bold", pad=9)
        if key != "LIFT":
            ax.set_ylim(0, 1.01)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        else:
            ax.set_ylim(bottom=0, auto=True)
        if not decisions:
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        if key in ("ROC", "增益", "校准"):
            ax.plot([0, 1], [0, 1], **reference)
        elif key == "LIFT":
            ax.axhline(1, **reference)
        elif decisions:
            ax.axvline(threshold, **reference)
        handles = []
        for i, (series, row) in enumerate(lines):
            points = series.get(key)
            if not points:
                continue
            x, y = np.asarray(points).T
            (line,) = ax.plot(
                x,
                y,
                label=_legend(series[axis], metric, row),
                drawstyle="steps-pre" if decisions or key == "PR" else "default",
                **_series_style(i, len(points), dense=key != "校准"),
            )
            handles.append(line)
            if key == "KS":
                peak = np.argmax(y)
                ax.scatter([x[peak]], [y[peak]], s=31, color=_COLORS[i], marker=_MARKERS[i], zorder=3)
            if decisions and row.get(metric) is not None:
                ax.scatter([threshold], [row[metric]], s=31, color=_COLORS[i], marker=_MARKERS[i], zorder=3)
        if key == "LIFT":
            ax.set_ylim(bottom=0)
        if handles:
            ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.23), borderaxespad=0, frameon=False, fontsize=9)
    fig.tight_layout(pad=1.2, w_pad=2.4, h_pad=1.1)
    return _save_panel(fig, dpi=124), (980, round(980 * height / 12))


def write_curve_sections(writer, ws, data, row, *, axis, first_section=1):
    """固定数据集及另一维度后叠图，保证每条线使用所属标签的有效样本。"""
    fixed = "标签" if axis == "模型" else "模型"
    keys = ("数据集", "模型", "标签")
    metrics = {tuple(item[k] for k in keys): item for item in data["performance"]}
    panels = defaultdict(list)
    for series in data["curves"]:
        group = (series["数据集"], series[fixed])
        panels[group].append((series, metrics[tuple(series[k] for k in keys)]))
    section = first_section - 1
    for dataset, name in sorted(panels, key=lambda k: k[0] != data["preferred_dataset"]):
        lines = panels[dataset, name]
        for start in range(0, len(lines), 6):
            part = lines[start : start + 6]
            section += 1
            suffix = f"（第 {start // 6 + 1} 组）" if len(lines) > 6 else ""
            scope = "评估标签" if fixed == "标签" else "模型"
            heading = f"{section}、{dataset}  /  {scope} {name}{suffix}"
            row = _panel_caption(writer, ws, row, heading)
            for index, specs in enumerate((_RANKING, _DECISIONS), 1):
                if not any(series.get(key) for series, _ in part for key, *_ in specs):
                    continue
                subtitle = "ROC、KS、PR、累计 LIFT、增益与概率校准" if index == 1 else f"分类阈值与决策指标（虚线为任务阈值 {data['threshold']:g}）"
                row = _panel_caption(writer, ws, row, f"{section}.{index}、{subtitle}")
                image, size = _panel(part, axis, specs, data["threshold"])
                row = _insert_panel(writer, ws, row, image, size)
    return row


def write_evaluation_chapter(data, writer, ws, destination, with_plots, include_sample_records, loc_cols, result):
    """在单个候选模型的原生报告中汇总所有评估标签，不重新训练、预测或生成第二个模型。"""
    import pandas as pd
    from ._model_layout import chapter_number
    from .model_comparison import _format_sheet, _note, _section, _table

    number = int(ws.title.split("-")[0])
    writer.insert_value2sheet(ws, "B2", value=f"{chapter_number(number)}、多标签评估", style="header_middle")
    writer.insert_hyperlink2sheet(ws, "B2", hyperlink="#'目录'!B2")
    writer.insert_value2sheet(writer.workbook["2-模型性能"], "B3", value="查看多标签评估", style="middle")
    writer.insert_hyperlink2sheet(writer.workbook["2-模型性能"], "B3", hyperlink=f"#'{ws.title}'!B2")
    _section(writer, ws, 5, "1、同一模型的分标签评估")
    _note(writer, ws, 6, f"训练标签为「{data['primary_label']}」。各评估标签共用同一模型的坏样本概率，分类阈值为 {data['threshold']:g}。", end_col=9)
    table = pd.DataFrame(data["performance"]).drop(columns="模型").rename(columns={"标签": "评估标签"})
    table.insert(0, "序号", np.arange(1, len(table) + 1))
    percentages = {"坏样本率", *(m["name"] for m in data["metrics"] if m["percent"])}
    end = _table(writer, ws, table, 7, percentages, freeze=3, colors=["KS"])
    _format_sheet(writer, ws)
    writer.set_freeze_panes(ws, "B4")
    if with_plots:
        write_curve_sections(writer, ws, data, end + 2, axis="标签", first_section=2)
