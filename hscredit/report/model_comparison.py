"""将平台的逐模型、逐标签评估结果编排成可筛选的对比工作簿。"""

from io import BytesIO
from math import ceil
from textwrap import fill

import numpy as np
import pandas as pd
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter, quote_sheetname

from ..excel import ExcelWriter, dataframe2excel
from ..excel.writer import literal_strings
from ._parameters import validate_report_output

_PERCENT = {"坏样本率", "样本占比", "金额坏率"}
_AMOUNT = {"金额合计", "有效金额", "坏样本金额"}
_COUNTS = {"样本数", "有效样本数", "排除样本数", "好样本数", "坏样本数", "特征数", "输入特征数", "拆分前主标签排除数", "试验次数"}
_PAPER = "EFF1FF"
_INK = "192448"


def _text(value):
    return ILLEGAL_CHARACTERS_RE.sub("", str(value))


def _banner(writer, ws, row, start, end, text, *, main=False, height=26, center=False, link=None):
    """统一标题、导航与说明的样式，长标签及样本来源允许自动换行。"""
    writer.insert_value2sheet(
        ws,
        (row, start),
        _text(text),
        end_space=(row, end),
        style=None,
        horizontal="center" if center else "left",
        vertical="center",
        indent=0 if center else 1,
        wrap_text=True,
        font_name=writer.font,
        font_size=14 if main else 10,
        bold=main or bool(link) or center,
        font_color="FFFFFF" if main else writer.theme_color if link else _INK,
        background_color=writer.theme_color if main else "FFFFFF" if link else _PAPER,
        row_height=height,
    )
    if link:
        writer.insert_hyperlink2sheet(ws, (row, start), hyperlink=f"#{quote_sheetname(link)}!B2")


def _table(writer, ws, frame, start, percentages, *, freeze=0, colors=None):
    """仅调整显示格式，保留原始数值、空值和逐行的筛选能力。"""
    text = [name for name, series in frame.items() if not pd.api.types.is_numeric_dtype(series)]
    for name in text:
        frame[name] = frame[name].map(lambda value: _text(value) if isinstance(value, str) else value)
    end, _ = dataframe2excel(
        frame,
        writer,
        sheet_name=ws,
        start_row=start,
        decimal=None,
        auto_filter=bool(freeze),
        percent_cols=[c for c in frame if c in percentages],
        custom_cols=[c for c in frame if c in _COUNTS],
        color_cols=colors,
    )
    writer.set_row_height(ws, start, 25)
    if freeze:
        writer.set_freeze_panes(ws, (start + 1, 2 + freeze))
    for col, name in enumerate(frame, 2):
        if name in percentages or name in _COUNTS or name in text:
            continue
        if name in _AMOUNT or pd.api.types.is_float_dtype(frame[name]):
            letter = get_column_letter(col)
            writer.set_number_format(ws, f"{letter}{start+1}:{letter}{end-1}", "#,##0.00" if name in _AMOUNT else "0.0000")
    return end


def _format_sheet(writer, ws, *, glossary=False):
    """模板列宽按实际值计算，超长字段及模型参数在同一格换行。"""
    writer.adjust_columns_width(ws, start_col=2, end_col=ws.max_column, min_width=16, max_width=48, extra_padding=5)
    if glossary:
        writer.set_column_width(ws, "D", 80)
    wrapped = {}
    align = Alignment(horizontal="left", vertical="center", wrap_text=True)
    for cell in ws._cells.values():
        if cell.row < 5 or not isinstance(cell.value, str) or (len(cell.value) < 18 and "\n" not in cell.value):
            continue
        width = ws.column_dimensions[cell.column_letter].width - 2
        lines = sum(max(1, ceil(writer._calculate_content_width(line, max_width=32767) / width)) for line in cell.value.split("\n"))
        if lines > 1:
            cell.alignment = align
            wrapped[cell.row] = max(wrapped.get(cell.row, 0), lines)
    for row, lines in wrapped.items():
        writer.set_row_height(ws, row, min(400, 15 * lines + 6))


def _matrix(writer, ws, performance, metrics):
    """同一数据集、标签、指标在一行比较。缺失、单个有效值或全部并列时不标色。"""
    models = list(performance["模型"].unique())
    rows = []
    for (dataset, label), part in performance.groupby(["数据集", "标签"], sort=False):
        by_model = part.set_index("模型")
        for metric in metrics:
            name = metric["name"]
            direction = "越高越好" if metric["direction"] == "max" else "越低越好"
            rows.append({"数据集": dataset, "标签": label, "指标": name, "方向": direction, **by_model[name].to_dict()})
    table = pd.DataFrame(rows, columns=["数据集", "标签", "指标", "方向", *models])
    _table(writer, ws, table, 5, set(), freeze=4)
    highlight = PatternFill("solid", fgColor=_PAPER)
    font = Font(name=writer.font, size=writer.fontsize, color=writer.theme_color, bold=True)
    specs = {m["name"]: m for m in metrics}
    for row, record in enumerate(rows, 6):
        spec = specs[record["指标"]]
        values = {record[name] for name in models if pd.notna(record[name])}
        best = (max if spec["direction"] == "max" else min)(values) if len(values) > 1 else None
        for col, name in enumerate(models, 6):
            cell = ws.cell(row, col)
            cell.number_format = "0.00%" if spec["percent"] else "0.0000"
            if best is not None and record[name] == best:
                cell.fill = highlight
                cell.font = font


def _draw_chart(writer, ws, row, part, percentages):
    """用独立 Agg 画布绘制按样本集分组的比较图，嵌入 PNG 供工作簿和平台预览共用。"""
    from ..core.viz.style import get_defaults, get_font_sizes
    from ..core.viz.utils import _create_subplots, _threaded_agg_rendering, get_series_colors, setup_axis_style

    models = list(part["模型"].unique())
    datasets = list(part["数据集"].unique())
    sizes, colors = get_font_sizes(), get_series_colors(len(models))
    height = 1.45 + len(datasets) * max(0.86, 0.29 * len(models) + 0.25)
    with _threaded_agg_rendering():
        fig, axes = _create_subplots(1, 2, figsize=(11, height), sharey=True)
    for axis, metric in zip(axes, ("AUC", "KS")):
        setup_axis_style(axis, hide_top_right=True)
        axis.set_title(metric, color="#" + writer.theme_color.lstrip("#"), fontsize=sizes["title"], weight="bold")
        panel = part.pivot(index="数据集", columns="模型", values=metric).reindex(index=datasets, columns=models)
        width = 0.78 / len(models)
        fmt = ".2%" if metric in percentages else ".4f"
        for i, model in enumerate(models):
            y = np.arange(len(datasets)) + width * (i - (len(models) - 1) / 2)
            values = panel[model].to_numpy(dtype=float)
            axis.barh(y, values, height=width * 0.84, color=colors[i], label=model)
            for pos, value in zip(y, values):
                if np.isfinite(value):
                    axis.text(value + 0.015, pos, format(value, fmt), va="center", color="#" + _INK, fontsize=sizes["annotation"])
        ticks = [fill(_text(name), width=13, max_lines=3, placeholder="…") for name in datasets]
        axis.set_yticks(np.arange(len(datasets)))
        axis.set_yticklabels([name.replace("$", r"\$") for name in ticks])
        axis.set_ylim(len(datasets) - 0.5, -0.5)
        axis.set_xlim(0, 1.21)
        ticks = np.linspace(0, 1, 5)
        axis.set_xticks(ticks)
        axis.set_xticklabels([format(value, ".0%" if metric in percentages else ".2f") for value in ticks])
        axis.tick_params(labelsize=sizes["tick"])
        axis.set_axisbelow(True)
        axis.grid(False)
        axis.grid(axis="x", color="#DCE0F0", linestyle="--", alpha=0.7)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=min(3, len(models)), frameon=False, fontsize=sizes["legend"])
    fig.tight_layout(rect=(0, 0, 1, 1 - (0.65 if len(models) > 3 else 0.39) / height))
    image = BytesIO()
    fig.savefig(image, format="png", dpi=get_defaults()["dpi"])
    fig.clear()
    image.seek(0)
    end, _ = writer.insert_pic2sheet(ws, image, (row, 2), figsize=(920, int(920 * height / 11)))
    return end


def _chart_blocks(part):
    """小画布分组复用同一评分尺度，限制多模型、多外部样本任务的单幅图尺寸。"""
    models = part["模型"].unique()
    datasets = part["数据集"].unique()
    for i in range(0, len(models), 6):
        for j in range(0, len(datasets), 4):
            mask = part["模型"].isin(models[i : i + 6]) & part["数据集"].isin(datasets[j : j + 4])
            yield part.loc[mask]


def _overview(writer, ws, data, pages, performance, percentages):
    for col, width in enumerate((24, 17, 16, 16, 16, 17, 16, 17), 2):
        writer.set_column_width(ws, col, width)
    _banner(writer, ws, 2, 2, 9, "HSCredit    |    模型对比报告", main=True, height=36)
    for col, key, title in ((2, "models", "候选模型"), (4, "datasets", "数据集"), (6, "labels", "标签"), (8, "metrics", "评估指标")):
        _banner(writer, ws, 3, col, col + 1, f"{title}    {len(data[key])}", center=True)
    for (start, end), page, title in zip(((2, 3), (4, 4), (5, 6), (7, 7), (8, 8), (9, 9)), pages, ("数据集与标签", "样本分布", "模型对比", "指标横评", "模型摘要", "指标口径")):
        _banner(writer, ws, 4, start, end, title, center=True, link=page.title)
    writer.set_freeze_panes(ws, "B5")
    label, dataset = data["primary_label"], data["preferred_dataset"]
    _banner(writer, ws, 6, 2, 9, f"核心指标    /    {dataset}    ·    主标签 {label}    ·    分类阈值 {data['threshold']:g}")
    focus = performance[(performance["数据集"] == dataset) & (performance["标签"] == label)]
    columns = ["模型", "有效样本数", "坏样本率", "AUC", "KS", "平均精确率", "Brier", "PSI"]
    end = _table(writer, ws, focus[[c for c in columns if c in performance]].copy(), 7, percentages, colors=["AUC", "KS"])
    selected = next((m for m in data["models"] if m.get("默认模型") == "是"), None)
    if selected:
        score = selected.get("验证AUC")
        validation = f"    ·    {selected.get('验证方式', '验证')} AUC {score:.2%}" if score is not None else ""
        scope = "仅含训练样本，未做样本外评估。" if len(data["datasets"]) == 1 else "各标签共用已拟合的模型。"
        _banner(writer, ws, end, 2, 9, f"默认模型    {selected['模型']}{validation}    ·    {scope}")
        end += 1
    for label in data["labels"]:
        name = label["标签"]
        block = performance[performance["标签"] == name]
        for part in _chart_blocks(block):
            _banner(writer, ws, end + 1, 2, 9, f"模型区分度    /    {name}    ·    {label['用途']}")
            end = _draw_chart(writer, ws, end + 2, part, percentages)
    _banner(writer, ws, end + 1, 2, 9, "查看各标签、各数据集的完整指标", center=True, link=pages[2].title)


def write_model_comparison(path, comparison, *, sheet=None):
    """输出模型对比报告，逐标签复用页面评估结果，sheet 可指定全指标明细页名。"""
    path, title = validate_report_output(path, sheet, default="模型对比")
    data = comparison
    percentages = _PERCENT | {m["name"] for m in data["metrics"] if m["percent"]}
    if "AUC" in percentages:
        percentages.add("验证AUC")
    performance = pd.DataFrame(data["performance"])
    sections = [
        ("数据集与标签", "先核对样本来源与标签定义。训练标签决定拟合样本，其他标签仅用于评估。"),
        ("样本分布", "按数据集、标签与维度筛选。总体与各分组分别统计，同一批样本不能跨维度累加。"),
        (title, "每行对应一个模型、数据集与标签。筛选同一数据集和标签后，可按任一指标排序。"),
        ("指标横评", "每行比较同一口径下的各模型。蓝色粗体表示该行最优值，全部相同或仅有一个有效值时不标色。"),
        ("模型摘要", "验证得分来自训练阶段。跨数据集表现见模型对比，详细参数和特征分析见各模型报告。"),
        ("指标口径", f"指标以各标签的有效样本为准。坏样本概率大于或等于 {data['threshold']:g} 时判为坏样本。"),
    ]
    with literal_strings(), ExcelWriter() as writer:
        if writer.style_sheet is not None and writer.style_sheet.title == title:
            writer.style_sheet.title = "_样式"
        cover = writer.get_sheet_by_name("报告概览" if title != "报告概览" else "报告概览 (2)")
        pages = []
        for index, (name, explanation) in enumerate(sections, 1):
            actual = name if index == 3 or name != title else f"{name} (2)"
            ws = writer.get_sheet_by_name(actual)
            pages.append(ws)
            _banner(writer, ws, 2, 2, 2, "返回概览", center=True, height=32, link=cover.title)
            _banner(writer, ws, 2, 3, 7, f"{index:02d}    {name}", main=True, height=32)
            _banner(writer, ws, 3, 2, 7, explanation, height=36)
        for ws in (cover, *pages):
            ws.sheet_view.showGridLines = False
            ws.sheet_view.zoomScale = 90
            ws.sheet_properties.pageSetUpPr.fitToPage = True
            ws.page_setup.orientation = "landscape"
            ws.page_setup.fitToWidth = 1
            ws.page_setup.fitToHeight = 0
            writer.set_column_width(ws, 1, 3)
            writer.set_row_height(ws, 1, 8)
        intro, groups, detail, matrix, models, glossary = pages
        _overview(writer, cover, data, pages, performance, percentages)
        end = _table(writer, intro, pd.DataFrame(data["datasets"]), 5, percentages)
        _banner(writer, intro, end + 1, 2, 7, "标签定义与样本处理")
        _table(writer, intro, pd.DataFrame(data["labels"]), end + 2, percentages)
        writer.set_freeze_panes(intro, "C4")
        _table(writer, groups, pd.DataFrame(data["distribution"]), 5, percentages, freeze=4, colors=["样本占比", "坏样本率"])
        _table(writer, detail, performance.copy(), 5, percentages, freeze=3)
        _matrix(writer, matrix, performance, data["metrics"])
        _table(writer, models, pd.DataFrame(data["models"]), 5, percentages, freeze=1)
        definitions = [{"指标": m["name"], "方向": "越高越好" if m["direction"] == "max" else "越低越好", "指标定义": m["description"]} for m in data["metrics"]]
        end = _table(writer, glossary, pd.DataFrame(definitions), 5, percentages, freeze=1)
        samples = [
            {"样本统计项": "样本占比", "统计对象": "件数", "定义": "本组样本数 ÷ 当前数据集样本数。"},
            {"样本统计项": "有效样本数", "统计对象": "件数", "定义": "根据该标签的缺失和灰样本配置处理后，实际参与评估的样本数。"},
            {"样本统计项": "坏样本率", "统计对象": "件数", "定义": "坏样本数 ÷ 有效样本数。"},
        ]
        if data["distribution"] and "金额合计" in data["distribution"][0]:
            samples.extend(
                [
                    {"样本统计项": "金额合计", "统计对象": "金额", "定义": "本组所有样本的金额之和，包含本标签排除的样本。"},
                    {"样本统计项": "有效金额", "统计对象": "金额", "定义": "本组有效样本对应的金额之和。"},
                    {"样本统计项": "金额坏率", "统计对象": "金额", "定义": "坏样本金额 ÷ 有效金额。"},
                ]
            )
        _table(writer, glossary, pd.DataFrame(samples), end + 1, percentages)
        for ws in pages:
            _format_sheet(writer, ws, glossary=ws is glossary)
        writer.set_filename(path)
