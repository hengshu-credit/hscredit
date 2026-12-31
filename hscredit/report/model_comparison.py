"""将平台的逐模型、逐标签评估结果编排成可筛选的对比工作簿。"""

import json
from math import ceil
from textwrap import fill

import numpy as np
import pandas as pd
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter, quote_sheetname

from ..excel import ExcelWriter, dataframe2excel
from ..excel.writer import literal_strings
from ._comparison_plots import _COLORS, _insert_panel, _panel_caption, _save_panel, _style_axis
from ._comparison_trends import trend_sections, write_trend_charts
from ._excel_layout import title_pattern
from ._model_layout import chapter_number, configuration_table, fit_report_titles, write_model_contents
from ._parameters import validate_report_output

_PERCENT = {"坏样本率", "样本占比", "金额坏率"}
_AMOUNT = {"金额合计", "有效金额", "坏样本金额"}
_COUNTS = {"样本数", "有效样本数", "排除样本数", "好样本数", "坏样本数", "特征数", "输入特征数", "拆分前主标签排除数", "试验次数"}
_PAPER = "EFF1FF"
_INK = "192448"


def _text(value):
    return ILLEGAL_CHARACTERS_RE.sub("", str(value))


def _section(writer, ws, row, text):
    """与单模型报告一致，章节标题后隔一行写表。"""
    writer.insert_value2sheet(ws, (row, 2), value=_text(text), style="header_middle", horizontal="left")
    return row + 2


def _note(writer, ws, row, text, *, end_col=8):
    writer.insert_value2sheet(ws, (row, 2), _text(text), style="middle", end_space=(row, end_col), horizontal="left", wrap_text=True, auto_height=True)


def _fit_titles(ws):
    # 只合并标题行，防止把以“1、”开头的真实样本名称当作小节标题而吞掉同一行的指标。
    held = []
    for (row, col), cell in ws._cells.items():
        if col == 2 and isinstance(cell.value, str) and title_pattern.match(cell.value) and not cell.style.endswith("header_middle"):
            held.append((cell, cell.value))
            cell.value = None
    fit_report_titles(ws)
    for cell, original in held:
        cell.value = original


def _table(writer, ws, frame, start, percentages, *, freeze=0, colors=None, left=None):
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
        speed="fast",
        auto_filter=bool(freeze),
        left_cols=left,
        percent_cols=[c for c in frame if c in percentages],
        custom_cols=[c for c in frame if c in _COUNTS],
        color_cols=colors,
    )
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
        if cell.row < 7 or cell.style.endswith("header_middle") or not isinstance(cell.value, str) or (len(cell.value) < 18 and "\n" not in cell.value):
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
    _table(writer, ws, table, 7, set(), freeze=4)
    highlight = PatternFill("solid", fgColor=_PAPER)
    font = Font(name=writer.font, size=writer.fontsize, color=writer.theme_color, bold=True)
    specs = {m["name"]: m for m in metrics}
    for row, record in enumerate(rows, 8):
        spec = specs[record["指标"]]
        values = {record[name] for name in models if pd.notna(record[name])}
        best = (max if spec["direction"] == "max" else min)(values) if len(values) > 1 else None
        for col, name in enumerate(models, 6):
            cell = ws.cell(row, col)
            cell.number_format = "0.00%" if spec["percent"] else "0.0000"
            if best is not None and record[name] == best:
                cell.fill = highlight
                cell.font = font


def _draw_chart(writer, ws, row, part, metrics, spans):
    """每个指标使用跨页统一的零基线，负 Gini 向左绘制。缺失值留空，实际零值保留标注。"""
    from matplotlib.ticker import MaxNLocator

    from ..core.viz.style import get_defaults, get_font_sizes
    from ..core.viz.utils import _create_subplots, _threaded_agg_rendering

    models = list(part["模型"].unique())
    datasets = list(part["数据集"].unique())
    sizes = get_font_sizes()
    height = 0.65 + ceil(len(metrics) / 2) * (0.85 + len(datasets) * max(0.86, 0.29 * len(models) + 0.25))
    with _threaded_agg_rendering():
        fig, axes = _create_subplots(ceil(len(metrics) / 2), min(len(metrics), 2), figsize=(11, height), squeeze=False, sharey="row")
    for axis, spec in zip(axes.flat, metrics):
        metric = spec["name"]
        _style_axis(axis)
        axis.set_title(metric, color="#" + writer.theme_color.lstrip("#"), fontsize=sizes["title"], weight="bold")
        panel = part.pivot(index="数据集", columns="模型", values=metric).reindex(index=datasets, columns=models)
        width = 0.78 / len(models)
        lo, hi = spans[metric]
        span = hi - lo
        for i, model in enumerate(models):
            y = np.arange(len(datasets)) + width * (i - (len(models) - 1) / 2)
            values = panel[model].to_numpy(dtype=float)
            axis.barh(y, values, height=width * 0.84, color=_COLORS[i], label=model)
            for pos, value in zip(y, values):
                if np.isfinite(value):
                    sign = 1 if value >= 0 else -1
                    text = format(value, ".2%" if spec["percent"] else ".4f")
                    axis.text(value + sign * 0.015 * span, pos, text, ha="left" if sign == 1 else "right", va="center", color="#" + _INK, fontsize=sizes["annotation"])
        names = [fill(_text(name), width=13, max_lines=3, placeholder="…") for name in datasets]
        axis.set_yticks(np.arange(len(datasets)))
        axis.set_yticklabels([name.replace("$", r"\$") for name in names])
        axis.set_ylim(len(datasets) - 0.5, -0.5)
        axis.set_xlim(lo - (0.25 * span if lo < 0 else 0), hi + 0.25 * span)
        if lo < 0:
            axis.axvline(0, color="#" + _INK, linewidth=0.8)
        ticks = np.linspace(lo, hi, 5) if spec["percent"] else MaxNLocator(nbins=4).tick_values(lo, hi)
        ticks = ticks[(ticks >= lo) & (ticks <= hi)]
        axis.set_xticks(ticks)
        axis.set_xticklabels([format(value, ".0%" if spec["percent"] else ".3g") for value in ticks])
        axis.tick_params(labelsize=sizes["tick"])
    if len(metrics) < axes.size:
        fig.delaxes(axes.flat[-1])
    handles, names = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=min(3, len(models)), frameon=False, fontsize=sizes["legend"])
    fig.tight_layout(rect=(0, 0, 1, 1 - (0.65 if len(models) > 3 else 0.39) / height))
    image = _save_panel(fig, dpi=get_defaults()["dpi"])
    return _insert_panel(writer, ws, row, image, (980, int(980 * height / 11)))


def _chart_blocks(part):
    """小画布分组复用同一评分尺度，限制多模型、多外部样本任务的单幅图尺寸。"""
    models = part["模型"].unique()
    datasets = part["数据集"].unique()
    for i in range(0, len(models), 6):
        for j in range(0, len(datasets), 4):
            mask = part["模型"].isin(models[i : i + 6]) & part["数据集"].isin(datasets[j : j + 4])
            yield part.loc[mask]


def _basic(writer, ws, data, percentages):
    train = data["primary_label"]
    _section(writer, ws, 5, "1、项目目标")
    goal = f"所有候选模型使用同一训练集，训练标签均为「{train}」。"
    if len(data["labels"]) > 1:
        goal += "其他标签仅评估同一批模型的预测表现，不重新训练。"
    _note(writer, ws, 6, goal)
    end = _section(writer, ws, 9, "2、数据样本描述")
    info = {
        "训练标签": train,
        "评估标签": "、".join(row["标签"] for row in data["labels"]),
        "模型名称": "、".join(row["模型"] for row in data["models"]),
        "重点评估样本": data["preferred_dataset"],
        "分类阈值": data["threshold"],
    }
    end = _table(writer, ws, configuration_table(info), end, percentages, left=["配置项", "配置值"])
    for idx, (title, source) in enumerate([("数据集及来源", "datasets"), ("标签定义与样本处理", "labels")], 3):
        end = _section(writer, ws, end + 2, f"{idx}、{title}")
        end = _table(writer, ws, pd.DataFrame(data[source]), end, percentages)
    totals = [row for row in data["distribution"] if row["维度"] == "总体"]
    if totals:
        end = _section(writer, ws, end + 2, "5、数据样本统计")
        _table(writer, ws, pd.DataFrame(totals).drop(columns=["维度", "分组", "样本占比"]), end, percentages)
    writer.set_freeze_panes(ws, "B4")


def _performance(writer, ws, data, performance, percentages, curves):
    """保留主训练口径的重点样本对照，并完整呈现其余标签、样本和指标。"""
    for idx, page in enumerate(curves):
        start = 2 + idx * 4
        writer.insert_value2sheet(ws, (3, start), f"查看{page.title.split('-', 1)[-1]}", style="middle", end_space=(3, start + 3), bold=True, font_color=writer.theme_color)
        writer.insert_hyperlink2sheet(ws, (3, start), hyperlink=f"#{quote_sheetname(page.title)}!B2")
    label, dataset = data["primary_label"], data["preferred_dataset"]
    _section(writer, ws, 5, "1、模型性能验证指标")
    _note(writer, ws, 6, f"训练标签为「{label}」，下表展示各模型在「{dataset}」上对该标签的评估结果。", end_col=9)
    focus = performance[(performance["数据集"] == dataset) & (performance["标签"] == label)]
    columns = ["模型", "有效样本数", "坏样本率", "AUC", "KS", "平均精确率", "Brier", "PSI"]
    end = _table(writer, ws, focus[[c for c in columns if c in performance]].copy(), 7, percentages, colors=["AUC", "KS"])
    selected = next((m for m in data["models"] if m.get("默认模型") == "是"), None)
    if selected:
        score = selected.get("验证AUC")
        validation = f"，{selected.get('验证方式', '验证')} AUC 为 {score:.2%}" if score is not None else ""
        scope = "仅含训练样本，未做样本外评估。" if len(data["datasets"]) == 1 else "训练阶段的验证结果与样本外表现分开评估。"
        _note(writer, ws, end + 1, f"默认模型为{selected['模型']}{validation}。{scope}", end_col=9)
        end += 2
    metrics = {m["name"]: m for m in data["metrics"]}
    names = ["AUC", "KS", "Gini", "平均精确率", "准确率", "精确率", "召回率", "F1", "LIFT@10%", "Brier", "LogLoss", "PSI"]
    ordered = [metrics[key] for key in dict.fromkeys([*names, *metrics]) if key in metrics]
    spans = {}
    for name, spec in metrics.items():
        series = pd.to_numeric(performance[name], errors="coerce")
        lo, hi = min(0, series.min()), max(0, series.max())
        spans[name] = (lo, 1 if spec["percent"] or hi == lo else hi)
    for number, label in enumerate(data["labels"], 2):
        name = label["标签"]
        end = _section(writer, ws, end + 2 if number == 2 else end, f"{number}、各数据集模型效果（{name}，{label['用途']}）")
        block = performance[performance["标签"] == name]
        for part in _chart_blocks(block):
            for start in range(0, len(ordered), 4):
                group = ordered[start : start + 4]
                title = "、".join(m["name"] for m in group)
                end = _panel_caption(writer, ws, end, _text(f"评估标签「{name}」    {title}"), style="middle")
                end = _draw_chart(writer, ws, end, part, group, spans)


def _stability(writer, ws, performance, percentages):
    """训练行与评价行按模型、标签成对对齐。保留同一标签的有效样本口径。"""
    _section(writer, ws, 5, "1、预测概率稳定性与区分度变化")
    baseline = performance["数据集"].iloc[0]
    _note(writer, ws, 6, f"基准为「{baseline}」同一标签的有效样本。变化量等于当前数据集指标减去训练集指标。", end_col=9)
    reference = performance.loc[performance["数据集"] == baseline].set_index(["模型", "标签"])
    table = performance[["模型", "数据集", "标签", "有效样本数", "坏样本率"]].copy()
    if "PSI" in performance:
        table["PSI"] = performance["PSI"]
    for key in ("AUC", "KS"):
        other = performance["数据集"] != baseline
        train = reference[key].reindex(pd.MultiIndex.from_frame(performance[["模型", "标签"]])).to_numpy(dtype=float)
        table[f"训练集{key}"] = train
        table[key] = performance[key]
        table[f"{key}变化"] = (pd.to_numeric(performance[key]) - train).where(other)
        if key in percentages:
            percentages = percentages | {f"训练集{key}", f"{key}变化"}
    _table(writer, ws, table, 7, percentages, freeze=3, colors=["PSI"])


def _models(writer, ws, data, percentages):
    _section(writer, ws, 5, "1、模型选型")
    _note(writer, ws, 6, "各模型使用相同训练标签。验证 AUC 来自训练阶段，入模特征和训练过程详见各模型的独立报告。")
    end = _table(writer, ws, pd.DataFrame(data["models"]), 7, percentages, freeze=1)
    parameters = []
    for item in data["models"]:
        raw = item.get("模型参数")
        if not raw:
            continue
        try:
            values = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError:
            values = raw
        entries = configuration_table(values if isinstance(values, dict) else {"模型参数": values})
        entries.insert(0, "模型", item["模型"])
        parameters.append(entries)
    if parameters:
        end = _section(writer, ws, end + 2, "2、模型参数")
        _table(writer, ws, pd.concat(parameters, ignore_index=True), end, percentages, left=["配置项", "配置值"])


def _glossary(writer, ws, data, percentages):
    _section(writer, ws, 5, "1、模型评估指标")
    _note(writer, ws, 6, f"各标签按有效样本独立评估。坏样本概率大于或等于 {data['threshold']:g} 时判为坏样本。", end_col=4)
    definitions = [{"指标": m["name"], "方向": "越高越好" if m["direction"] == "max" else "越低越好", "指标定义": m["description"]} for m in data["metrics"]]
    end = _table(writer, ws, pd.DataFrame(definitions), 7, percentages, freeze=1, left=["指标定义"])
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
    end = _section(writer, ws, end + 2, "2、样本统计口径")
    end = _table(writer, ws, pd.DataFrame(samples), end, percentages, left=["定义"])
    if data.get("curves"):
        end = _section(writer, ws, end + 2, "3、曲线读法")
        rows = [
            ("ROC", "假阳性率", "对应阈值下的真阳性率。"),
            ("KS", "高风险名单占比", "累计坏样本占比与累计好样本占比之差的绝对值。"),
            ("PR", "召回率", "对应召回率下的精确率。平均精确率按召回率增量加权。"),
            ("LIFT", "高风险名单占比", "名单内坏率 ÷ 总体坏率。人数向上取整，边界同分按比例分配。"),
            ("增益", "高风险名单占比", "累计捕获的坏样本数 ÷ 全部坏样本数。名单划分与 LIFT 一致。"),
            ("校准", "平均预测概率", "将 0 至 1 的预测概率按等宽分成十组，展示有样本各组的实际坏率。"),
            ("分类指标", "分类阈值", "准确率、精确率、召回率及 F1 随分类阈值变化。"),
        ]
        _table(writer, ws, pd.DataFrame(rows, columns=["曲线", "横轴", "纵轴及说明"]), end, percentages, left=["纵轴及说明"])


def _chapters(writer, data, detail_title, trends):
    """沿用 ModelReport 目录、序号、版本信息及回链。自定义明细表名冲突时仅调整同名附页。"""
    sections = [
        ("基本信息", "项目目标、数据集来源、训练与评估标签、样本统计"),
        ("模型性能", "重点样本的验证指标及各标签的分数据集对比图"),
        ("模型对比", "按模型、数据集、标签筛选的完整指标明细"),
        ("稳定性分析", "相对训练样本的预测概率偏移与区分度变化"),
        ("模型摘要", "选型、验证得分、训练参数及主要特征"),
        ("样本分布", "总体、时间与业务分组的件数及金额分布"),
        ("指标横评", "同一样本、同一标签下各模型的指标对照"),
        ("指标口径", "各项指标的定义、比较方向与分母"),
    ]
    if data.get("curves"):
        sections.append(("多模型曲线", "固定数据集和评估标签，对比各模型表现"))
        if len(data["labels"]) > 1:
            sections.append(("多标签曲线", "固定数据集和已拟合模型，对比各评估标签"))
    sections.extend(trends)
    entries = []
    for number, (name, note) in enumerate(sections, 1):
        title = f"{number}-{name}"
        title = detail_title if number == 3 else title + " (2)" if title == detail_title else title
        entries.append({"序号": number, "内容": title, "备注": note})
    model_names = "、".join(item["模型"] for item in data["models"])
    write_model_contents(writer, pd.DataFrame(entries), model_names, title="模型对比报告")
    contents = writer.workbook["目录"]
    if detail_title == "目录":
        contents.title = "目录 (2)"
    if "'" in detail_title:
        writer.insert_hyperlink2sheet(contents, "C7", hyperlink=f"#{quote_sheetname(detail_title)}!B2")
    if len(model_names) > 35:
        row = len(entries) + 8
        contents.cell(row, 3).alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        writer.adjust_rows_height(contents, rows=row)
    main_titles = {"模型性能": "模型性能评估", "稳定性分析": "模型稳定性分析", "模型摘要": "模型选型及参数"}
    pages = []
    for entry, (name, _) in zip(entries, sections):
        ws = writer.get_sheet_by_name(entry["内容"])
        title = f"{chapter_number(entry['序号'])}、{main_titles.get(name, name)}"
        writer.insert_value2sheet(ws, "B2", value=title, style="header_middle")
        writer.insert_hyperlink2sheet(ws, "B2", hyperlink=f"#{quote_sheetname(contents.title)}!B2")
        if name in ("模型性能", "多模型曲线", "多标签曲线", "时间趋势", "分组对比"):
            for col in range(2, 10):
                writer.set_column_width(ws, col, 18)
            writer.set_freeze_panes(ws, "B4")
        pages.append(ws)
    return pages


def _trends(writer, pages, data, summary, percentages):
    """趋势图和明细互链，保留单模型、数据集、标签、分组、期间交叉的全量明细。"""
    detail = pages[-1]
    for idx, ws in enumerate(pages):
        start = 2 + idx * 3
        name = ws.title.split("-", 1)[-1]
        writer.insert_value2sheet(summary, (4, start), f"查看{name}", style="middle", end_space=(4, min(9, start + 2)), bold=True, font_color=writer.theme_color)
        writer.insert_hyperlink2sheet(summary, (4, start), hyperlink=f"#{quote_sheetname(ws.title)}!B2")
        if ws is not detail:
            write_trend_charts(writer, ws, data, detail, time=name.startswith("时间趋势"))
    _section(writer, detail, 5, "1、分组与时间的模型评估指标")
    _note(writer, detail, 6, "各维度独立评估。PSI 的基准是同一模型、同一评估标签的全部有效训练样本。", end_col=9)
    _table(writer, detail, pd.DataFrame(data["trends"]), 7, percentages, freeze=3, colors=["KS", "AUC", "PSI"])


def write_model_comparison(path, comparison, *, sheet=None):
    """用模型报告的目录与章节版式导出页面评估结果，sheet 指定全指标明细页名。"""
    path, title = validate_report_output(path, sheet, default="3-模型对比")
    data = comparison
    percentages = _PERCENT | {m["name"] for m in data["metrics"] if m["percent"]}
    if "AUC" in percentages:
        percentages.add("验证AUC")
    performance = pd.DataFrame(data["performance"])
    with literal_strings(), ExcelWriter() as writer:
        if writer.style_sheet is not None and writer.style_sheet.title == title:
            writer.style_sheet.title = "_样式"
        trends = trend_sections(data)
        pages = _chapters(writer, data, title, trends)
        intro, summary, detail, stability, models, groups, matrix, glossary, *curves = pages[: len(pages) - len(trends)]
        trend_pages = pages[len(pages) - len(trends) :]
        _basic(writer, intro, data, percentages)
        _performance(writer, summary, data, performance, percentages, curves)
        _section(writer, detail, 5, "1、模型评估指标明细")
        _note(writer, detail, 6, "筛选同一数据集与标签后，可按任一指标对模型排序。")
        _table(writer, detail, performance.copy(), 7, percentages, freeze=3)
        _stability(writer, stability, performance, percentages)
        _models(writer, models, data, percentages)
        _section(writer, groups, 5, "1、样本分布情况")
        _note(writer, groups, 6, "总体、时间及业务分组各自统计。同一数据集的不同维度、不同标签不能累加。")
        _table(writer, groups, pd.DataFrame(data["distribution"]), 7, percentages, freeze=4, colors=["样本占比", "坏样本率"])
        _section(writer, matrix, 5, "1、分数据集与标签的指标对照")
        _note(writer, matrix, 6, "蓝色粗体表示该行最优值。全部相同或仅有一个有效值时不标色。", end_col=5 + len(data["models"]))
        _matrix(writer, matrix, performance, data["metrics"])
        _glossary(writer, glossary, data, percentages)
        if curves:
            from ._comparison_plots import write_curve_sections

            for ws, axis in zip(curves, ("模型", "标签")):
                write_curve_sections(writer, ws, data, 5, axis=axis)
        if trends:
            _trends(writer, trend_pages, data, summary, percentages)
        for ws in pages:
            _fit_titles(ws)
            if ws not in [summary, *curves, *trend_pages[:-1]]:
                _format_sheet(writer, ws, glossary=ws is glossary)
        writer.set_filename(path)
