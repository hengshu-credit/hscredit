"""模型报告的参数展开与长文本排版，保留数值和既有主题。"""

import copy
import math
import unicodedata
from datetime import date as calendar_date

import pandas as pd
import numpy as np
from openpyxl.cell.cell import MergedCell
from openpyxl.drawing.spreadsheet_drawing import TwoCellAnchor
from openpyxl.utils import get_column_letter
from openpyxl.utils.cell import coordinate_to_tuple
import re


def write_model_contents(writer, contents, model_name, title="模型评估报告"):
    """分类与回归报告共用目录版式、导航链接及版本信息。"""
    from ..excel import dataframe2excel

    worksheet = writer.get_sheet_by_name("目录")
    worksheet.sheet_view.showGridLines = False
    end_row, _ = writer.insert_value2sheet(worksheet, "B2", value=title, style="header_middle", end_space="D2")
    end_row, _ = dataframe2excel(
        contents,
        writer,
        sheet_name=worksheet,
        start_row=end_row + 1,
        index=False,
        left_cols=["内容", "备注"],
        speed="fast",
    )
    for offset, name in enumerate(contents["内容"]):
        cell = (end_row - len(contents) + offset, 3)
        hyperlink = f"#'{name}'!B2"
        try:
            writer.insert_hyperlink2sheet(worksheet, cell, hyperlink=hyperlink)
        except Exception as exc:
            coordinate = writer.get_cell_space(cell)
            raise RuntimeError(f"生成目录链接失败 [工作表=目录, 单元格={coordinate}, 目标={hyperlink}]") from exc

    row = end_row + 1
    for label, value in (
        ("版本号:", "V1.0"),
        ("创建日期:", calendar_date.today().strftime("%Y-%m-%d")),
        ("模型名称:", model_name),
    ):
        writer.insert_value2sheet(worksheet, (row, 2), value=label, style="middle", end_space=(row, 2))
        row, _ = writer.insert_value2sheet(worksheet, (row, 3), value=value, style="middle", end_space=(row, 4))
    writer.adjust_columns_width(worksheet, start_col=2, end_col=4)


def chapter_number(number):
    """章节主标题采用中文序号，小节从 1 独立编号。"""
    digits = "零一二三四五六七八九"
    number = int(number)
    if number < 10:
        return digits[number]
    if number < 20:
        return "十" + (digits[number % 10] if number % 10 else "")
    if number < 100:
        return digits[number // 10] + "十" + (digits[number % 10] if number % 10 else "")
    return str(number)


def fit_report_titles(worksheet):
    """标题固定在 B 列，按层级覆盖本节真实表格和图片宽度。"""
    headings = []
    right = {}
    for (row, col), cell in worksheet._cells.items():
        if cell.value is None:
            continue
        right[row] = max(right.get(row, 0), col)
        if col != 2:
            continue
        match = re.match(r"^([一二三四五六七八九十]+|\d+(?:\.\d+)*)、", str(cell.value or ""))
        if match:
            headings.append((cell.row, 0 if cell.row == 2 else match[1].count(".") + 1))
    headings.sort()
    heading_rows = {row for row, _ in headings}
    old_titles = {}
    merged = []
    for area in worksheet.merged_cells.ranges:
        if area.min_row in heading_rows:
            if area.min_row == area.max_row and area.min_col == 2:
                old_titles[area.min_row] = area
        else:
            merged.append(area)
    for picture in worksheet._images:
        if isinstance(picture.anchor, TwoCellAnchor):
            pic_row = picture.anchor._from.row + 1
            end = picture.anchor.to
            right[pic_row] = max(right.get(pic_row, 0), end.col + int(end.colOff > 0))
            continue
        if isinstance(picture.anchor, str):
            pic_row, column = coordinate_to_tuple(picture.anchor)
            width = picture.width
        else:
            pic_row, column = picture.anchor._from.row + 1, picture.anchor._from.col + 1
            width = picture.anchor.ext.cx / 9525
        while width > 0:
            dim = worksheet.column_dimensions.get(get_column_letter(column))
            if dim is None:
                dim = max((d for d in worksheet.column_dimensions.values() if (d.min or 0) <= column <= (d.max or 0)), key=lambda d: d.min or 0, default=None)
            width -= (dim.width if dim else worksheet.sheet_format.defaultColWidth or 13) * 7 + 5
            column += 1
        right[pic_row] = max(right.get(pic_row, 0), column - 1)
    # 图片锚点可能在最后一行有值的单元格之后。
    last_row = max(right, default=0)
    for index, (start, level) in enumerate(headings):
        stop = next((row for row, depth in headings[index + 1 :] if depth <= level), None)
        last = max((right.get(row, 0) for row in range(start + 1, stop or last_row + 1)), default=0) or 4
        for area in merged:
            if area.min_row > start and (stop is None or area.max_row < stop):
                last = max(last, area.max_col)
        existing = old_titles.get(start)
        if existing is not None:
            if existing.max_col == last:
                continue
            worksheet.unmerge_cells(str(existing))
        if last > 2:
            worksheet.merge_cells(start_row=start, start_column=2, end_row=start, end_column=last)


def record_identifier(value):
    """定位字段按文本导出，避免长整型标识在 Excel 中被舍入或显示为科学计数。"""
    if pd.isna(value):
        return None
    if isinstance(value, (float, np.floating)) and np.isfinite(value) and value.is_integer():
        return str(int(value))
    return str(value)


def configuration_table(mapping):
    """按配置路径逐项展示嵌套信息，避免把整个模型字典写进一个单元格。"""
    rows = []

    def append(name, value):
        if isinstance(value, dict) and value:
            for key, item in value.items():
                append(f"{name}.{key}" if name else str(key), item)
        elif isinstance(value, (list, tuple)) and value:
            for index, item in enumerate(value):
                append(f"{name}[{index}]", item)
        else:
            if isinstance(value, str) and not value:
                value = '""'
            rows.append(
                {
                    "配置项": name,
                    "配置值": str(value) if value is None or isinstance(value, (dict, list, tuple)) else value,
                }
            )

    for name, value in mapping.items():
        append(str(name), value)
    return pd.DataFrame(rows, columns=["配置项", "配置值"])


def fit_metadata_sheet(worksheet, default_column_width=None, *, label_widths=(40, 60)):
    """限定参数/过程页宽度并匹配换行高度；不调整图表和业务指标格式。"""
    worksheet.sheet_view.showGridLines = False
    # 模板 C:XFD 共用一条列样式。调整 C 的列宽不能意外把所有空白列一起拉宽。
    last_column = worksheet.max_column
    for key, dimension in list(worksheet.column_dimensions.items()):
        first = dimension.min or worksheet[key + "1"].column
        last = dimension.max or first
        if last <= first or first > last_column:
            continue
        for column in range(first, min(last, last_column) + 1):
            name = get_column_letter(column)
            if name not in worksheet.column_dimensions or name == key:
                part = copy.copy(dimension)
                part.index = name
                part.min = part.max = column
                worksheet.column_dimensions[name] = part
        if last > last_column:
            name = get_column_letter(last_column + 1)
            tail = copy.copy(dimension)
            tail.index, tail.min, tail.max = name, last_column + 1, last
            if default_column_width is not None:
                tail.width = default_column_width
            worksheet.column_dimensions[name] = tail

    def width(value):
        return sum(2 if unicodedata.east_asian_width(char) in {"F", "W"} else 1 for char in str(value))

    formats = {"0.0000": ".4f", "0.00E+00": ".2E", "0.00%": ".2%"}

    def display_width(cell):
        if isinstance(cell.value, (int, float)) and cell.number_format in formats:
            return len(format(cell.value, formats[cell.number_format]))
        return max(width(line) for line in str(cell.value).splitlines() or [""])

    merged = {cell.coordinate for area in worksheet.merged_cells.ranges for row in worksheet.iter_rows(min_row=area.min_row, max_row=area.max_row, min_col=area.min_col, max_col=area.max_col) for cell in row}
    for column in range(2, worksheet.max_column + 1):
        cells = [row[0] for row in worksheet.iter_rows(min_col=column, max_col=column) if not isinstance(row[0], MergedCell) and row[0].value is not None and row[0].coordinate not in merged]
        desired = max((display_width(cell) + 2 for cell in cells), default=12)
        limit = label_widths[column - 2] if column in (2, 3) else 36
        worksheet.column_dimensions[get_column_letter(column)].width = min(limit, max(14, desired))
    for row in worksheet:
        required = worksheet.row_dimensions[row[0].row].height or 15
        for cell in row:
            if isinstance(cell, MergedCell) or not isinstance(cell.value, str) or cell.coordinate in merged:
                continue
            available = max(8, worksheet.column_dimensions[cell.column_letter].width - 2)
            lines = sum(max(1, math.ceil(width(line) / available)) for line in cell.value.splitlines() or [""])
            if lines > 1:
                alignment = copy.copy(cell.alignment)
                alignment.wrap_text = True
                alignment.vertical = "center"
                cell.alignment = alignment
                required = max(required, lines * ((cell.font.sz or 10) + 3) + 3)
        worksheet.row_dimensions[row[0].row].height = min(409, required)
