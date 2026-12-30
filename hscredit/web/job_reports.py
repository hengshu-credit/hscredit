"""任务管理模块的 Excel 报告导出和分页预览。"""

import json
import mimetypes
import re
from bisect import bisect_left, bisect_right
from contextlib import closing
from datetime import datetime, timedelta
from functools import lru_cache
from io import BytesIO
from xml.etree import ElementTree
from xml.parsers import expat
from zipfile import ZipFile

import pandas as pd
from openpyxl import load_workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.cell.read_only import ReadOnlyCell
from openpyxl.drawing.image import Image
from openpyxl.packaging.relationship import get_dependents, get_rels_path
from openpyxl.utils import get_column_letter, range_boundaries
from openpyxl.worksheet._reader import WorkSheetParser

from hscredit.excel import ExcelWriter, dataframe2excel
from hscredit.excel.writer import _metric_color_role, _report_color_styles, _write_feature_summary
from .workbook_formats import cell_format, sheet_formats, window_formats


def scatter_rows(axes, points):
    rows = []
    for point in points:
        row = {}
        for index, (axis, value) in enumerate(zip(axes, point["values"]), 1):
            if "categories" in axis:
                value = axis["categories"][int(value)]
            elif axis["kind"] == "date":
                value = (datetime(1970, 1, 1) + timedelta(milliseconds=value)).isoformat() + "Z"
            row[f"坐标{index} · {axis['name']}"] = value
        rows.append({**row, "分组标签": point["label"]})
    return rows


def result_tables(result):
    """从任务已发布的结果取数，兼容早期只保存 JSON 的任务。"""
    # 画布没有显式报告时，用已有节点清单生成工作簿目录，纯模型流程也能查到训练规模和制品。
    overview = []
    for node_id, output in result.get("node_outputs", {}).items():
        for port in output.get("ports", {}).values():
            if port.get("aggregate"):
                continue
            overview.append(
                {
                    "步骤": port["step"],
                    "节点或分区": port.get("label") or node_id,
                    "结果摘要": "、".join(f"{key} {value}" for key, value in port.get("summary", {}).items()),
                    "结果表": "、".join(port.get("tables", [])),
                    "结果文件": "、".join(port.get("files", [])),
                }
            )
    if overview:
        yield "节点结果总览", overview
    yield from result.get("tables", {}).items()
    for sample, panels in result.get("pair_distributions", {}).items():
        for panel in panels:
            prefix = f"{sample} / {panel['feature']}"
            yield f"{prefix} / 二维轴分箱", panel["rows"]
            yield f"{prefix} / 原始分布", panel["distribution"]
    names = result.get("interaction", {}).get("feature_map") or result.get("exploration", {}).get("feature_map", {})

    def display_name(field):
        alias = names.get(field)
        return f"{field}（{alias}）" if alias and alias != field else field

    if "exploration" in result:
        eda = result["exploration"]
        yield "探索概况", [{"字段": display_name(eda.get("feature")), "样本数": eda.get("rows"), "有效数": eda.get("valid"), "缺失数": eda.get("missing"), "无效数": eda.get("invalid"), "分布说明": eda.get("distribution_note")}]
        yield "样本分布", eda.get("distribution", [])
        if "correlation" in eda:
            matrix = eda["correlation"]
            label = "字段名"
            while label in matrix.get("columns", []):
                label = "_" + label
            yield "相关性矩阵", [{label: name, **dict(zip(matrix["columns"], row))} for name, row in zip(matrix.get("columns", []), matrix.get("values", []))]
        if eda.get("scatter"):
            headers = [display_name(eda["feature"]), display_name(eda["other"])]
            yield "散点样本", [dict(zip(headers, point)) for point in eda["scatter"]]
    if "interaction" in result:
        data = result["interaction"]
        yield "交互概况", [{"样本数": data["total"], "共同有效样本数": data["valid"], "抽样行数": data["sampled"], "统计说明": data["note"]}]
        if names:
            yield "交互字段说明", [{"字段名": field, "中文名称": alias} for field, alias in names.items()]
        for dist in data["distributions"]:
            yield display_name(dist["feature"]) + "分布", dist["distribution"]
        axes = [{**axis, "name": display_name(axis["name"])} for axis in data["axes"]]
        for pair in data["pairs"]:
            pair_axes = [axes[i] for i in pair["indices"]]
            x, y = [axis["name"] for axis in pair_axes]
            if pair.get("means"):
                yield f"{x} × {y} 分组均值", pair["means"]
            yield f"{x} × {y} 密度", [{"横轴区间": row["x"], "纵轴区间": row["y"], "标签": row["标签"], "样本数": row["样本数"]} for row in pair["density"]]
            if len(axes) > 2:
                yield f"{x} × {y} 散点", scatter_rows(pair_axes, pair["points"])
        yield "散点样本", scatter_rows(axes, data["points"])
    if result.get("candidates"):
        yield "候选规则", [{"规则名称": r["name"], "规则表达式": r["expression"]} for r in result["candidates"]]


def _report_sheet(writer, title):
    base = re.sub(r"[\\/*?:\[\]]", " ", ILLEGAL_CHARACTERS_RE.sub("", title)).strip(" '") or "分析结果"
    titles = {name.casefold() for name in writer.workbook.sheetnames}
    name = base[:31]
    i = 1
    while name.casefold() in titles:
        i += 1
        suffix = f" ({i})"
        name = base[: 31 - len(suffix)] + suffix
    return writer.get_sheet_by_name(name)


def _report_value(value):
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return ILLEGAL_CHARACTERS_RE.sub("", value) if isinstance(value, str) else value


def _summary_headers(result):
    groups = result.get("exploration", {}).get("summary_columns", [])
    return {child["key"]: (_report_value(group["label"]), _report_value(child["label"])) for group in groups for child in group.get("children", [])}


def _bin_headers(keys):
    """还原策略分箱列。标签中可有分隔符，只有末段是指标名。"""
    if not keys or not all(isinstance(key, str) for key in keys):
        return {}
    if any(key.startswith(("分箱详情 / ", "规则详情 / ")) for key in keys) and all(" / " in key for key in keys):
        return {key: tuple(_report_value(key).rsplit(" / ", 1)) for key in keys}
    if {"指标名称", "分箱标签", "样本总数"}.issubset(keys):
        details = {"指标名称", "指标含义", "逾期标签", "分箱", "分箱标签", "样本总数", "样本占比"}
        ordered = sorted(keys, key=lambda key: key not in details)
        return {key: ("分箱详情" if key in details else "风险指标", _report_value(key)) for key in ordered}
    return {}


def _write_result_table(writer, ws, rows, headers=None, *, feature_summary=False):
    frame = pd.DataFrame([{key: _report_value(value) for key, value in row.items()} for row in rows], dtype=object)
    if headers and headers.keys() == set(frame.columns):
        frame = frame.loc[:, list(headers)]
        frame.columns = pd.MultiIndex.from_tuples(list(headers.values()))
    else:
        frame.columns = [_report_value(key) for key in frame.columns]
    # 历史任务里的跨样本评估表以统计项为行，色阶只覆盖 KS 行的数据列。
    ks_row = len(frame.columns) > 1 and frame.columns[0] == "统计项" and frame["统计项"].eq("KS").any() and frame["统计项"].is_unique
    if ks_row:
        frame = frame.set_index("统计项")
    left_cols, right_cols = [], []
    for position, (_, column) in enumerate(frame.items()):
        kind = pd.api.types.infer_dtype(column, skipna=True)
        if kind in {"integer", "floating", "mixed-integer-float", "empty", "decimal"}:
            right_cols.append(position)
        else:
            left_cols.append(position)
    metrics = [] if ks_row else [frame.columns[i] for i in right_cols if _metric_color_role(frame.columns[i])]
    options = dict(start_row=1, start_col=1, index=ks_row, left_cols=left_cols, right_cols=right_cols, auto_width=True, **_report_color_styles(metrics))
    if ks_row:
        dataframe2excel(frame, writer, sheet_name=ws, decimal=None, percent_rows=["KS"], color_rows=["KS"], **options)
    elif feature_summary:
        _write_feature_summary(frame, writer, ws, psi_percent=False, **options)
    else:
        ratios = [name for name in metrics if _metric_color_role(name) in {"missing", "share", "bad_share", "good_share", "risk", "good_rate", "hit_rate", "ks"}]
        decimals = [name for name in metrics if _metric_color_role(name) in {"iv", "auc", "psi", "woe"}]
        dataframe2excel(frame, writer, sheet_name=ws, decimal=None, percent_cols=ratios, custom_cols=decimals, custom_format="0.0000", **options)
    # 任务结果中的公式样文本和 Excel 错误码均是原始字段值。
    for row in ws.iter_rows():
        for cell in row:
            if cell.data_type in {"f", "e"}:
                cell.data_type = "s"
    ws.freeze_panes = f"A{frame.columns.nlevels + 1}"


def write_result_workbook(directory, result, filename="report.xlsx"):
    """为缺少原生工作簿的分析保存表格和图像，以原子替换发布。"""
    destination = directory / filename
    with ExcelWriter().set_filename(str(destination)) as writer:
        for title, rows in result_tables(result):
            if rows:
                summary = any(part in {"字段概况", "特征摘要", "变量综合统计"} for part in title.split(" / "))
                headers = result.get("table_headers", {}).get(title)
                if headers:
                    headers = {key: (_report_value(group), _report_value(label)) for key, (group, label) in headers.items()}
                elif summary:
                    headers = _summary_headers(result)
                elif result.get("strategy_mode") and title.endswith((" / 单变量分箱表", " / 金额口径分箱表", " / 2D分箱表", " / 多变量分箱表")):
                    headers = _bin_headers(rows[0].keys())
                _write_result_table(writer, _report_sheet(writer, title), rows, headers, feature_summary=summary)
        for picture in result.get("images", []):
            ws = _report_sheet(writer, picture["title"])
            writer.insert_value2sheet(ws, "A1", _report_value(picture["title"]), style="header", auto_width=True)
            ws["A1"].data_type = "s"
            ws.add_image(Image(str(directory / picture["file"])), "A3")
        if not any(ws is not writer.style_sheet for ws in writer.workbook.worksheets):
            writer.insert_value2sheet(_report_sheet(writer, "分析结果"), "A1", "本次任务没有表格数据", auto_width=True)
    return destination


@lru_cache(maxsize=64)
def _flat_summary_keys(path, modified, size, kind):
    """只读取旧工作簿的首行，已分组的报告直接沿用原文件。"""
    with closing(load_workbook(path, read_only=True)) as book:
        if kind == "strategy":
            keys = next(book.worksheets[0].values, ())
            if _bin_headers(keys):
                return keys
        elif "字段概况" in book:
            keys = next(book["字段概况"].values, ())
            if any(isinstance(key, str) and " / " in key for key in keys):
                return keys
    return ()


def grouped_report_path(path, kind):
    """仅对历史工作台生成的平面表头生成副本，供预览和下载共同使用。"""
    derived = path.with_name(f"grouped-{kind}-report.xlsx")
    if derived.is_file():
        return derived
    stat = path.stat()
    keys = _flat_summary_keys(path, stat.st_mtime_ns, stat.st_size, kind)
    saved = path.with_name("result.json")
    if keys and saved.is_file():
        result = json.loads(saved.read_text(encoding="utf-8"))
        if kind == "strategy":
            first = next(iter(result.get("tables", {}).values()), [])
            if result.get("strategy_mode") in {"single", "pair"} and first and tuple(first[0]) == keys:
                return write_result_workbook(path.parent, result, derived.name)
        elif _summary_headers(result).keys() == set(keys) and result.get("tables", {}).get("字段概况"):
            return write_result_workbook(path.parent, result, derived.name)
    return path


def sheet_images(book, ws):
    """按包内关系登记图片，保留原图下载序号和工作表锚点。"""
    archive = book._archive

    def targets(part, kind):
        relations = get_rels_path(part)
        if relations in archive.NameToInfo:
            for relation in get_dependents(archive, relations):
                if relation.Type.endswith("/" + kind) and relation.TargetMode != "External":
                    yield relation.Id, relation.target

    images = []
    for _, drawing in targets(ws._worksheet_path, "drawing"):
        anchors = {}
        for anchor in ElementTree.fromstring(archive.read(drawing)):
            for picture in anchor.findall(".//{*}pic"):
                blip = picture.find(".//{*}blip")
                if blip is not None:
                    embed = blip.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed")
                    row = int(anchor.findtext("{*}from/{*}row", "0")) + 1
                    col = int(anchor.findtext("{*}from/{*}col", "0")) + 1
                    anchors.setdefault(embed, []).append((row, col))
        for rid, image in targets(drawing, "image"):
            if image.lower().endswith((".png", ".jpg", ".jpeg", ".gif")):
                images.append((image, anchors.get(rid, [(1, 1)])))
    return images


@lru_cache(maxsize=32)
def _image_catalog(path, modified, size, sheet):
    """按文件版本复用图片路径和锚点，不缓存图片内容或打开的工作簿。"""
    with closing(load_workbook(path, read_only=True)) as book:
        if sheet not in book.sheetnames:
            raise ValueError("工作表不存在")
        return sheet_images(book, book[sheet])


def workbook_image(path, sheet, index):
    stat = path.stat()
    images = _image_catalog(path, stat.st_mtime_ns, stat.st_size, sheet)
    if not 0 <= index < len(images):
        raise ValueError("工作表图片不存在")
    image, _ = images[index]
    with ZipFile(path) as archive:
        return archive.read(image), mimetypes.guess_type(image)[0]


def image_thumbnail(path, sheet=None, index=None):
    """按文件版本复用缩略图，不保留原图或打开的工作簿。"""
    stat = path.stat()
    return _image_thumbnail(path, stat.st_mtime_ns, stat.st_size, sheet, index)


@lru_cache(maxsize=128)
def _image_thumbnail(path, modified, size, sheet, index):
    from PIL import Image as PillowImage

    source = path if sheet is None else BytesIO(workbook_image(path, sheet, index)[0])
    try:
        with PillowImage.open(source, formats=("PNG", "JPEG", "GIF", "WEBP")) as image:
            image.thumbnail((240, 144))
            output = BytesIO()
            image.convert("RGBA").save(output, format="PNG")
            return output.getvalue()
    except (OSError, ValueError, SyntaxError, PillowImage.DecompressionBombError) as exc:
        raise ValueError("图片格式不支持或内容损坏，无法生成缩略图") from exc


def cell_text(cell):
    value = cell.value
    if value is None:
        return ""
    if isinstance(value, datetime):
        fmt = (cell.number_format or "").lower()
        date_formats = {"yyyy-mm-dd": "%Y-%m-%d", "yyyy/mm/dd": "%Y/%m/%d", "yyyy-mm": "%Y-%m", "yyyy-mm-dd hh:mm": "%Y-%m-%d %H:%M", "yyyy-mm-dd hh:mm:ss": "%Y-%m-%d %H:%M:%S"}
        if fmt in date_formats:
            return value.strftime(date_formats[fmt])
    return ExcelWriter._format_value_for_width(value, cell.number_format or "General")


@lru_cache(maxsize=48)
def _sheet_layout(path, modified, size, part, bold_styles):
    """扫描一次不可变的报告工作表，记录章节位置、合并区域及内部链接。"""
    merges, links, headings, continuations = [], {}, [], {}
    data_starts, data_ends, conditions = [], [], []
    header = None
    previous_row = 0
    with ZipFile(path) as archive, archive.open(part) as source:
        rels = get_rels_path(part)
        destinations = {rel.Id: rel.target for rel in get_dependents(archive, rels)} if rels in archive.NameToInfo else {}
        sheet_data = None
        for event, node in ElementTree.iterparse(source, events=("start", "end")):
            if event == "start":
                if node.tag.endswith("}sheetData"):
                    sheet_data = node
                continue
            if node.tag.endswith("}row"):
                # 只记录独占一行的加粗文字，避免把多列表头或数据行误列为章节。
                populated = [cell for cell in node if len(cell)]
                row = int(node.get("r", previous_row + 1))
                bold_text = bool(populated) and all(cell.get("s") in bold_styles and cell.get("t") in {"s", "inlineStr"} for cell in populated)
                # 横向窗口里可能整行为空，仍须保留原表的数据行和真正的章节边界。
                if populated and not (bold_text and len(populated) == 1):
                    if data_ends and row == data_ends[-1] + 1:
                        data_ends[-1] = row
                    else:
                        data_starts.append(row)
                        data_ends.append(row)
                if not populated or row != previous_row + 1:
                    header = None
                # 跨越整页的加粗区域按普通行分页，避免单个窗口重复读取无界行数。
                if header and header[1] - header[0] < 49 and (row - 1) % 50 == 0 and (not bold_text or header[1] == row - 1):
                    continuations[row] = header
                if bold_text and len(populated) == 1:
                    cell = populated[0]
                    label = int(cell.findtext("{*}v")) if cell.get("t") == "s" else "".join(t.text or "" for t in cell.iterfind(".//{*}t"))
                    if cell.get("r"):
                        headings.append((cell.attrib["r"], label))
                if bold_text:
                    # 独占的标题行不作为跨页数据的列头。多行表头记录其连续行范围。
                    if header and header[1] == row - 1:
                        header = (header[0], row)
                    else:
                        header = (row, row) if len(populated) > 1 else None
                previous_row = row
                if sheet_data is not None:
                    sheet_data.clear()
            elif node.tag.endswith("}conditionalFormatting"):
                conditions.append(node)
            elif node.tag.endswith("}mergeCell"):
                merges.append(range_boundaries(node.attrib["ref"]))
            elif node.tag.endswith("}hyperlink"):
                rid = node.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
                location = node.get("location") or destinations.get(rid, "")
                if node.get("location") or location.startswith("#"):
                    match = re.fullmatch(r"#?(?:'((?:[^']|'')+)'|([^!]+))!\$?([A-Za-z]+)\$?([1-9]\d*)", location)
                    if match:
                        name = (match[1] or match[2]).replace("''", "'")
                        links[node.attrib["ref"]] = (name, match[3].upper(), int(match[4]))
        formats = sheet_formats(archive, part, conditions)
    return merges, links, headings, continuations, data_starts, data_ends, formats


@lru_cache(maxsize=16)
def _page_offsets(path, modified, size, part):
    """只在深页首次访问时按 50 行记录 XML 字节位置，不在内存中保留整张工作表。"""
    pages, offsets = [], []
    parser = expat.ParserCreate()
    supported, in_data = True, False

    def start(tag, attrs):
        nonlocal supported, in_data
        if tag == "sheetData":
            in_data = True
        elif in_data and tag == "row":
            number = attrs.get("r", "")
            if not number.isdecimal():
                supported = False
                return
            page = (int(number) - 1) // 50
            if pages and page < pages[-1]:
                supported = False
            if not pages or page != pages[-1]:
                pages.append(page)
                offsets.append(parser.CurrentByteIndex)
        elif ":" in tag and tag.rsplit(":", 1)[1] in {"worksheet", "sheetData", "row"}:
            supported = False

    def end(tag):
        nonlocal in_data
        if tag == "sheetData":
            in_data = False
            offsets.append(parser.CurrentByteIndex)

    parser.StartElementHandler = start
    parser.EndElementHandler = end
    with ZipFile(path) as archive, archive.open(part) as source:
        parser.ParseFile(source)
    if supported and pages and len(offsets) == len(pages) + 1:
        return pages, offsets
    return None


def _window_rows(ws, bounds, index):
    """跳过前置页的单元格解析，仍交由 openpyxl 处理共享字符串、日期和数值。"""
    left, top, right, bottom = bounds
    if index:
        pages, offsets = index
        start = offsets[bisect_left(pages, (top - 1) // 50)]
        stop = offsets[bisect_right(pages, (bottom - 1) // 50)]
        if start == stop:
            return
        # 限制临时 XML 片段大小；非标准文件和超长合并区沿用原来的流式读取。
        if offsets[0] + stop - start <= 8 * 1024 * 1024:
            book = ws.parent
            with book._archive.open(ws._worksheet_path) as source:
                prefix = source.read(offsets[0])
                if b"\x00" not in prefix:
                    source.seek(start)
                    xml = BytesIO(prefix + source.read(stop - start) + b"</sheetData></worksheet>")
                    reader = WorkSheetParser(xml, ws._shared_strings, data_only=True, epoch=book.epoch, date_formats=book._date_formats, timedelta_formats=book._timedelta_formats)
                    for number, row in reader.parse():
                        if top <= number <= bottom:
                            yield [ReadOnlyCell(ws, **cell) for cell in row if left <= cell["column"] <= right]
                    return
    yield from ws.iter_rows(min_row=top, min_col=left, max_row=bottom, max_col=right)


def _page_cells(ws, bounds, merges, links, sheets, heading_addresses, formats=(), index=None):
    styles = window_formats(formats, bounds)
    left, top, right, bottom = bounds
    visible = [r for r in merges if r[0] <= right and r[2] >= left and r[1] <= bottom and r[3] >= top]
    anchors = {(r[1], r[0]): r for r in visible}
    start_row = min([top, *(r[1] for r in visible)])
    start_col = min([left, *(r[0] for r in visible)])
    rows = [[""] * (right - left + 1) for _ in range(bottom - top + 1)]
    cells = []
    # 跨页合并单元格从其原始左上角读取一次，并裁切为当前窗口中的跨度。
    for row in _window_rows(ws, (start_col, start_row, right, bottom), index):
        for cell in row:
            if cell.value is None:
                continue
            r, c = cell.row, cell.column
            extent = anchors.get((r, c))
            if (r < top or c < left) and extent is None:
                continue
            value = cell_text(cell)
            if r >= top and c >= left:
                rows[r - top][c - left] = value
            y, x = max(r, top), max(c, left)
            item = {"row": y, "col": x, "text": value, "numeric": cell.data_type == "n", "bold": bool(cell.font and cell.font.b), "heading": cell.coordinate in heading_addresses, "rowspan": min(bottom, extent[3]) - y + 1 if extent else 1, "colspan": min(right, extent[2]) - x + 1 if extent else 1}
            if item["numeric"] and (r, c) in styles:
                item.update(cell_format(cell.value, styles[r, c]))
            horizontal = cell.alignment.horizontal
            if horizontal in {"left", "center", "right"}:
                item["align"] = horizontal
            if isinstance(cell.value, float) and cell.number_format == "General" and len(value) > 14:
                item["display"] = format(cell.value, ".10g")
            if extent:
                item["merge"] = extent
            link = links.get(cell.coordinate)
            if link and link[0] in sheets:
                item["link"] = {"sheet": link[0], "col": link[1], "row": link[2]}
            cells.append(item)
    return rows, cells


def locate_workbook_field(path, sheet, field):
    """在完整工作表中定位原始字段名，不受预览窗口和分页限制。"""
    with closing(load_workbook(path, read_only=True, data_only=True)) as book:
        if sheet not in book.sheetnames:
            raise ValueError("工作表不存在")
        for row in book[sheet].iter_rows():
            for cell in row:
                if cell.value == field:
                    return {"row": cell.row, "column": cell.column, "col": get_column_letter(cell.column)}
    return {}


def workbook_page(path, sheet, page, column_page=1, *, first_col=None, column_count=30, include_catalog=True):
    """读取选中工作表的单元格窗口，保留原始行列坐标。"""
    with closing(load_workbook(path, read_only=True, data_only=True)) as book:
        if sheet is not None and sheet not in book.sheetnames:
            raise ValueError("工作表不存在")
        ws = book[sheet or book.sheetnames[0]]
        if ws.max_row is None or ws.max_column is None:
            ws.calculate_dimension(force=True)
        stat = path.stat()
        version = (path, stat.st_mtime_ns, stat.st_size)
        images = _image_catalog(*version, ws.title) if get_rels_path(ws._worksheet_path) in book._archive.NameToInfo else []
        pictures = [{"index": index, "row": row, "col": col} for index, (_, anchors) in enumerate(images) for row, col in anchors]
        height = max([ws.max_row or 1, *(pic["row"] for pic in pictures)])
        width = max([ws.max_column or 1, *(pic["col"] for pic in pictures)])
        row_start = (page - 1) * 50 + 1
        col_start = first_col if first_col is not None else (column_page - 1) * 30 + 1
        if row_start > height or col_start > width:
            raise ValueError("页码超出工作表范围")
        col_end = min(width, col_start + column_count - 1)
        row_end = min(height, row_start + 49)
        bold_styles = frozenset(str(i) for i, style in enumerate(book._cell_styles) if book._fonts[style.fontId].b)
        merges, links, headings, continuations, data_starts, data_ends, formats = _sheet_layout(*version, ws._worksheet_path, bold_styles)
        index = _page_offsets(*version, ws._worksheet_path) if row_start > 500 else None
        outline = []
        for address, label in headings if include_catalog else ():
            text = ws._shared_strings[label] if isinstance(label, int) else label
            col, row, _, _ = range_boundaries(address)
            if text:
                outline.append({"text": text, "row": row, "col": get_column_letter(col)})
        heading_addresses = {address for address, _ in headings}
        rows, cells = _page_cells(ws, (col_start, row_start, col_end, row_end), merges, links, book.sheetnames, heading_addresses, formats, index)
        context = None
        if row_start in continuations:
            top, bottom = continuations[row_start]
            _, header_cells = _page_cells(ws, (col_start, top, col_end, bottom), merges, links, book.sheetnames, set(), index=index)
            context = {"first_row": top, "last_row": bottom, "cells": header_cells}
        data_rows = []
        if col_start > 1 or col_end < width:
            for row in range(row_start, row_end + 1):
                i = bisect_right(data_starts, row) - 1
                if i >= 0 and row <= data_ends[i]:
                    data_rows.append(row)
        return {"sheets": book.sheetnames if include_catalog else [], "sheet": ws.title, "height": height, "width": width, "first_row": row_start, "first_col": col_start, "image_count": len(images), "columns": [get_column_letter(i) for i in range(col_start, col_end + 1)], "rows": rows, "cells": cells, "data_rows": data_rows, "header_context": context, "outline": outline, "pictures": [p for p in pictures if row_start <= p["row"] <= row_end and col_start <= p["col"] <= col_end]}
