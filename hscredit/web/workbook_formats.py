"""将报告中的 Excel 色阶与数据条映射为分页预览样式。"""

import math
import re
from collections import defaultdict
from xml.etree import ElementTree

import numpy as np
from openpyxl.utils import get_column_letter, range_boundaries

from hscredit.excel._data_bars import MAIN, X14


def _rgb(node):
    value = node.get("rgb", "") if node is not None else ""
    if not re.fullmatch(r"(?:[0-9a-fA-F]{2})?[0-9a-fA-F]{6}", value):
        return None
    return "#" + value[-6:]


def _range_values(archive, part, pending):
    """按行启停统计范围，一次流式读取全部动态锚点，避免以当前页极值代替全表极值。"""
    events = defaultdict(list)
    for index, bounds in pending:
        left, top, right, bottom = bounds
        for col in range(left, right + 1):
            letter = get_column_letter(col)
            events[top].append((letter, index, True))
            events[bottom + 1].append((letter, index, False))
    values, active = defaultdict(list), defaultdict(set)
    boundaries = iter(sorted(events))
    boundary = next(boundaries, None)
    with archive.open(part) as source:
        for event, node in ElementTree.iterparse(source, events=("start", "end")):
            if event == "start":
                if node.tag == f"{{{MAIN}}}sheetData":
                    data = node
                continue
            if node.tag != f"{{{MAIN}}}row":
                continue
            row = int(node.get("r", "0"))
            while boundary is not None and boundary <= row:
                for col, index, start in events[boundary]:
                    if start:
                        active[col].add(index)
                    else:
                        active[col].discard(index)
                        if not active[col]:
                            del active[col]
                boundary = next(boundaries, None)
            if active:
                for cell in node:
                    indices = active.get(cell.get("r", "").rstrip("0123456789"))
                    if indices and cell.get("t", "n") == "n":
                        value = float(cell.findtext("{*}v") or "nan")
                        if math.isfinite(value):
                            for index in indices:
                                values[index].append(value)
            data.clear()
            if not active and boundary is None:
                break
    return values


def _anchors(points, values, centered):
    if centered:
        # ExcelWriter 写入的固定中轴数据条按最大绝对值对称缩放，不执行工作簿公式。
        bound = max(map(abs, values), default=0) or 1
        return [-bound, bound]
    result = []
    for point in points:
        kind = point.get("type")
        if kind == "num":
            value = float(point.get("val"))
        elif not values:
            return []
        elif kind == "min":
            value = min(values)
        elif kind == "max":
            value = max(values)
        elif kind == "percentile":
            value = float(np.percentile(values, float(point.get("val"))))
        elif kind == "percent":
            value = min(values) + (max(values) - min(values)) * float(point.get("val")) / 100
        else:
            return []
        if not math.isfinite(value):
            return []
        result.append(value)
    return result


def sheet_formats(archive, part, nodes):
    """仅解析报告支持的原生规则，按优先级及实际应用区域索引。"""
    extensions = {r.get("id"): r.find(f"{{{X14}}}dataBar") for node in nodes for r in node.findall(f"{{{X14}}}cfRule")}
    rules, pending = [], []
    for node in nodes:
        if node.tag != f"{{{MAIN}}}conditionalFormatting":
            continue
        areas = [range_boundaries(ref) for ref in node.get("sqref", "").split()]
        if not areas or any(None in area for area in areas):
            continue
        for rule in node.findall(f"{{{MAIN}}}cfRule"):
            kind = rule.get("type")
            if kind not in {"colorScale", "dataBar"}:
                continue
            style = rule.find(f"{{{MAIN}}}{kind}")
            if style is None:
                continue
            points = style.findall("{*}cfvo")
            colors = [_rgb(c) for c in style.findall("{*}color")]
            if not all(colors) or len(points) not in (2, 3) or len(colors) != (1 if kind == "dataBar" else len(points)):
                continue
            extension = extensions.get(rule.findtext(f".//{{{X14}}}id"))
            centered = extension is not None and extension.get("axisPosition") == "middle"
            if centered:
                colors.append(_rgb(extension.find("{*}negativeFillColor")) or colors[0])
            if centered or any(p.get("type") != "num" for p in points):
                pending.extend((len(rules), area) for area in areas)
            rules.append((int(rule.get("priority", 0)), areas, kind, points, colors, centered))
    values = _range_values(archive, part, pending) if pending else {}
    formats = []
    for i, (priority, areas, kind, points, colors, centered) in enumerate(rules):
        anchors = _anchors(points, values.get(i, []), centered)
        if anchors and anchors[0] < anchors[-1]:
            formats.extend((priority, area, kind, anchors, colors) for area in areas)
    return sorted(formats, key=lambda item: item[0])


def window_formats(formats, bounds):
    """只为可见单元格展开规则。"""
    left, top, right, bottom = bounds
    window = {}
    for _, (x, y, end_x, end_y), kind, anchors, colors in formats:
        if end_y < top or y > bottom or end_x < left or x > right:
            continue
        for row in range(max(y, top), min(end_y, bottom) + 1):
            for col in range(max(x, left), min(end_x, right) + 1):
                window.setdefault((row, col), (kind, anchors, colors))
    return window


def cell_format(value, rule):
    """按未舍入的数值插值，数据条用百分比定位。"""
    kind, anchors, colors = rule
    low, high = anchors[0], anchors[-1]
    value = max(low, min(value, high))
    if kind == "dataBar":
        middle = len(colors) == 2
        start = 50 if middle else 0
        end = round(100 * (value - low) / (high - low), 3)
        return {"bar": {"from": min(start, end), "to": max(start, end), "color": colors[1] if middle and value < 0 else colors[0]}}
    i = 1 if len(colors) == 3 and value > anchors[1] else 0
    fraction = (value - anchors[i]) / (anchors[i + 1] - anchors[i] or 1)
    a, b = (bytes.fromhex(c[1:]) for c in colors[i : i + 2])
    return {"fill": "#" + bytes(round(x + (y - x) * fraction) for x, y in zip(a, b)).hex()}
