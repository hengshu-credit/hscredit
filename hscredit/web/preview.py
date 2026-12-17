"""数据预览的字段取值查询、组合筛选与分页。"""

import hashlib
import json
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, StrictStr

from .storage import records


class PreviewFilter(BaseModel):
    query: str = ""
    columns: Optional[List[StrictStr]] = Field(default=None, min_items=1, max_items=2000)
    filters: Dict[str, List[Optional[StrictStr]]] = Field(default_factory=dict)


def preview_values(series, query, limit=80):
    """返回可精确匹配的文本值；缺失值单独使用 JSON null 表示。"""
    values = series.drop_duplicates().astype("string")
    result = []
    if values.isna().any() and (not query or query in "缺失值"):
        result.append(None)
    values = values.dropna()
    empty = values.eq("")
    if empty.any():
        if not query or query in "空字符串":
            result.append("")
        values = values[~empty]
    if query:
        matches = values.str.contains(query, regex=False, case=False)
        exact = values.eq(query)
        values = pd.concat([values[exact], values[matches & ~exact]])
    return result + values.head(limit - len(result)).tolist()


def matching_positions(data, query, filters):
    mask = np.ones(len(data), dtype=bool)
    for field, values in filters.items():
        if field not in data:
            raise ValueError("请选择数据集中存在的字段")
        column = data[field].astype("string")
        match = column.isin(values)
        if None in values:
            match |= column.isna()
        mask &= match.to_numpy(dtype=bool, na_value=False)
    if query and mask.any():
        matches = np.zeros(len(data), dtype=bool)
        for name in data:
            matches |= data[name].astype(str).str.contains(query, regex=False).to_numpy(dtype=bool, na_value=False)
        mask &= matches
    return np.flatnonzero(mask)


def preview_rows(data, page, page_size, query, filters):
    data = data.iloc[matching_positions(data, query, filters)]
    start = (page - 1) * page_size
    return {"rows": records(data.iloc[start : start + page_size]), "total": len(data)}


def preview_page(workspace, identifier, revision, page, page_size, query, filters, columns=None, *, encoded=False):
    """同一版本共享筛选位置。只投影显示列，全文检索仍覆盖整张表。"""
    meta = workspace.preview_schema(identifier, revision)
    fields = [c["name"] for c in meta["columns"]]
    if set(filters) - set(fields) or (columns is not None and (not columns or len(set(columns)) != len(columns) or set(columns) - set(fields))):
        raise ValueError("请选择数据集中存在且不重复的字段")
    version = meta.get("revision", 1)
    signature = hashlib.sha256(json.dumps([query, filters], ensure_ascii=False, sort_keys=True).encode()).digest()
    key = (identifier, version, meta.get("generation"), signature)

    def scan():
        total = meta["rows"]
        matched = np.ones(total, dtype=bool)
        if filters:
            frame = workspace.read_dataset(identifier, version, columns=list(filters))
            matched.fill(False)
            matched[matching_positions(frame, "", filters)] = True
        if query and matched.any():
            found = np.zeros(total, dtype=bool)
            for i in range(0, len(fields), 16):
                frame = workspace.read_dataset(identifier, version, columns=fields[i : i + 16])
                found[matching_positions(frame, query, {})] = True
                if found[matched].all():
                    break
            matched &= found
        return np.flatnonzero(matched).astype(np.int32)

    def render():
        start = (page - 1) * page_size
        total = meta["rows"]
        if query or filters:
            matches = workspace.preview_matches.get(key, scan, lambda index: index.nbytes)
            total = len(matches)
            positions = matches[start : start + page_size]
        else:
            positions = np.arange(min(start, total), min(total, start + page_size), dtype=np.int64)
        rows = []
        if len(positions):
            frame = workspace.read_rows(meta, positions, columns)
            if all(dtype.kind in "fb" or (dtype.kind in "iu" and dtype.itemsize <= 4) for dtype in frame.dtypes):
                # 这些类型无需大整数保护，直接复用 pandas 编码，避免构造两遍逐行字典。
                body = frame.to_json(orient="records", date_format="iso", force_ascii=False)
                return ('{"rows":' + body + ',"total":' + str(total) + "}").encode()
            rows = records(frame)
        return json.dumps({"rows": rows, "total": total}, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()

    content = workspace.preview_pages.get((key, page, page_size, tuple(columns or ())), render)
    return content if encoded else json.loads(content)
