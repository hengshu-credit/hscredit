"""数据预览的字段取值查询、组合筛选与分页。"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, StrictStr

from .storage import records


class PreviewFilter(BaseModel):
    query: str = ""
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


def preview_page(workspace, identifier, revision, page, page_size, query, filters):
    """优先按行位置取一页。全文检索按列块扫描，筛选只读条件列。"""
    meta = workspace.dataset_version(identifier, revision, include_examples=False)
    fields = [c["name"] for c in meta["columns"]]
    if set(filters) - set(fields):
        raise ValueError("请选择数据集中存在的字段")
    start = (page - 1) * page_size
    total = meta["rows"]
    if not query and not filters:
        positions = np.arange(start, min(total, start + page_size), dtype=np.int64) if start < total else np.array([], dtype=np.int64)
    else:
        matched = np.ones(total, dtype=bool)
        if filters:
            frame = workspace.read_dataset(identifier, meta["revision"], columns=list(filters))
            matched.fill(False)
            matched[matching_positions(frame, "", filters)] = True
        if query and matched.any():
            found = np.zeros(total, dtype=bool)
            for i in range(0, len(fields), 16):
                frame = workspace.read_dataset(identifier, meta["revision"], columns=fields[i:i + 16])
                found[matching_positions(frame, query, {})] = True
                if found[matched].all():
                    break
            matched &= found
        total = int(matched.sum())
        positions = np.flatnonzero(matched)[start:start + page_size]
    return {"rows": records(workspace.read_rows(meta, positions)) if len(positions) else [], "total": total}
