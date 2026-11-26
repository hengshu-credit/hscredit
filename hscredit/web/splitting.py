"""数据管理的多份划分配置、公共切分器适配与结果预览。"""

from typing import List, Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field

from hscredit.core.model_selection import partition_frame

from .storage import records


class SplitPart(BaseModel):
    class Config:
        extra = "forbid"

    name: str = Field(min_length=1, max_length=150)
    ratio: Optional[float] = Field(default=None, gt=0, lt=1)


class SplitRequest(BaseModel):
    class Config:
        extra = "forbid"

    expected_revision: int = Field(ge=1)
    method: Literal["random", "time", "group", "oot"] = "random"
    parts: List[SplitPart] = Field(min_items=2, max_items=10)
    random_state: int = Field(default=42, ge=0, le=2147483647)
    stratify: Optional[str] = None
    time_col: Optional[str] = None
    group_col: Optional[str] = None
    time_mode: Literal["ratio", "cutoff"] = "ratio"
    cutoffs: List[str] = Field(default_factory=list, max_items=9)
    gap: int = Field(default=0, ge=0, le=2000000)
    oot_start: Optional[str] = None
    oot_end: Optional[str] = None


def split_frame(data, request):
    """将已校验的页面配置传给 hscredit 原生多分区切分器。

    :param data: 保留原始索引的数据表。
    :param request: 包含分区显示名、比例和切分条件的 SplitRequest。
    :return: 按配置顺序排列的 (分区名称, 数据表) 列表。
    :example: parts = split_frame(data, request)
    """
    options = request.dict(exclude={"expected_revision", "parts"})
    return partition_frame(data, [part.name for part in request.parts], ratios=[part.ratio for part in request.parts], **options)


def split_preview(data, parts, request):
    """展示实际结果和排除行数，比例以源数据集全部行为分母。"""
    result = []
    for name, part in parts:
        item = {"name": name, "rows": len(part), "fraction": len(part) / len(data), "preview": records(part.head(5))}
        if request.method in {"time", "oot"}:
            dates = pd.to_datetime(part[request.time_col])
            item.update(time_min=dates.min().isoformat(), time_max=dates.max().isoformat())
        if request.method == "group":
            item["groups"] = int(part[request.group_col].nunique())
        if request.method == "random" and request.stratify:
            counts = part[request.stratify].value_counts().rename_axis("类别").reset_index(name="样本数")
            item["strata"] = records(counts.head(50))
        result.append(item)
    return {"revision": request.expected_revision, "source_rows": len(data), "excluded_rows": len(data) - sum(len(part) for _, part in parts), "parts": result}
