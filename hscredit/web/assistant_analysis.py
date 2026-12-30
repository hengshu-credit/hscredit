"""在指定表格快照上诊断全表质量、字段异常和跨期风险，只向助手返回汇总。"""

from copy import deepcopy
from heapq import nlargest
from math import isfinite

import numpy as np
import pandas as pd
from jsonschema import Draft202012Validator

from ..utils.dates import date_groups
from .assistant_rules import RULE_TOOL, _compare_rules
from .assistant_tools import _FIELD, _LABEL, _label_config, _outcome, _tool, read_skill_frame, table_snapshot, validate_features
from .explore_time import _utc_dates
from .targets import label_map

_FEATURES = {"type": "array", "items": _FIELD, "minItems": 1, "uniqueItems": True}
_PER_PAGE = 12
_TOOLS = [
    _tool(
        "hscredit_profile",
        "诊断全表缺失、常量、重复行和疑似标识字段，列出日期与标签线索。指定 features 后再检查集中度和数值异常。",
        {
            "missing_threshold": {"type": "number", "exclusiveMinimum": 0, "maximum": 1, "default": 0.5, "description": "高缺失率下限，含边界"},
            "features": {
                **_FEATURES,
                "maxItems": 8,
                "description": "最多 8 个，排除 hscredit_fields 标为“仅作标签”的字段。查全表概况时省略",
            },
        },
    ),
    _tool(
        "hscredit_trend",
        "按时间统计各期样本量。给出 target 可定位坏率变化和标签缺失，给出 features 可定位字段缺失变化。每页 12 个有样本的周期，最新在前。",
        {
            "date": {**_FIELD, "description": "日期时间字段"},
            "freq": {"type": "string", "enum": ["D", "W", "M", "Q", "Y"], "default": "M"},
            "features": {**_FEATURES, "maxItems": 4, "description": "跟踪缺失率，最多 4 个。排除分期日期、目标和“仅作标签”的字段"},
            "page": {"type": "integer", "minimum": 1, "maximum": 100000, "default": 1},
            **_LABEL,
        },
        "date",
    ),
    RULE_TOOL,
]
_VALIDATORS = {tool["name"]: Draft202012Validator(tool["inputSchema"]) for tool in _TOOLS}


def _profile(meta, threshold):
    """宽表用导入时的整表统计。字段示例有上限，计数和分母覆盖所有列。"""
    rows, columns = meta["rows"], meta["columns"]
    missing = [c for c in columns if c["missing"]]
    count = sum(c["missing"] for c in missing)

    def fields(selected):
        return {"字段数": len(selected), "前五项": [c["name"][:128] for c in selected[:5]]}

    return {
        "数据版本": meta.get("revision", 1),
        "样本数": rows,
        "字段数": len(columns),
        "重复行数": meta.get("duplicates"),
        "缺失单元格数": count,
        "整体缺失率": count / (rows * len(columns)),
        "有缺失字段数": len(missing),
        "高缺失率下限": threshold,
        "高缺失字段数": sum(c["missing"] / rows >= threshold for c in missing),
        "缺失最多的字段": [{"字段": c["name"][:128], "缺失数": c["missing"], "缺失率": c["missing"] / rows} for c in nlargest(5, missing, key=lambda c: c["missing"])],
        "全空字段": fields([c for c in missing if c["missing"] == rows]),
        "非空值恒定字段": fields([c for c in columns if c["unique"] == 1]),
        "逐行唯一的类别字段": fields([c for c in columns if c["kind"] == "category" and c["unique"] == rows]),
        "日期字段": fields([c for c in columns if c["kind"] == "date"]),
        "仅作标签的字段": fields([c for c in columns if _outcome(meta, c["name"])]),
    }


def _inspect(data):
    """仅返回频数，不输出众数、极值或异常样本。非有限值不参与四分位数计算。"""
    from ..core.eda import outlier_detection

    details = []
    for name in data:
        valid = data[name].dropna()
        mode_count = int(valid.value_counts().max()) if len(valid) else 0
        item = {"字段": name, "缺失数": len(data) - len(valid), "非空唯一值数": int(valid.nunique()), "最常见非空值占总样本比": mode_count / len(data)}
        if pd.api.types.is_numeric_dtype(valid) and not pd.api.types.is_bool_dtype(valid):
            finite = valid[np.isfinite(valid)]
            item.update(非有限值数=len(valid) - len(finite), 有限值数=len(finite))
            if len(finite):
                result = outlier_detection(finite.to_frame(), features=[name], method="iqr", threshold=1.5, n_jobs=1)
                item["四分位距法异常数"] = int(result["异常值数"].iloc[0])
        details.append(item)
    return {"指定字段检查": details, "异常口径": "仅检查有限数值。低于第一四分位数减 1.5 倍四分位距或高于第三四分位数加 1.5 倍四分位距，需结合业务核实。"}


def _trend(data, args, labels):
    """先固定时间边界。特征缺失率分母含所有当期样本，坏率分母仅含当期有效标签。"""
    date, freq, page = args["date"], args.get("freq", "M"), int(args.get("page", 1))
    dates = _utc_dates(data[date])
    periods = date_groups(dates, freq)
    missing_dates = int(data[date].isna().sum())
    invalid_dates = int(dates.isna().sum()) - missing_dates
    counts = periods.groupby(periods).size().sort_index()
    start = (page - 1) * _PER_PAGE
    recent = counts.iloc[::-1].iloc[start : start + _PER_PAGE]
    rows = [{"周期": key, "样本数": int(count)} for key, count in recent.items()]
    result = {
        "日期字段": date,
        "频率": freq,
        "样本数": len(data),
        "日期缺失数": missing_dates,
        "无效日期数": invalid_dates,
        "总期数": len(counts),
        "页码": page,
        "分期统计": rows,
        "口径": "按有效日期分期，带时区日期按 UTC。变化为较上一个有样本周期的差值。坏率按当期有效标签计算，字段缺失率按当期全部样本计算。",
    }

    def change(deltas, key):
        delta = deltas[key]
        return float(delta * 100) if pd.notna(delta) else None

    if labels:
        name, values = next(iter(label_map(data, labels).items()))
        result["标签"] = name
        grouped = values.groupby(periods).agg(["count", "sum", "mean"])
        total, bad = int(grouped["count"].sum()), int(grouped["sum"].sum())
        result["全部有效日期汇总"] = {"有效标签数": total, "坏样本数": bad, "坏样本率": bad / total if total else None}
        deltas = grouped["mean"].diff()
        for row in rows:
            key = row["周期"]
            valid, bad = int(grouped.at[key, "count"]), int(grouped.at[key, "sum"])
            row.update(有效标签数=valid, 标签缺失数=row["样本数"] - valid, 坏样本数=bad, 坏样本率=bad / valid if valid else None, 坏率变化百分点=change(deltas, key))
    for field in args.get("features", ()):
        missing = data[field].isna().groupby(periods).sum()
        rates = missing / counts
        deltas = rates.diff()
        for row in rows:
            key = row["周期"]
            row.setdefault("字段缺失", []).append({"字段": field, "缺失数": int(missing[key]), "缺失率": float(rates[key]), "变化百分点": change(deltas, key)})
    return result


class AssistantAnalysis:
    """数据质量与风险趋势诊断工具。

    **参数**

    :param workspace: 当前平台工作区。
    :param dataset_id: 已选表格数据集编号。
    :param revision: 锁定的数据版本。

    **属性**

    :ivar revision: 计算与汇总使用的快照版本。

    **参考样例**

    >>> analysis = AssistantAnalysis(workspace, dataset_id, revision)  # doctest: +SKIP
    >>> analysis.call("hscredit_trend", {"date": "放款时间", "target": "MOB1", "dpd": 7})  # doctest: +SKIP
    """

    def __init__(self, workspace, dataset_id, revision):
        self.workspace = workspace
        self.dataset_id = dataset_id
        self.revision = revision

    @staticmethod
    def definitions():
        """返回独立的 MCP 工具定义，工作台可为其附加数据引用。"""
        return deepcopy(_TOOLS)

    def call(self, name, arguments):
        """核对版本、字段及投影规模后，只读取完成诊断所需的列。"""
        validator = _VALIDATORS.get(name) if isinstance(name, str) else None
        if not validator or not validator.is_valid(arguments) or any(isinstance(v, float) and not isfinite(v) for v in arguments.values()):
            raise ValueError("请核对诊断工具名称与参数范围")
        meta = table_snapshot(self.workspace, self.dataset_id, self.revision)
        if name == "hscredit_rule_compare":
            return _compare_rules(self.workspace, meta, arguments)
        features, target = arguments.get("features", []), arguments.get("target")
        validate_features(meta, features, target)
        fields = features
        if name == "hscredit_profile":
            result = _profile(meta, arguments.get("missing_threshold", 0.5))
            if not features:
                return result
        else:
            date = arguments["date"]
            if not target and {"positive_label", "dpd"}.intersection(arguments):
                raise ValueError("请为坏样本条件指定标签字段")
            if date in features or date == target or not any(c["name"] == date and c["kind"] == "date" for c in meta["columns"]):
                raise ValueError("请选择与特征和标签不同的日期时间字段")
            fields = [date, *features] + ([target] if target else [])
            labels = _label_config(arguments) if target else None
        if meta["rows"] * len(fields) > 5_000_000:
            raise ValueError("投影超过 500 万个单元格，请分批选择字段或使用平台后台任务")
        data = read_skill_frame(self.workspace, meta, fields, arguments, action="诊断")
        try:
            if name == "hscredit_profile":
                return {**result, **_inspect(data)}
            return {"数据版本": self.revision, **_trend(data, arguments, labels)}
        except Exception:
            # 底层读表、日期转换和统计异常可能包含本机路径或样本原值。
            raise ValueError("诊断失败，请检查当前版本、字段类型、日期和标签口径") from None
