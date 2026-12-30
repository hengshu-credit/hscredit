"""将平台字段选择转换为 hscredit 的显式标签或逾期口径。"""

import operator
from math import isfinite
from typing import Any, Dict, List, Literal, Optional, Union

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, root_validator, validator

from hscredit.utils.input_utils import normalize_dpd_values
from hscredit.utils.overdue import apply_missing_target, overdue_grey_mask, overdue_label
from hscredit.utils.targets import bind_targets


class LabelField(BaseModel):
    """页面中的字段引用或坏样本条件，在每份数据集上单独取值。"""

    class Config:
        extra = "forbid"

    field: str = Field(min_length=1)
    operator: Optional[Literal["==", "!=", ">", ">=", "<", "<="]] = None
    value: Any = None


LabelDictionary = Dict[str, Union[LabelField, List[Any]]]


class TargetOptions(BaseModel):
    """页面共用的标签来源、阈值与缺失处理。"""

    label_mode: Literal["target", "overdue"] = "target"
    # 新标签口径使用 tag + operator + dpd，保留 overdue/dpds 作为兼容的批量表达。
    tag: Optional[Union[str, List[str]]] = None
    operator: Optional[Literal[">", ">=", "<", "<="]] = None
    dpd: Optional[Union[float, List[float]]] = None
    overdue: List[str] = Field(default_factory=list)
    dpds: List[float] = Field(default_factory=list, max_items=20)
    overdue_operator: Literal[">", ">=", "<", "<="] = ">"
    del_grey: bool = False
    handle_missing_target: Literal["drop", "positive", "negative", "raise"] = "drop"
    target_order: List[str] = Field(default_factory=list)

    @root_validator(pre=True)
    def infer_label_mode(cls, values):
        tag, operator_value, dpd = values.get("tag"), values.get("operator"), values.get("dpd")
        if any(value is not None for value in (tag, operator_value, dpd)):
            if values.get("label_mode") not in (None, "overdue") or values.get("overdue") or values.get("dpds"):
                raise ValueError("tag + operator + dpd 不能与其他标签口径同时指定")
            tags = [tag] if isinstance(tag, str) else list(tag or [])
            dpds = [dpd] if isinstance(dpd, (int, float, str)) and not isinstance(dpd, bool) else list(dpd or [])
            if not tags or any(not isinstance(item, str) or not item for item in tags) or not dpds:
                raise ValueError("tag + operator + dpd 必须同时提供有效值")
            values = {**values, "label_mode": "overdue", "overdue": tags, "dpds": dpds, "overdue_operator": operator_value or ">"}
        target = values.get("target")
        if isinstance(target, dict):
            if not target or values.get("label_mode") == "overdue" or any(values.get(k) for k in ("overdue", "dpds", "targets", "evaluation_targets", "positive_labels")):
                raise ValueError("请单独传入非空的 target 标签字典")
            if values.get("kind") in {"interaction", "explain"}:
                raise ValueError("此任务不接受目标标签字典")
            for definition in target.values():
                if isinstance(definition, list) and any(isinstance(v, (dict, list)) for v in definition):
                    raise ValueError("字典中的标签向量必须是一维")
            order = values.get("target_order") or list(target)
            if not isinstance(order, list) or any(not isinstance(n, str) for n in order) or len(order) != len(target) or set(order) != set(target):
                raise ValueError("标签顺序必须完整且与字典键一致")
            return {**values, "target_order": order}
        # 历史页面同时提交两个模式的草稿，以显式模式为准。
        if "label_mode" not in values and (values.get("overdue") or values.get("dpds")):
            if values.get("target") or values.get("targets") or values.get("evaluation_targets"):
                raise ValueError("现有标签与逾期口径只能选择一种")
            return {**values, "label_mode": "overdue"}
        return values


class LabelParams(TargetOptions):
    label_mode: Literal["target", "overdue", "python"] = "target"
    target_code: str = Field("", max_length=32000, title="Python 标签字典")
    source_fields: List[str] = Field(default_factory=list, title="标签输入字段")
    inferred_sources: List[str] = Field(default_factory=list, title="字典引用的字段")
    opaque_sources: bool = False

    @root_validator(skip_on_failure=True)
    def native_dictionary(cls, values):
        if values.get("label_mode") == "python":
            if values.get("task_type") == "regression" or values.get("target") is not None or any(values.get(k) for k in ("overdue", "dpds", "evaluation_targets", "positive_labels")):
                raise ValueError("Python 标签字典用于分类，请单独配置")
            from .flow_target_code import parse_target_program

            program = parse_target_program(values["target_code"])
            prior = values.get("target_order") or []
            index = values.get("primary_index", 0)
            if prior and prior != list(program.names) and index < len(prior):
                values["primary_index"] = program.names.index(prior[index]) if prior[index] in program.names else 0
            values.update(target_order=list(program.names), inferred_sources=list(program.sources), opaque_sources=program.opaque)
        return values

    task_type: Literal["classification", "regression"] = Field("classification", title="任务类型")
    target: Optional[Union[str, LabelDictionary]] = Field(None, title="标签定义")
    primary_index: int = Field(0, ge=0, title="主标签位置")
    positive_label: Any = 1
    evaluation_targets: List[str] = Field(default_factory=list)
    positive_labels: Dict[str, Any] = Field(default_factory=dict)
    drop_missing: bool = Field(True, title="删除主标签缺失的行")

    class Config:
        extra = "forbid"

    def recipe(self):
        # 历史口径的标识保存在 DataFrame.attrs 中，未使用的编辑器字段不改变其身份。
        exclude = {"inferred_sources", "opaque_sources", "tag", "operator", "dpd"}
        if self.label_mode != "python":
            exclude.update({"target_code", "source_fields"})
        return self.dict(exclude=exclude)

    @validator("overdue", "dpds", pre=True)
    def accept_scalar(cls, value):
        return [value] if isinstance(value, (str, int, float)) else value


class LabelLogicParams(LabelParams):
    target: Optional[Union[str, Dict[str, LabelField]]] = Field(None, title="标签逻辑")
    label_mode: Literal["target", "dict", "overdue", "python"] = "target"


def validate_columns(data, columns):
    if not columns or len(set(columns)) != len(columns) or any(c not in data for c in columns):
        raise ValueError("请选择数据集中存在且不重复的字段")


def source_columns(config, columns=None):
    if config.get("label_mode") == "python":
        from .flow_target_code import input_fields

        return input_fields(config, columns)
    if config.get("label_mode") == "overdue":
        return config.get("overdue", [])
    if isinstance(config.get("target"), dict):
        return list(dict.fromkeys(item["field"] for item in config["target"].values() if isinstance(item, dict)))
    if config.get("kind") == "explore":
        return config.get("targets", [])
    return list(dict.fromkeys([config.get("target"), *config.get("evaluation_targets", [])]))


def overdue_options(data, config):
    columns = source_columns(config)
    validate_columns(data, columns)
    if any(not pd.api.types.is_numeric_dtype(data[c]) for c in columns):
        raise ValueError("逾期字段必须为数值类型")
    if config.get("handle_missing_target") == "raise" and any(data[c].isna().any() for c in columns):
        raise ValueError("目标标签包含缺失值，请调整缺失标签处理")
    if not config.get("dpds"):
        raise ValueError("请至少填写一个逾期阈值")
    thresholds = normalize_dpd_values(config["dpds"])
    if any(value < 0 for value in thresholds):
        raise ValueError("逾期阈值必须为非负数")
    return dict(overdue=columns, dpds=thresholds, overdue_operator=config.get("overdue_operator", ">"), del_grey=config.get("del_grey", False), handle_missing_target=config.get("handle_missing_target", "drop"))


def _dictionary_value(data, name, definition):
    if not isinstance(definition, dict):
        return definition
    field = definition["field"]
    validate_columns(data, [field])
    series = data[field]
    op = definition.get("operator")
    if op is None:
        return series
    value = definition.get("value")
    if not isinstance(value, (bool, str, int, float)) or (isinstance(value, float) and not isfinite(value)):
        raise ValueError(f"标签“{name}”需要有效的比较值")
    comparisons = {"==": operator.eq, "!=": operator.ne, ">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le}
    if op not in ("==", "!=") and (not pd.api.types.is_numeric_dtype(series) or not isinstance(value, (int, float))):
        raise ValueError(f"标签“{name}”的大小比较需要数值字段和数值阈值")
    return comparisons[op](series, value).astype(float).where(series.notna())


def label_map(data, config, *, evaluation=False):
    """保留完整索引。每个口径独立应用缺失和灰样本规则。"""
    dictionary = config.get("target")
    if config.get("label_mode") == "overdue" or isinstance(dictionary, dict):
        if isinstance(dictionary, dict):
            order = config.get("target_order") or list(dictionary)
            definitions = {name: _dictionary_value(data, name, dictionary[name]) for name in order}
            frame, targets = bind_targets(data, target=definitions, del_grey=config.get("del_grey", False), handle_missing_target=config.get("handle_missing_target", "drop"))
        else:
            frame, targets = bind_targets(data, **overdue_options(data, config))
        labels = targets.y_map(frame)
        primary = config.get("primary_index", 0)
        if not 0 <= primary < len(labels):
            raise ValueError("主标签不在已配置的标签中")
        if primary:
            name = targets.names()[primary]
            return {name: labels[name], **labels}
        return labels
    names = source_columns(config)
    if names:
        validate_columns(data, names)
    positives = config.get("positive_labels", {})
    if set(positives).difference(names):
        raise ValueError("坏样本取值只能配置给已选择的标签")
    labels = {}
    for name in names:
        series = data[name]
        values = series.dropna().unique()
        positive = positives.get(name, config.get("positive_label", 1) if name == config.get("target") else 1)
        if pd.api.types.is_integer_dtype(series) and isinstance(positive, str) and positive.lstrip("-").isdigit():
            positive = int(positive)
        if len(values) > 2 or (not evaluation and len(values) != 2):
            raise ValueError(f"标签“{name}”必须恰好包含两个非空类别")
        if not isinstance(positive, (str, int, float, bool)) or (len(values) == 2 and positive not in values):
            raise ValueError(f"坏样本取值不在标签类别中：{name}")
        labels[name] = apply_missing_target(series.eq(positive).fillna(False).astype(float), series.isna(), config.get("handle_missing_target", "drop"))
    return labels


def training_label(labels):
    """训练主标签需同时有好坏样本，其他口径仍可用于单类评估。"""
    name, values = next(iter(labels.items()))
    if values.nunique() != 2:
        raise ValueError("主标签必须恰好包含两个非空类别，请检查坏样本取值和过滤条件")
    return name, values


def _overdue_labels(data, config, name=None):
    """逐个生成逾期标签并保留来源列和阈值，避免从标签名反推口径。"""
    options = overdue_options(data, config)
    columns = options.pop("overdue")
    thresholds = options.pop("dpds")
    for col in columns:
        projected = data[[col]]
        for dpd in thresholds:
            if name is not None and overdue_label(col, dpd, options["overdue_operator"]) != name:
                continue
            frame, targets = bind_targets(projected, overdue=col, dpds=dpd, **options)
            yield targets.names()[0], frame[targets.columns[0]], col, dpd


def iter_labels(data, config, name=None):
    """逐个生成汇总或筛选所需的标签，沿用同一套灰样本和缺失规则。"""
    if config.get("label_mode") == "overdue":
        for label, values, _, _ in _overdue_labels(data, config, name):
            yield label, values
    else:
        if name is not None:
            if isinstance(config.get("target"), dict) and name in config["target"]:
                config = dict(config, target={name: config["target"][name]}, target_order=[name])
            elif name in config.get("targets", []):
                positives = config.get("positive_labels", {})
                config = dict(config, targets=[name], positive_labels={name: positives[name]} if name in positives else {})
            else:
                return
        yield from label_map(data, config).items()


def preview_counts(data, config, *, detailed=False):
    """详细预览分别统计原始缺失和灰区，处理后的有效量沿用实际标签。"""
    if not detailed:
        for name, values in iter_labels(data, config):
            yield _counts(name, values)
        return
    if config.get("label_mode") == "overdue":
        for name, values, column, dpd in _overdue_labels(data, config):
            source = data[column]
            grey = overdue_grey_mask(source, dpd, config.get("overdue_operator", ">"))
            yield _counts(name, values, source, int(grey.sum()))
        return
    # 预览允许全空或单类标签；训练入口仍校验主标签须同时包含好坏样本。
    dictionary = config.get("target")
    for name, values in label_map(data, config, evaluation=True).items():
        if isinstance(dictionary, dict):
            definition = dictionary[name]
            source = data[definition["field"]] if isinstance(definition, dict) else pd.Series(np.asarray(definition))
            raw = not isinstance(definition, dict) or definition.get("operator") is None
            grey = int((source.notna() & ~source.isin([0, 1])).sum()) if raw else 0
        else:
            source, grey = data[name], 0
        yield _counts(name, values, source, grey)


def _counts(name, values, source=None, grey=0):
    valid, bad = int(values.count()), int(values.sum())
    result = {"标签": name, "有效样本": valid, "好样本": valid - bad, "坏样本": bad, "剔除样本": len(values) - valid, "坏样本率": bad / valid if valid else None}
    if source is not None:
        result.update(总样本数=len(values), 缺失样本数=int(source.isna().sum()), 灰样本数=grey)
        result.update({key + "数": result[key] for key in ("有效样本", "剔除样本", "好样本", "坏样本")})
    return result
