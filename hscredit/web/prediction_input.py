"""按训练时的原始字段契约将 JSON 记录还原为预测输入。"""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from hscredit.core.models._contracts import FeatureSchema


def input_schema(model):
    """只读取原始输入或流水线第一步的 schema，后续步骤可能已经变换字段。"""
    while True:
        schema = getattr(model, "feature_schema_", None)
        if isinstance(schema, FeatureSchema) and schema.named:
            return schema
        if not isinstance(model, Pipeline):
            return None
        model = next((step for _, step in model.steps if step is not None and not isinstance(step, str)), None)


def _timestamps(values, dtype):
    timezone = getattr(dtype, "tz", None)
    result = []
    for value in values:
        if value is None:
            result.append(pd.NaT)
            continue
        if not isinstance(value, str):
            raise ValueError("日期须使用 ISO 日期或时间字符串")
        stamp = pd.Timestamp(value)
        if pd.isna(stamp) or (stamp.tzinfo is None) != (timezone is None):
            raise ValueError("日期的时区与训练字段不一致")
        result.append(stamp if timezone is None else stamp.tz_convert(timezone))
    return pd.array(result, dtype=dtype)


def _json_column(values, dtype):
    if isinstance(dtype, pd.CategoricalDtype):
        if pd.api.types.is_datetime64_any_dtype(dtype.categories.dtype):
            values = _timestamps(values, dtype.categories.dtype)
        categorical = pd.Categorical(values, dtype=dtype)
        if np.any(pd.isna(categorical) & ~pd.isna(values)):
            raise ValueError("含训练类别以外的取值")
        return categorical
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return _timestamps(values, dtype)
    # 从 JSON 原值构造可空整数，避免有 null 时先转 float64 丢失大整数精度。
    return pd.array(np.asarray(values, dtype=object), dtype=dtype)


def prediction_frame(model, records, fields):
    """保留原始字段身份、类别域、时区及可空类型，旧制品沿用其已有字段信息。"""
    recipe = getattr(model, "hscredit_inference_", {}).get("processing")
    if recipe:
        from .deployment import prepare_inputs

        return prepare_inputs(recipe, records)
    schema = input_schema(model)
    if schema is None:
        return pd.DataFrame.from_records(records, columns=fields or None)
    columns = {}
    for name, dtype in zip(schema.names, schema.dtypes or (None,) * len(schema.names)):
        key = str(name)
        try:
            values = [record[key] for record in records]
        except KeyError as exc:
            raise ValueError(f"样本缺少训练字段 {key}") from exc
        if isinstance(dtype, pd.api.extensions.ExtensionDtype) or pd.api.types.is_datetime64_any_dtype(dtype):
            try:
                values = _json_column(values, dtype)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"字段 {key} 的取值无法按训练类型 {dtype} 读取：{exc}") from exc
        columns[name] = values
    return pd.DataFrame(columns, index=pd.RangeIndex(len(records)))
