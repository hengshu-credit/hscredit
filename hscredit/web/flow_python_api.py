"""流程代码编辑器使用的本机 Python API 签名，仅检查平台已知的模块与方法。"""

import inspect
from functools import lru_cache
from importlib import import_module

import numpy as np
import pandas as pd

from . import custom_operators, flow_operators, flow_selectors, flow_sources
from .flow import OPERATORS, implementation_api, operator_family
from .storage import Workspace
from .targets import LabelLogicParams


def _members(owner, names):
    """读取可信模块或类中指定成员的签名与文档首句。

    **参数**

    :param owner: 补全目录使用的模块或类。
    :param names: 需要说明的名称列表。

    **输出结果**

    供代码编辑器展示的成员元数据字典。

    **演示样例**

    .. code-block:: python

        members = _members(pd.DataFrame, ["head","groupby"])
    """
    result = {}
    for name in sorted(set(names)):
        try:
            obj = getattr(owner, name, None)
        except (ImportError, OSError):
            # 可选后端未安装时，其他原生 API 仍可提供提示。
            continue
        if obj is None:
            continue
        params = []
        try:
            signature = inspect.signature(obj)
            params = [p.name for p in signature.parameters.values() if p.name not in {"self", "cls"} and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
            detail = str(signature)
        except (ValueError, TypeError):
            detail = ""
        doc = inspect.getdoc(obj) or ""
        result[name] = {"signature": detail, "params": params, "callable": callable(obj), "doc": doc.partition("\n")[0]}
    return result


@lru_cache(maxsize=1)
def completion_catalog():
    """构建生成脚本所用 Python 模块、方法和形参的离线提示。

    **参数**

    无。

    **输出结果**

    按模块或数据类型分组的补全目录。

    **演示样例**

    .. code-block:: python

        items = completion_catalog()["flow"]
    """
    functions = {operator_family(key) for key in OPERATORS} | {"select_fields", "save_frames", "save_artifact"}
    flow = _members(flow_operators, functions)
    flow["label_definition"]["params"].extend(LabelLogicParams.schema()["properties"])
    # 只补全画布登记过的类。模块路径同时用于识别导入语句与构造参数。
    modules = {}
    for key in OPERATORS:
        for path in implementation_api(key):
            module, name = path.rsplit(".", 1)
            if module in {"hscredit.core.binning", "hscredit.core.encoders", "hscredit.core.selectors", "hscredit.core.models"}:
                modules.setdefault(module, set()).add(name)
    return {
        **{module: _members(import_module(module), names) for module, names in modules.items()},
        "flow": flow,
        "sources": _members(flow_sources, ["read_snapshot", "read_table", "download_frame", "load_datasets", "pickle_dataframe"]),
        "selection": _members(flow_selectors, ["fit_selector", "apply_selection", "save_selection"]),
        "custom": _members(custom_operators, ["run_operator", "save_report"]),
        "workspace": _members(Workspace, ["read_dataset", "dataset_version", "list", "add_dataset", "normalize_frame"]),
        "pd": _members(pd, ["DataFrame", "Series", "concat", "merge", "to_numeric", "to_datetime", "isna", "notna", "read_csv", "read_parquet", "read_excel"]),
        "np": _members(np, ["array", "asarray", "where", "select", "isnan", "isfinite", "mean", "abs", "log", "log1p", "clip", "nan"]),
        "DataFrame": _members(pd.DataFrame, ["columns", "index", "shape", "dtypes", "loc", "iloc", "copy", "assign", "merge", "join", "groupby", "drop", "dropna", "fillna", "query", "sort_values", "head", "tail", "describe", "to_csv", "to_parquet"]),
        "Series": _members(pd.Series, ["index", "dtype", "astype", "gt", "ge", "lt", "le", "eq", "ne", "isin", "between", "where", "mask", "isna", "notna", "fillna", "clip", "map", "apply", "sum", "mean", "to_numpy", "value_counts"]),
    }
