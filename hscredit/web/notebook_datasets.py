"""在 Notebook 和本地 Python 中直接读取平台工作区的数据快照。"""

import os
import re
from numbers import Integral
from pathlib import Path


def _workspace(data_dir):
    from .storage import Workspace

    if data_dir is None:
        data_dir = os.environ.get("HSCREDIT_PLATFORM_DIR") or Path.home() / ".hscredit" / "platform"
    root = Path(data_dir).expanduser()
    if not (root / "datasets").is_dir():
        raise FileNotFoundError(f"找不到平台数据目录「{root}」，请先启动平台或用 data_dir 指定已有工作区")
    return Workspace(root)


def list_datasets(*, data_dir=None):
    """列出当前平台「数据管理」中可用的表格、划分子集和图数据集。

    :param data_dir: 可选的平台数据目录。内嵌 JupyterLab 自动使用当前平台目录，
        外部 Python 默认读取 ~/.hscredit/platform。
    :return: pandas DataFrame，含数据集名称、数据集ID、版本、类型、行数、字段数与父数据集ID。
        图数据集的行数为监督目标数。

    **参考样例**

    >>> from hscredit.web import list_datasets
    >>> list_datasets()  # doctest: +SKIP
    """
    import pandas as pd

    items = _workspace(data_dir).list("datasets", include_examples=False)
    return pd.DataFrame(
        [
            (
                item["name"],
                item["id"],
                item.get("revision", 1),
                "图" if item.get("kind") == "graph" else "子集" if item.get("parent_id") else "表格",
                item["rows"],
                len(item["columns"]),
                item.get("parent_id"),
            )
            for item in items
        ],
        columns=["数据集名称", "数据集ID", "版本", "类型", "行数", "字段数", "父数据集ID"],
    )


def _snapshot(workspace, key, revision):
    if not isinstance(key, str) or not key.strip():
        raise ValueError("请输入非空的数据集ID或名称")
    key = key.strip()
    if isinstance(revision, Integral) and not isinstance(revision, bool):
        # list_datasets() 中的版本标量可能是 numpy.int64。
        revision = int(revision)
    if re.fullmatch(r"[0-9a-f]{32}", key):
        try:
            return workspace.dataset_version(key, revision, include_examples=False)
        except FileNotFoundError:
            # 数据集名称也可能恰好为 32 位十六进制字符串。
            pass
    matches = [item for item in workspace.list("datasets", include_examples=False) if item["name"] == key]
    if not matches:
        raise FileNotFoundError(f"找不到数据集「{key}」，请用 list_datasets() 查看当前数据集")
    if len(matches) > 1:
        raise ValueError(f"存在多个同名数据集「{key}」，请从 list_datasets() 中选择数据集ID读取")
    if revision is None:
        return matches[0]
    return workspace.dataset_version(matches[0]["id"], revision, include_examples=False)


def read_dataset(id_or_name, *, columns=None, revision=None, data_dir=None):
    """从平台读取指定数据集的完整快照或所选字段，修改返回值不会写回平台。

    :param id_or_name: 数据集ID或唯一名称。重名时请使用 list_datasets() 中的数据集ID。
    :param columns: 按顺序读取的字段名序列，默认读取全部字段。宽表建议按需指定字段。
    :param revision: 正整数版本号，省略时读取当前版本。划分子集自动使用绑定的源版本。
    :param data_dir: 可选的平台数据目录，默认与 list_datasets() 一致。
    :return: 表格和子集返回 pandas DataFrame。图数据集返回 GraphDataset，可调用 summary() 查看图规模。

    **参考样例**

    >>> from hscredit.web import read_dataset
    >>> df = read_dataset("放款数据", columns=["放款金额", "FPD"])  # doctest: +SKIP
    >>> df.groupby("FPD")["放款金额"].mean()  # doctest: +SKIP
    """
    workspace = _workspace(data_dir)
    metadata = _snapshot(workspace, id_or_name, revision)
    if metadata.get("kind") == "graph":
        if columns is not None:
            raise ValueError("图数据集不支持按表格字段读取，请省略 columns")
        return workspace.read_graph_dataset(metadata["id"], metadata.get("revision", 1))
    if columns is not None:
        if isinstance(columns, (str, bytes)) or not hasattr(columns, "__iter__"):
            raise TypeError("columns 必须为字段名序列，例如 ['放款金额', 'FPD']")
        columns = list(columns)
        if not all(isinstance(field, str) for field in columns):
            raise TypeError("columns 中的字段名必须为字符串")
        if len(set(columns)) != len(columns):
            raise ValueError("columns 不能包含重复字段")
        available = {field["name"] for field in metadata["columns"]}
        missing = [field for field in columns if field not in available]
        if missing:
            raise ValueError(f"数据集「{metadata['name']}」不存在字段：{missing}")
        if not columns:
            import pandas as pd

            return pd.DataFrame(index=pd.RangeIndex(metadata["rows"]))
    return workspace.read_snapshot_columns(metadata, columns)
