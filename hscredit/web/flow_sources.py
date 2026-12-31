"""流程画布取数：读取表格、可信 pickle、内置样例及 HTTP 数据文件。"""

import io
import os
from pathlib import Path
from collections.abc import Mapping
from tempfile import TemporaryDirectory
from typing import Literal

import pandas as pd
from fastapi import File, Form, HTTPException, Request, UploadFile
from pydantic import Field

from .demo import DEMO_TARGET, demo_frame
from .dictionary_labels import attach_dictionary, dictionary_entries
from .downloads import DownloadOptions, fetch_content, process_file, processing_output, replay_request, saved_download
from .storage import upload_stream


def read_table(content, filename, encoding="utf-8-sig", sheet=""):
    """按文件名及编码读取 CSV、Excel 或 Parquet。

    **参数**

    :param content: 可定位的二进制文件对象、文件路径或字节内容。
    :param filename: 输入文件名，用于选择读取器。
    :param encoding: 读取 CSV 时使用的字符编码。
    :param sheet: Excel 工作表名称或序号。

    **输出结果**

    保留字段名的 DataFrame。

    **演示样例**

    .. code-block:: python

        frame = read_table(content, "订单.csv", encoding="utf-8")
    """
    suffix = Path(filename).suffix.lower()
    if encoding not in {"utf-8-sig", "utf-8", "gb18030"}:
        raise ValueError("不支持该编码")
    source = io.BytesIO(content) if isinstance(content, (bytes, bytearray, memoryview)) else content
    try:
        if suffix == ".csv":
            return pd.read_csv(source, encoding=encoding)
        if suffix == ".xlsx":
            return pd.read_excel(source, sheet_name=sheet or 0)
        if suffix == ".parquet":
            return pd.read_parquet(source)
    except Exception as exc:
        raise ValueError("读取表格失败，请检查文件格式、编码或工作表") from exc
    raise ValueError("支持 CSV、XLSX 和 Parquet 表格")


class DownloadRequest(DownloadOptions):
    """配置远程表格的地址、格式、编码和工作表。

    **参数**

    :param url: 远程表格地址。
    :param format: 表格文件格式。
    :param name: 结果名称或稳定的步骤标识。
    :param encoding: 读取 CSV 时使用的字符编码。
    :param sheet: Excel 工作表名称或序号。

    **输出结果**

    返回 DownloadRequest 配置实例，字段通过类型与取值校验。

    **演示样例**

    .. code-block:: python

        DownloadRequest(url="https://example.org/loans.csv", format="csv")
    """

    url: str = Field(min_length=1, max_length=8192)
    format: Literal["auto", "csv", "xlsx", "parquet"] = "auto"
    name: str = Field("", max_length=150)
    encoding: str = "utf-8-sig"
    sheet: str = ""

    class Config:
        """设置请求字段校验约束。

        **参数**

        无。

        **输出结果**

        Pydantic 读取该内部配置以拒绝未知字段。

        **演示样例**

        .. code-block:: python

            policy = DownloadRequest.Config.extra
        """

        extra = "forbid"


def download_frame(request):
    """获取 HTTP(S) 表格并按已配置的格式解析。

    **参数**

    :param request: 当前接口的请求配置。

    **输出结果**

    下载并解析的数据表。

    **演示样例**

    .. code-block:: python

        frame = download_frame(DownloadRequest(url=url, format="csv"))
    """
    output = processing_output(request) if request.processor != "none" else None
    with TemporaryDirectory(prefix="hscredit-download-") as tmp:
        source = Path(tmp) / "input.bin"
        filename = fetch_content(request, source)
        if output is not None:
            source = process_file(source, request, output)
            filename = source.name
        if request.format != "auto":
            filename = "data." + request.format
        return read_table(source, filename, request.encoding, request.sheet)


def load_datasets(key):
    """按名称调用 hscredit 内置数据加载器。

    **参数**

    :param key: 已注册的算子、模型或数据集标识。

    **输出结果**

    所选样例的 DataFrame。

    **演示样例**

    .. code-block:: python

        frame = load_datasets("germancredit")
    """
    from hscredit.utils.datasets import germancredit, load_iris, load_titanic

    loaders = {"hscredit_dataset": demo_frame, "hscredit_full": lambda: demo_frame(full=True), "germancredit": germancredit, "iris": load_iris, "titanic": load_titanic}
    if key not in loaders:
        raise ValueError("未知内置数据集")
    return loaders[key]()


def pickle_dataframe(file, *, source_name=None):
    """将可信 Pickle 文件中的表、列或记录集合转换为 DataFrame。

    **参数**

    :param file: 可信来源的 Pickle 文件路径或文件对象。
    :param source_name: 可选的原始文件名。

    **输出结果**

    原表或由支持的数据结构构造的表。

    **演示样例**

    .. code-block:: python

        frame = pickle_dataframe(path, source_name="样本.pkl")
    """
    from hscredit.utils.io import load_pickle

    value = load_pickle(file, source_name=source_name)
    if isinstance(value, pd.DataFrame):
        return value
    if isinstance(value, pd.Series):
        return value.to_frame()
    if isinstance(value, Mapping) or (isinstance(value, list) and all(isinstance(row, Mapping) for row in value)):
        return pd.DataFrame(value)
    raise ValueError("pickle 中需要 DataFrame、Series、按列字典或记录列表")


def read_snapshot(workspace, dataset_id, revision, *, source="pandas_frame", acquisition=None, suffix="", frame=None, columns=None):
    """按版本读取数据；显式启用刷新时根据取数配置重新获取。

    **参数**

    :param workspace: 工作空间，负责按版本读取快照及定位资源。
    :param dataset_id: 已登记数据集的内部标识。
    :param revision: 要读取的数据集版本号。
    :param source: 取数节点标识，控制刷新时读取数据的方式。
    :param acquisition: 取数方式附带的文件、链接或查询配置。
    :param suffix: 多来源场景下用于区分环境变量的后缀。
    :param columns: 下游字段集明确保留的快照列。
    :param frame: 当前上游输入的数据表。

    **输出结果**

    统一规范化的快照表或刷新结果。

    **演示样例**

    .. code-block:: python

        frame = read_snapshot(workspace, asset["id"], asset["revision"])
    """
    if source == "graph_dataset":
        return workspace.read_graph_dataset(dataset_id, revision)
    if os.environ.get("HSCREDIT_FLOW_REFRESH") != "1":
        return workspace.read_flow_frame(dataset_id, revision, columns=columns)
    config = acquisition or {}
    encoding = config.get("encoding", "utf-8-sig")
    sheet = config.get("sheet", "")
    if source == "load_datasets":
        result = load_datasets(config.get("builtin", "hscredit_dataset"))
    elif source == "query_database":
        import asyncio
        import json
        from hscredit.database.registry import NOSQL_PORTS
        from .database_import import DatabaseImportRequest, query_dataframe

        connection = json.loads(os.environ["HSCREDIT_FLOW_DB_CONNECTION" + suffix])
        if config.get("db_type") and config["db_type"] != connection.get("db_type"):
            raise ValueError("刷新连接的数据库类型与流程取数配置不一致")
        field = "query" if connection.get("db_type") in NOSQL_PORTS else "sql"
        query = config.get(field) or os.environ["HSCREDIT_FLOW_" + field.upper() + suffix]
        result = asyncio.run(query_dataframe(DatabaseImportRequest(**connection, name="流程取数", **{field: query})))
    elif source == "download_table":
        url = os.environ.get("HSCREDIT_FLOW_URL" + suffix) or config.get("url", "")
        result = download_frame(DownloadRequest(url=url, format=config.get("format", "auto"), encoding=encoding, sheet=sheet, **replay_request(config, suffix)))
    elif source == "pandas_frame" and frame is not None and not config.get("filename"):
        result = frame
    elif source in {"load_pickle", "pandas_frame"}:
        path = Path(os.environ.get("HSCREDIT_FLOW_FILE" + suffix) or config.get("filename") or os.environ["HSCREDIT_FLOW_FILE" + suffix])
        result = pickle_dataframe(path) if source == "load_pickle" else read_table(path, path.name, encoding=encoding, sheet=sheet)
    else:
        raise ValueError("未知的取数方式：" + source)
    refreshed = workspace.normalize_frame(result)
    # 回放也可脱离原工作空间取数，仅在绑定快照仍可用时复用其字段说明。
    try:
        metadata = workspace.dataset_version(dataset_id, revision, include_examples=False)
    except (FileNotFoundError, ValueError):
        return refreshed
    entries = dictionary_entries(metadata, refreshed.columns)
    return attach_dictionary(refreshed, {entry["field"]: entry for entry in entries})


def install_flow_sources(app, workspace):
    """为平台应用注册内置、下载和可信文件的取数接口。

    **参数**

    :param app: 注册接口的 FastAPI 应用。
    :param workspace: 工作空间，负责按版本读取快照及定位资源。

    **输出结果**

    None；导入成功的快照写入 workspace。

    **演示样例**

    .. code-block:: python

        install_flow_sources(app, workspace)
    """

    @app.post("/api/flow/sources/download")
    def download(request: DownloadRequest, connection: Request):
        """获取链接中的表格并登记为可重放的快照。

        **参数**

        :param request: 远程文件的 URL、格式、名称及解析设置。
        :param connection: HTTP 客户端连接，用于核对本机脚本的执行来源。

        **输出结果**

        新数据集的元数据。

        **演示样例**

        .. code-block:: python

            asset = client.post("/api/flow/sources/download", json=config).json()
        """
        if request.processor != "none" and (not connection.client or connection.client.host not in {"127.0.0.1", "::1"}):
            raise HTTPException(403, "请在平台所在的本机执行下载前处理脚本")
        frame = download_frame(request)
        recipe = saved_download(request)
        dataset = workspace.add_dataset(frame, request.name.strip() or "链接数据集")
        return {**dataset, "download_recipe": recipe}

    @app.post("/api/flow/sources/pickle")
    def pickle_frame(request: Request, file: UploadFile = File(...), trusted: bool = Form(False), name: str = Form("")):
        """将本机已确认为可信的 Pickle 表格登记到数据工作空间。

        **参数**

        :param request: 用来读取客户端地址的请求对象。
        :param file: 上传的 Pickle 文件。
        :param trusted: 用户对文件来源的显式确认。
        :param name: 数据集显示名，省略时取文件名。

        **输出结果**

        新数据集的元数据。

        **演示样例**

        .. code-block:: python

            asset = client.post("/api/flow/sources/pickle", files=files, data={"trusted": True}).json()
        """
        if not trusted or not request.client or request.client.host not in {"127.0.0.1", "::1"}:
            raise ValueError("请在平台本机确认 pickle 来自可信来源后导入")
        try:
            frame = pickle_dataframe(upload_stream(file), source_name=file.filename)
        except Exception:
            raise ValueError("无法读取为 DataFrame，请检查 pickle 文件内容和格式") from None
        return workspace.add_dataset(frame, name.strip() or Path(file.filename or "pickle").stem)

    @app.post("/api/flow/sources/builtin/{key}")
    def builtin(key: Literal["hscredit_dataset", "hscredit_full", "germancredit", "iris", "titanic"]):
        """载入指定内置数据集并附带默认字段配置。

        **参数**

        :param key: 内置数据集标识。

        **输出结果**

        已登记的数据集元数据。

        **演示样例**

        .. code-block:: python

            asset = client.post("/api/flow/sources/builtin/germancredit").json()
        """
        frame = load_datasets(key)
        if key in {"hscredit_dataset", "hscredit_full"}:
            from hscredit.utils.datasets import _hscredit_field_groups

            _, overdue, features = _hscredit_field_groups(frame.columns.drop(DEMO_TARGET))
            defaults = {"default_target": DEMO_TARGET, "default_features": features, "default_date": "授信时间", "default_amount": "loan_amt", "default_overdue": overdue}
            return workspace.add_dataset(frame, "衡枢现金贷 · 全量字段" if key == "hscredit_full" else "衡枢现金贷样例", defaults=defaults)
        target = {"germancredit": "class", "titanic": "survived", "iris": "target"}[key]
        return workspace.add_dataset(frame, key, defaults={"default_target": target})
