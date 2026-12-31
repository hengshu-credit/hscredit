"""数据库公共门面。"""

from pathlib import Path
from itertools import chain
from typing import Any, Mapping, Optional, Sequence

import pandas as pd

from ..exceptions import InputValidationError, StateError, ValidationError
from .exceptions import (
    DatabaseCapabilityError,
    DatabaseConnectionError,
    DatabaseMetadataError,
    DatabaseWriteError,
    database_error_from,
)
from .metadata import MetadataInspection, metadata_frame, parse_targets
from .json_projection import normalize_json_projection
from .registry import canonical_adapter_name, get_adapter_class
from .stream import QueryStream
from .tunnel import TCP_DATABASES, DatabaseTunnel, SSHTunnelConfig
from .types import PoolOptions, WRITE_MODES, WriteResult, validate_result_type
from .writing import BatchWriteResult, iter_write_batches, split_qualified_name


class Database:
    """统一数据库连接与操作门面。

    **参数**

    :param database_type: 已注册数据库类型或别名。
    :type database_type: str
    :param pool_options: 连接池配置。
    :type pool_options: mapping or PoolOptions, optional
    :param adapter_options: 后端专有配置。
    :type adapter_options: mapping, optional
    :param tunnel: SSH 跳板机配置，支持密码、公钥或组合认证。数据库连接参数仍填写跳板机可访问的地址。
    :type tunnel: mapping, optional

    **属性**

    adapter
        当前数据库适配器实例。

    **参考样例**

    >>> with Database("mysql", host="127.0.0.1", database="risk") as db:
    ...     rows = db.query("SELECT 1", result="rows")

    :param connect_kwargs: 直接传给数据库驱动的连接关键字参数，例如 host、port、database、user；参数集合取决于所选后端。
    """

    _tunnel: Optional[DatabaseTunnel] = None

    def __init__(
        self,
        database_type: str,
        *,
        pool_options: Optional[Mapping[str, Any]] = None,
        adapter_options: Optional[Mapping[str, Any]] = None,
        tunnel: Optional[Mapping[str, Any]] = None,
        **connect_kwargs: Any,
    ):
        self.database_type = canonical_adapter_name(database_type)
        self.adapter_options = dict(adapter_options or {})
        self._closed = False

        adapter_class = get_adapter_class(self.database_type)
        pool_options_class = getattr(adapter_class, "pool_options_class", PoolOptions)
        self.pool_options = pool_options_class.from_mapping(pool_options)
        if tunnel is not None:
            if self.database_type not in TCP_DATABASES:
                raise DatabaseCapabilityError(f"数据库 {self.database_type} 不支持通过 Database 建立 SSH 隧道")
            if not isinstance(tunnel, Mapping):
                raise ValidationError("tunnel 须为 SSH 配置映射")
            try:
                config = SSHTunnelConfig(**tunnel)
            except TypeError:
                raise ValidationError("请检查 SSH 配置字段并提供 host 和 username") from None
            if self.database_type == "starrocks":
                self.adapter_options["_ssh_tunnel"] = True
            self._tunnel = DatabaseTunnel(self.database_type, connect_kwargs, config)
            connect_kwargs = self._tunnel.connect_kwargs

        try:
            self.adapter = adapter_class(
                connect_kwargs=dict(connect_kwargs),
                pool_options=self.pool_options,
                adapter_options=self.adapter_options,
            )
        except BaseException as exc:
            if self._tunnel is not None:
                self._tunnel.close()
            if not isinstance(exc, Exception):
                raise
            raise DatabaseConnectionError(f"初始化 {self.database_type} 数据库适配器失败，请检查连接参数和可选依赖") from exc

    @property
    def closed(self) -> bool:
        """数据库门面是否已经关闭。

        :return: 已调用  :meth:`close`  时为 ``True`` ，否则为 ``False`` 。
        :rtype: bool
        """

        return self._closed

    def _ensure_open(self) -> None:
        if self._closed:
            raise StateError("数据库连接已经关闭")

    def ping(self) -> bool:
        """执行最小只读探测，SQL 使用常量查询，NoSQL 使用对应适配器的探测方法。"""
        self._ensure_open()
        if self.adapter.is_nosql:
            return bool(self._call_nosql("ping"))
        sql = "SELECT 1 FROM DUAL" if self.database_type == "oracle" else "SELECT 1"
        rows = self.query(sql, result="rows")
        return bool(rows and rows[0][0] == 1)

    def query(self, sql: str, params: Any = None, result: str = "dataframe") -> Any:
        """一次性执行查询并返回全部结果。

        大结果集建议改用  :meth:`stream_query`  或  :meth:`read_query` ，避免一次性占用过多内存。

        :param sql: 查询 SQL，或图数据库的一条只读 Cypher、nGQL、AQL 查询。
        :type sql: str
        :param params: 按底层驱动参数风格绑定的 SQL 参数，默认为 ``None`` 。
        :type params: Any
        :param result: 默认值为 ``'dataframe'`` 。结果类型，支持 ``dataframe`` 、 ``records`` 和 ``rows``
        :type result: str
        :return: ``dataframe`` 返回 DataFrame； ``records`` 返回记录字典列表； ``rows`` 返回原始行列表。
        :raises StateError: 数据库门面已经关闭。
        :raises ValidationError: ``result`` 不是支持的结果类型。
        :raises DatabaseQueryError: 数据库执行查询失败。

        **参考样例**

        >>> frame = db.query("SELECT id FROM events WHERE id > %s", params=(10,))
        >>> records = db.query("SELECT id FROM events", result="records")
        """

        self._ensure_open()
        return self.adapter.query(sql, params=params, result=result)

    def execute(self, sql: str, params: Any = None) -> Any:
        """执行单条 DDL 或 DML SQL。

        :param sql: 要执行的 SQL。
        :type sql: str
        :param params: 按底层驱动参数风格绑定的 SQL 参数，默认为 ``None`` 。
        :type params: Any
        :return: 适配器报告的影响行数或原生执行结果。
        :raises StateError: 数据库门面已经关闭。
        :raises DatabaseQueryError: SQL 执行失败。
        """

        self._ensure_open()
        return self.adapter.execute(sql, params=params)

    def executemany(self, sql: str, values: Any) -> Any:
        """使用多组绑定值批量执行同一条 SQL。

        :param sql: 带驱动占位符的 SQL。
        :type sql: str
        :param values: 每行一组参数的可迭代对象。
        :type values: Any
        :return: 适配器报告的累计影响行数或原生执行结果。
        :raises StateError: 数据库门面已经关闭。
        :raises DatabaseQueryError: 批量执行失败。
        """

        self._ensure_open()
        return self.adapter.executemany(sql, values)

    @property
    def native_client(self) -> Any:
        """返回公开了原生客户端的适配器所持有的客户端。"""

        self._ensure_open()
        client = getattr(self.adapter, "client", None)
        if client is None:
            raise DatabaseCapabilityError(f"数据库 {self.database_type} 没有原生客户端接口")
        return client

    def _call_nosql(self, method_name: str, *args: Any, **kwargs: Any) -> Any:
        self._ensure_open()
        method = getattr(self.adapter, method_name, None)
        if not callable(method):
            raise DatabaseCapabilityError(f"数据库 {self.database_type} 不支持 NoSQL 方法 {method_name}")
        return method(*args, **kwargs)

    def read_one(self, resource: Any, selector: Any = None, **options: Any) -> Any:
        """读取单个 Redis key、首条文档或首条图查询记录。

        :param resource: Redis key、MongoDB 集合名、Elasticsearch 索引模式或图查询语句。
        :param selector: MongoDB 查询条件、Elasticsearch Query DSL 子句或图查询绑定参数，默认 None。
        :param options: 后端读取选项，例如 Elasticsearch 的 projection、sort 和 page_size。
        """

        return self._call_nosql("read_one", resource, selector, **options)

    def read_many(self, resource: Any, selector: Any = None, **options: Any) -> Any:
        """批量读取 Redis 键值、文档或图查询记录。

        :param resource: Redis key 序列、MongoDB 集合名、Elasticsearch 索引模式或图查询语句。
        :param selector: MongoDB 查询条件、Elasticsearch Query DSL 子句或图查询绑定参数，默认 None。
        :param options: 后端读取选项，例如 Elasticsearch 的 projection、sort 和 page_size。
        """

        return self._call_nosql("read_many", resource, selector, **options)

    def read(self, resource: Any, selector: Any = None, **options: Any) -> Any:
        """根据输入形态自适应执行单条或批量读取。

        :param resource: Redis key 或 key 序列、MongoDB 集合名、Elasticsearch 索引模式或图查询语句。
        :param selector: MongoDB 查询条件、Elasticsearch Query DSL 子句或图查询绑定参数，默认 None。
        :param options: 后端读取选项，例如 Elasticsearch 的 projection、sort 和 page_size。
        """

        return self._call_nosql("read", resource, selector, **options)

    def write_one(self, resource: Any, data: Any, **options: Any) -> Any:
        """写入单个 Redis key 或 MongoDB 文档。

        :param resource: Redis 的 key 或 MongoDB 的集合名；批量接口也接受后端支持的 key 序列或映射。
        :param data: Redis 的值或 MongoDB 文档；批量写入使用键值映射或文档序列。
        :param options: 传给当前后端的操作选项；Redis 与 MongoDB 支持的选项不同，见数据库使用指南。
        """

        return self._call_nosql("write_one", resource, data, **options)

    def write_many(self, resource: Any, data: Any = None, **options: Any) -> Any:
        """批量写入 Redis key-value 或 MongoDB 文档。

        :param resource: Redis 的 key 或 MongoDB 的集合名；批量接口也接受后端支持的 key 序列或映射。
        :param data: Redis 的值或 MongoDB 文档；批量写入使用键值映射或文档序列。 默认 ``None``。
        :param options: 传给当前后端的操作选项；Redis 与 MongoDB 支持的选项不同，见数据库使用指南。
        """

        return self._call_nosql("write_many", resource, data, **options)

    def write(self, resource: Any, data: Any = None, **options: Any) -> Any:
        """根据适配器类型写入 SQL 表或 NoSQL 资源。

        SQL 数据库使用 ``write(表名, 数据, ...)`` ，默认按 ``mode="a"`` 进入
        :meth:`stream_write`  流水线；目标表不存在时根据首批数据自动建表。Redis 和
        MongoDB 保持原有自适应单条/批量写入语义。

        :param resource: SQL 目标表限定名、Redis key/映射或 MongoDB collection。
        :type resource: Any
        :param data: 默认值为 ``None`` 。SQL DataFrame/记录迭代器、Redis 值或 MongoDB 文档
        :type data: Any
        :param options: SQL 写入模式、批次、键字段和方言参数，或 NoSQL 后端选项。
        :return: SQL 返回  :class:`WriteResult` ；NoSQL 返回  :class:`NoSQLWriteResult` 。
        :raises StateError: 数据库门面已经关闭。
        :raises DatabaseCapabilityError: 后端不能保证请求的写入语义。
        :raises DatabaseWriteError: SQL 表准备或分批写入失败。

        **参考样例**

        >>> result = db.write("risk.events", frame, key_columns="id")
        >>> result = db.write("risk.events", frame, mode="r", key_columns=["id"])
        """

        self._ensure_open()
        if self.adapter.is_nosql:
            return self._call_nosql("write", resource, data, **options)
        return self.stream_write(data, resource, **options)

    def delete_one(self, resource: Any, selector: Any = None, **options: Any) -> Any:
        """删除单个 Redis key 或首个匹配 MongoDB 文档。

        :param resource: Redis 的 key 或 MongoDB 的集合名；批量接口也接受后端支持的 key 序列或映射。
        :param selector: MongoDB 查询条件映射；Redis 通常使用 resource 指定 key，默认 None。
        :param options: 传给当前后端的操作选项；Redis 与 MongoDB 支持的选项不同，见数据库使用指南。
        """

        return self._call_nosql("delete_one", resource, selector, **options)

    def delete_many(self, resource: Any, selector: Any = None, **options: Any) -> Any:
        """批量删除 Redis keys 或 MongoDB 文档。

        :param resource: Redis 的 key 或 MongoDB 的集合名；批量接口也接受后端支持的 key 序列或映射。
        :param selector: MongoDB 查询条件映射；Redis 通常使用 resource 指定 key，默认 None。
        :param options: 传给当前后端的操作选项；Redis 与 MongoDB 支持的选项不同，见数据库使用指南。
        """

        return self._call_nosql("delete_many", resource, selector, **options)

    def delete(self, resource: Any, selector: Any = None, **options: Any) -> Any:
        """根据输入形态与 ``many`` 选项自适应执行删除。

        :param resource: Redis 的 key 或 MongoDB 的集合名；批量接口也接受后端支持的 key 序列或映射。
        :param selector: MongoDB 查询条件映射；Redis 通常使用 resource 指定 key，默认 None。
        :param options: 传给当前后端的操作选项；Redis 与 MongoDB 支持的选项不同，见数据库使用指南。
        """

        return self._call_nosql("delete", resource, selector, **options)

    def exists(self, resource: Any, selector: Any = None, **options: Any) -> bool:
        """判断 Redis key 或 MongoDB 匹配文档是否存在。

        :param resource: Redis 的 key 或 MongoDB 的集合名；批量接口也接受后端支持的 key 序列或映射。
        :param selector: MongoDB 查询条件映射；Redis 通常使用 resource 指定 key，默认 None。
        :param options: 传给当前后端的操作选项；Redis 与 MongoDB 支持的选项不同，见数据库使用指南。
        """

        return bool(self._call_nosql("exists", resource, selector, **options))

    @staticmethod
    def _validate_stream_options(
        chunksize: int,
        progress: bool,
        retain: bool,
        total_rows: Optional[int],
        result: str,
        count_total: bool,
        count_sql: Optional[str],
    ) -> None:
        if isinstance(chunksize, bool) or not isinstance(chunksize, int) or chunksize <= 0:
            raise ValidationError("chunksize 必须是正整数")
        if not isinstance(progress, bool):
            raise ValidationError("progress 必须是布尔值")
        if not isinstance(retain, bool):
            raise ValidationError("retain 必须是布尔值")
        if total_rows is not None:
            if isinstance(total_rows, bool) or not isinstance(total_rows, int) or total_rows < 0:
                raise ValidationError("total_rows 必须是非负整数或 None")
        if not isinstance(count_total, bool):
            raise ValidationError("count_total 必须是布尔值")
        if count_sql is not None and (not isinstance(count_sql, str) or not count_sql.strip()):
            raise ValidationError("count_sql 必须是非空字符串或 None")
        if not progress and (count_total or count_sql is not None):
            raise ValidationError("count_total 或 count_sql 仅能在 progress=True 时使用")
        if total_rows is not None and (count_total or count_sql is not None):
            raise ValidationError("total_rows 不能与 count_total 或 count_sql 同时使用")
        validate_result_type(result)

    def stream_query(
        self,
        sql: str,
        params: Any = None,
        *,
        chunksize: int = 50_000,
        progress: bool = False,
        retain: bool = True,
        count_total: bool = False,
        count_sql: Optional[str] = None,
        total_rows: Optional[int] = None,
        columns: Optional[Sequence[str]] = None,
        json_fields: Optional[Mapping[str, Mapping[str, Any]]] = None,
        result: str = "dataframe",
    ) -> QueryStream:
        """打开可中断的分块查询流。

        当 ``json_fields`` 不为空时，适配器把 JSON 路径提取下推到数据库，只传输
        ``columns`` 和指定的 JSON 子字段，不返回原始大 JSON。JSON 字段定义格式为
        ``{源字段: {输出字段: 路径或(路径, 默认值)}}`` 。

        :param sql: 原始查询 SQL。JSON 投影会把该查询包装为子查询。
        :type sql: str
        :param params: 原始 SQL 的绑定参数，默认为 ``None`` 。
        :type params: Any
        :param chunksize: 每次向 DB-API 流式游标请求的最大行数，默认 50000。
        :type chunksize: int
        :param progress: 是否显示读取进度，默认 ``False`` 。未知总数时显示累计行数、速度和耗时。
        :type progress: bool
        :param retain: 是否保留已经产生的分块，默认 ``True`` 。设为 ``False`` 后不能合并历史数据。
        :type retain: bool
        :param count_total: 是否为进度条自动执行 ``COUNT(1)`` ，默认 ``False`` 。
        :type count_total: bool
        :param count_sql: 默认值为 ``None`` 。为进度条显式指定的统计 SQL；提供后会执行该 SQL
        :type count_sql: Optional[str]
        :param total_rows: 默认值为 ``None`` 。已知总行数；提供后不执行统计 SQL
        :type total_rows: Optional[int]
        :param columns: 默认值为 ``None`` 。JSON 投影时原样保留的普通输出字段；不能包含 JSON 源字段
        :type columns: Optional[Sequence[str]]
        :param json_fields: JSON 源字段、输出字段、JSONPath 和可选默认值的嵌套映射。
        :type json_fields: Optional[Mapping[str, Mapping[str, Any]]]
        :param result: 默认值为 ``'dataframe'`` 。每个分块的结果类型，支持 ``dataframe`` 、 ``records`` 和 ``rows``
        :type result: str
        :return: 可迭代、可主动停止并可合并已读数据的查询流。
        :rtype: QueryStream
        :raises ValidationError: 分块、进度、结果类型或 JSON 投影参数无效。
        :raises DatabaseCapabilityError: 当前适配器不支持 JSON 字段投影。
        :raises DatabaseQueryError: 统计查询或打开流式查询失败。

        **参考样例**

        >>> stream = db.stream_query(
        ...     "SELECT id, huge_json FROM user_profile",
        ...     columns=["id"],
        ...     json_fields={
        ...         "huge_json": {
        ...             "city": ("$.address.city", "未知"),
        ...             "customer_id": "$.customer.id",
        ...         }
        ...     },
        ...     result="records",
        ... )
        >>> for records in stream:
        ...     consume(records)
        """

        self._ensure_open()
        self._validate_stream_options(
            chunksize,
            progress,
            retain,
            total_rows,
            result,
            count_total,
            count_sql,
        )
        projection = normalize_json_projection(columns, json_fields)

        resolved_total = total_rows
        if progress and resolved_total is None and (count_total or count_sql is not None):
            resolved_count_sql = count_sql or self.adapter.build_count_sql(sql)
            resolved_total = self.adapter.count_rows(resolved_count_sql, params=params)

        projected_sql = (
            self.adapter.build_json_projection_sql(
                sql,
                columns=columns,
                json_fields=json_fields,
            )
            if projection is not None
            else sql
        )
        resource = self.adapter.open_stream(projected_sql, params=params)
        return QueryStream(
            resource,
            chunksize=chunksize,
            retain=retain,
            total_rows=resolved_total,
            progress=progress,
            result=result,
            defaults=projection.defaults if projection is not None else None,
            sql=projected_sql,
            params=params,
        )

    def read_query(
        self,
        sql: str,
        params: Any = None,
        *,
        chunksize: int = 50_000,
        progress: bool = False,
        count_total: bool = False,
        count_sql: Optional[str] = None,
        total_rows: Optional[int] = None,
        columns: Optional[Sequence[str]] = None,
        json_fields: Optional[Mapping[str, Mapping[str, Any]]] = None,
        result: str = "dataframe",
    ) -> Any:
        """消费完整查询流，并在中断后直接返回已经读取的数据。

        参数语义与  :meth:`stream_query`  一致，但本方法自动消费所有分块。发生
        ``KeyboardInterrupt`` 时会关闭底层资源，并按照 ``result`` 返回当前已合并数据。

        :param sql: 原始查询 SQL。
        :type sql: str
        :param params: 原始 SQL 的绑定参数，默认为 ``None`` 。
        :type params: Any
        :param chunksize: 每次请求的最大行数，默认 50000。
        :type chunksize: int
        :param progress: 是否显示进度，默认 ``False`` 。
        :type progress: bool
        :param count_total: 是否自动执行 ``COUNT(1)`` 获取进度条总数，默认 ``False`` 。
        :type count_total: bool
        :param count_sql: 默认值为 ``None`` 。为进度条显式指定的统计 SQL
        :type count_sql: Optional[str]
        :param total_rows: 默认值为 ``None`` 。已知总行数
        :type total_rows: Optional[int]
        :param columns: 默认值为 ``None`` 。JSON 投影时原样保留的普通输出字段；不能包含 JSON 源字段
        :type columns: Optional[Sequence[str]]
        :param json_fields: 默认值为 ``None`` 。JSON 子字段投影映射
        :type json_fields: Optional[Mapping[str, Mapping[str, Any]]]
        :param result: 默认值为 ``'dataframe'`` 。返回类型，支持 ``dataframe`` 、 ``records`` 和 ``rows``
        :type result: str
        :return: 完整数据或中断前已读取的部分数据。
        :raises ValidationError: 查询或投影参数无效。
        :raises DatabaseQueryError: 流式查询失败。

        **参考样例**

        >>> frame = db.read_query("SELECT * FROM events", progress=True)
        >>> rows = db.read_query("SELECT id FROM events", result="rows")
        """

        stream = self.stream_query(
            sql,
            params=params,
            chunksize=chunksize,
            progress=progress,
            count_total=count_total,
            retain=True,
            count_sql=count_sql,
            total_rows=total_rows,
            columns=columns,
            json_fields=json_fields,
            result=result,
        )
        try:
            for _ in stream:
                pass
        except KeyboardInterrupt:
            stream.stop("KeyboardInterrupt")
        finally:
            if stream.state.value == "running":
                stream.close()
        return stream.to_result()

    def export_schema(
        self,
        targets: Optional[Sequence[str]] = None,
        *,
        output: Optional[Any] = None,
        excel_params: Optional[Mapping[str, Any]] = None,
    ) -> Any:
        """读取数据库表结构并生成中文字段元数据宽表。

        :param targets: 可选数据库或表目标，例如 ``risk`` 、 ``risk.events`` ；默认扫描适配器可见范围。
        :type targets: Optional[Sequence[str]]
        :param output: 默认值为 ``None`` 。可选 ``.xlsx`` 输出路径。提供时通过 ``dataframe2excel`` 导出
        :type output: Optional[Any]
        :param excel_params: 默认值为 ``None`` 。传递给 ``dataframe2excel`` 的附加参数
        :type excel_params: Optional[Mapping[str, Any]]
        :return: 中文列名的表和字段信息 DataFrame；数据库原始元数据值保持不变。
        :rtype: pandas.DataFrame
        :raises ValidationError: 目标、输出扩展名或 Excel 参数无效。
        :raises DatabaseMetadataError: 元数据读取、目标匹配或 Excel 导出失败。
        """

        self._ensure_open()
        parsed_targets = parse_targets(targets)

        output_path = None
        if output is not None:
            output_path = Path(output)
            if output_path.suffix.lower() != ".xlsx":
                raise ValidationError("数据库表结构导出仅支持 .xlsx 文件")
        if excel_params is not None and not isinstance(excel_params, Mapping):
            raise ValidationError("excel_params 必须是映射或 None")

        try:
            inspection = self.adapter.inspect_schema(parsed_targets)
        except DatabaseMetadataError:
            raise
        except Exception as exc:
            raise DatabaseMetadataError("读取数据库表结构失败") from exc
        if not isinstance(inspection, MetadataInspection):
            raise DatabaseMetadataError("数据库适配器 inspect_schema() 必须返回 MetadataInspection")

        inspection = MetadataInspection(
            rows=list(inspection.rows),
            errors=list(inspection.errors),
        )
        if parsed_targets:
            missing_exact = []
            for target in parsed_targets:
                if len(target.parts) < 2:
                    continue
                expected = tuple(part.casefold() for part in target.parts)
                matched = False
                for row in inspection.rows:
                    candidate = tuple(
                        str(value).casefold()
                        for value in (
                            row.get("catalog"),
                            row.get("database"),
                            row.get("schema"),
                            row.get("table_name"),
                        )
                        if value not in (None, "")
                    )
                    if len(candidate) >= len(expected) and candidate[-len(expected) :] == expected:
                        matched = True
                        break
                if not matched:
                    missing_exact.append(target.raw)
            if missing_exact:
                raise DatabaseMetadataError(f"未找到精确指定的数据库表或无访问权限: {missing_exact}")

        frame = metadata_frame(inspection)
        if output_path is not None:
            from ..excel import dataframe2excel

            params = {
                "sheet_name": "表结构",
                "title": "数据库表结构",
                "index": False,
                "decimal": None,
                "auto_filter": True,
                "auto_width": True,
            }
            params.update(dict(excel_params or {}))
            try:
                dataframe2excel(frame, output_path, **params)
            except Exception as exc:
                raise DatabaseMetadataError(f"数据库表结构 Excel 导出失败: {output_path.name}") from exc
        return frame

    @staticmethod
    def _validate_dialect_options(
        dialect_options: Optional[Mapping[str, Any]],
    ) -> Mapping[str, Any]:
        if dialect_options is None:
            return {}
        if not isinstance(dialect_options, Mapping):
            raise ValidationError("dialect_options 必须是映射或 None")
        return dict(dialect_options)

    @staticmethod
    def _validate_key_columns(
        key_columns: Optional[Sequence[str]],
        data_columns: Sequence[Any],
    ) -> Optional[Sequence[str]]:
        if key_columns is None:
            return None
        if isinstance(key_columns, str):
            key_columns = [key_columns]
        normalized = tuple(key_columns)
        if not normalized or any(not isinstance(column, str) or not column for column in normalized):
            raise ValidationError("key_columns 必须是非空字段名序列")
        missing = [column for column in normalized if column not in data_columns]
        if missing:
            raise InputValidationError(f"写入数据缺少主键字段: {missing}")
        return normalized

    def create_table(
        self,
        data: pd.DataFrame,
        table_name: str,
        *,
        dialect_options: Optional[Mapping[str, Any]] = None,
    ) -> Any:
        """根据 DataFrame 字段和后端方言参数创建表。

        :param data: 用于推断字段结构的非空列 DataFrame。
        :type data: pd.DataFrame
        :param table_name: 表名或 ``数据库名.表名`` 等限定名。
        :type table_name: str
        :param dialect_options: 默认值为 ``None`` 。后端专有建表参数，例如键、引擎、分区、字段类型和注释
        :type dialect_options: Optional[Mapping[str, Any]]
        :return: 适配器返回的已执行 DDL 或原生结果。
        :raises InputValidationError: ``data`` 不是带字段的 DataFrame。
        :raises ValidationError: 表名或方言参数无效。
        :raises DatabaseQueryError: 建表 SQL 执行失败。
        """

        self._ensure_open()
        split_qualified_name(table_name)
        if not isinstance(data, pd.DataFrame) or len(data.columns) == 0:
            raise InputValidationError("create_table 的 data 必须是包含字段的 DataFrame")
        options = self._validate_dialect_options(dialect_options)
        return self.adapter.create_table(
            data,
            table_name,
            dialect_options=options,
        )

    @staticmethod
    def _add_optional_count(current: Optional[int], value: Optional[int]) -> Optional[int]:
        if current is None or value is None:
            return None
        return current + value

    def stream_write(
        self,
        data: Any,
        table_name: str,
        *,
        mode: str = "a",
        batch_size: int = 10_000,
        key_columns: Optional[Sequence[str]] = None,
        columns: Optional[Sequence[str]] = None,
        dialect_options: Optional[Mapping[str, Any]] = None,
    ) -> WriteResult:
        """把 DataFrame、DataFrame 分块或行记录迭代器流式写入目标表。

        ``mode`` 默认为 ``a`` 。目标表不存在时，四种模式都会根据首个有效分块和
        ``dialect_options`` 创建表；已有表继续执行各模式原有的追加、覆盖、清空或重建语义。

        :param data: DataFrame、DataFrame 分块、记录字典或位置行的可迭代对象。
        :type data: Any
        :param table_name: 目标表限定名。
        :type table_name: str
        :param mode: 默认值为 ``'a'`` 。写入模式。 ``a`` 追加且主键重复不覆盖； ``r`` 追加且主键重复覆盖
            ``o`` 保留表结构并清空重写； ``d`` 删除并按首批数据重建表后写入。

        :type mode: str
        :param batch_size: 每个写入批次的最大行数，默认 10000。
        :type batch_size: int
        :param key_columns: 默认值为 ``None`` 。 ``a`` 或 ``r`` 使用的显式键字段；未提供时由支持的适配器读取表元数据
        :type key_columns: Optional[Sequence[str]]
        :param columns: 默认值为 ``None`` 。位置行字段名，或用于校验 DataFrame/记录字段顺序
        :type columns: Optional[Sequence[str]]
        :param dialect_options: 默认值为 ``None`` 。传递给目标适配器的建表和写入选项
        :type dialect_options: Optional[Mapping[str, Any]]
        :return: 完成状态、接收/插入/更新/跳过行数及已提交批次数。
        :rtype: WriteResult
        :raises InputValidationError: 数据为空、批次字段不一致或缺少键字段。
        :raises ValidationError: 模式、批次大小、表名或方言参数无效。
        :raises DatabaseCapabilityError: 目标数据库或表不支持指定模式。
        :raises DatabaseWriteError: 准备、批次写入或收尾失败；异常的 ``result`` 保留部分统计。
        """

        self._ensure_open()
        if mode not in WRITE_MODES:
            raise ValidationError(f"mode 只支持 {sorted(WRITE_MODES)}，收到 {mode!r}")
        split_qualified_name(table_name)
        options = self._validate_dialect_options(dialect_options)
        batches = iter_write_batches(
            data,
            batch_size=batch_size,
            columns=columns,
        )
        try:
            first_batch = next(batches)
        except StopIteration as exc:
            raise InputValidationError("写入数据没有可用的有效数据行") from exc
        if len(first_batch) == 0 or len(first_batch.columns) == 0:
            raise InputValidationError("写入数据没有可用的有效数据行")

        resolved_keys = self._validate_key_columns(
            key_columns,
            first_batch.columns,
        )
        write_options = dict(options)
        if resolved_keys:
            write_options["key_columns"] = list(resolved_keys)
        result = WriteResult(
            mode=mode,
            completed=False,
            rows_inserted=0,
            rows_updated=0,
            rows_skipped=0,
        )
        try:
            target_exists = self.adapter.table_exists(table_name)
            if mode in {"a", "r"} and target_exists is True:
                resolved_keys = self.adapter.resolve_key_columns(
                    table_name,
                    resolved_keys,
                    first_batch,
                    dialect_options=write_options,
                )
                resolved_keys = self._validate_key_columns(
                    resolved_keys,
                    first_batch.columns,
                )
                if resolved_keys:
                    write_options["key_columns"] = list(resolved_keys)
            self.adapter.validate_write(
                table_name,
                mode,
                first_batch,
                key_columns=resolved_keys,
                dialect_options=write_options,
                table_exists=target_exists,
            )
            if mode != "d":
                self.adapter.ensure_table(
                    first_batch,
                    table_name,
                    dialect_options=write_options,
                    exists=target_exists,
                )
            if mode in {"a", "r"} and target_exists is not True:
                resolved_keys = self.adapter.resolve_key_columns(
                    table_name,
                    resolved_keys,
                    first_batch,
                    dialect_options=write_options,
                )
                resolved_keys = self._validate_key_columns(
                    resolved_keys,
                    first_batch.columns,
                )
                if resolved_keys:
                    write_options["key_columns"] = list(resolved_keys)
            self.adapter.prepare_write(
                table_name,
                mode,
                first_batch,
                key_columns=resolved_keys,
                dialect_options=write_options,
            )
        except (DatabaseCapabilityError, ValidationError, InputValidationError):
            raise
        except Exception as exc:
            result.failed_batch = 0
            raise DatabaseWriteError(
                f"写入目标表 {table_name!r} 的准备操作失败",
                result=result,
            ) from exc

        iterator = iter(chain((first_batch,), batches))
        batch_index = 0
        while True:
            batch_index += 1
            try:
                batch = next(iterator)
            except StopIteration:
                break
            except KeyboardInterrupt as exc:
                result.failed_batch = batch_index
                exc.result = result
                raise
            except Exception as exc:
                result.failed_batch = batch_index
                raise DatabaseWriteError(
                    f"读取或校验目标表 {table_name!r} 的第 {batch_index} 批输入失败",
                    result=result,
                ) from exc
            result.rows_received += len(batch)
            try:
                batch_result = self.adapter.write_batch(
                    table_name,
                    batch,
                    mode,
                    batch_index,
                    key_columns=resolved_keys,
                    dialect_options=write_options,
                )
            except KeyboardInterrupt as exc:
                result.failed_batch = batch_index
                exc.result = result
                raise
            except Exception as exc:
                result.failed_batch = batch_index
                raise DatabaseWriteError(
                    f"写入目标表 {table_name!r} 的第 {batch_index} 批数据失败",
                    result=result,
                ) from exc
            if batch_result is None:
                batch_result = BatchWriteResult()
            if not isinstance(batch_result, BatchWriteResult):
                result.failed_batch = batch_index
                raise DatabaseWriteError(
                    "数据库适配器 write_batch() 必须返回 BatchWriteResult",
                    result=result,
                )
            result.rows_inserted = self._add_optional_count(
                result.rows_inserted,
                batch_result.inserted,
            )
            result.rows_updated = self._add_optional_count(
                result.rows_updated,
                batch_result.updated,
            )
            result.rows_skipped = self._add_optional_count(
                result.rows_skipped,
                batch_result.skipped,
            )
            result.batches_committed += 1

        try:
            self.adapter.finish_write(
                table_name,
                mode,
                result,
                dialect_options=write_options,
            )
        except Exception as exc:
            result.failed_batch = result.batches_committed + 1
            raise DatabaseWriteError(
                f"完成目标表 {table_name!r} 的写入收尾失败",
                result=result,
            ) from exc
        result.completed = True
        return result

    def atomic_replace_table(
        self,
        data: Any,
        table_name: str,
        *,
        batch_size: int = 10_000,
        columns: Optional[Sequence[str]] = None,
        keep_backup: bool = True,
    ) -> WriteResult:
        """显式选择暂存完整写入后的一次原子整表替换，不改变stream_write。

        首版仅支持Oracle MySQL 8.0.13+/8.4中已存在的InnoDB基础表；拒绝
        入向/出向外键、触发器和无法证明完整元数据可见性的连接。适用于受控
        维护连接，不自动改变权限，也不建议为日常业务账号扩大权限。

        CREATE TABLE LIKE保留列属性/索引及MySQL支持复制的定义；CHECK约束名称
        由服务器重新生成，不保证元数据名称不变。拒绝DATA DIRECTORY/INDEX
        DIRECTORY表选项。暂存和备份均为同schema的随机托管名。
        分批数据仅提交到暂存表，最终在写锁内一次RENAME交换。构建期间对旧表
        的并发写入不会合并到新数据，调用方应安排维护窗口；默认保留旧表备份。
        MySQL原子DDL不是包含全部DML的外部事务。需要CREATE/INSERT/ALTER/DROP/
        LOCK TABLES及可验证的元数据可见性；暂不展开角色授权证明。
        专用会话启用严格sql_mode并禁用ALLOW_INVALID_DATES；每条单语句批量
        INSERT后核查警告，无警告才提交。每批不自动拆语句，超出服务器包大小
        时明确失败，调用方需减小batch_size。lock_wait_timeout固定为30秒/次
        元数据锁申请，并非整个操作总超时；不修改全局配置。

        rows_staged/batches_staged表示确认提交到暂存的数量；rows_inserted和
        rows_published只表示目标发布后行数。target_published为False/True/None，
        分别表示未发布/已确认发布/请求后结果未知，未知时禁止自动重试。
        batches_committed在此入口表示已确认目标发布次数（0或1），不是暂存批数。
        清理失败记录在details，不掩盖主异常；成功发布但清理失败仍返回已发布收据。

        :param data: DataFrame、记录迭代器或分块数据源，将全部写入暂存表后发布。
        :param table_name: 待替换目标表的限定名。
        :param batch_size: 写入暂存表时每批行数，必须为正整数。 默认 ``10000``。
        :param columns: 显式输入列名及顺序；None 时由数据推断。 默认 ``None``。
        :param keep_backup: 发布成功后是否保留旧目标的备份表。 默认 ``True``。
        :return: 记录暂存、发布和备份状态的 WriteResult；失败异常保留部分结果。
        """
        self._ensure_open()
        capabilities = getattr(self.adapter, "capabilities", None)
        if getattr(self.adapter, "database_type", None) != "mysql" or not getattr(capabilities, "atomic_replace", False):
            raise DatabaseCapabilityError("当前后端不支持经验证的暂存表原子替换；不会退回清空或删除重建")
        if not isinstance(keep_backup, bool):
            raise ValidationError("keep_backup 必须为布尔值")
        result = WriteResult(
            mode="o",
            completed=False,
            rows_inserted=0,
            rows_updated=0,
            rows_skipped=0,
            target_published=False,
            rows_published=0,
            phase="preparing",
        )
        session = None

        def update_receipt():
            if session is None:
                return
            result.target_published = session.target_published
            result.details.update(
                {
                    "publication_attempted": session.publish_attempted,
                    "staging_created": session.staging_created,
                    "staging_creation_unknown": session.staging_creation_unknown,
                    "staging_commit_unknown": session.staging_commit_unknown,
                    "cleanup_error_types": [type(error).__name__ for error in session.cleanup_errors],
                    "automatic_retry": False,
                }
            )
            if result.target_published is True:
                result.rows_inserted = result.rows_published = result.rows_staged
                result.batches_committed = 1
            elif result.target_published is None:
                result.rows_inserted = result.rows_published = None
                result.phase = "publication_unknown"
                result.consistency = "发布结果未知，需核查目标/暂存/备份；未重试，未删除不确定对象"

        try:
            batches = iter(iter_write_batches(data, batch_size=batch_size, columns=columns))
            try:
                first_batch = next(batches)
            except StopIteration as exc:
                raise InputValidationError("原子替换不接受空输入，以防意外清空目标表") from exc
            if len(first_batch) == 0 or len(first_batch.columns) == 0 or first_batch.columns.duplicated().any():
                raise InputValidationError("原子替换需要非空数据和唯一字段名")
            result.rows_received = len(first_batch)
            session = self.adapter.atomic_replace_session(table_name)
            session.keep_backup = keep_backup
            result.staging_table, result.backup_table = session.staging, session.backup
            with session:
                session.prepare()
                result.phase = "staging"
                for index, batch in enumerate(chain((first_batch,), batches), 1):
                    if index > 1:
                        result.rows_received += len(batch)
                    session.write_batch(batch)
                    result.rows_staged += len(batch)
                    result.batches_staged += 1
                result.phase = "publishing"
                session.publish(result.rows_received)
                result.completed = True
                result.phase = "published"
            update_receipt()
            if session.cleanup_errors:
                result.phase = "published_cleanup_warning"
                result.consistency = "目标已发布，但资源或备份清理未全部完成；不要重放数据"
            else:
                result.consistency = "全部数据确认写入暂存后，通过一次多表RENAME发布；旧表备份" + ("保留" if keep_backup else "已清理")
            return result
        except BaseException as exc:
            update_receipt()
            result.failed_batch = 0 if result.phase == "preparing" else result.batches_staged + 1
            result.completed = False
            cleanup_error = session.cleanup_errors[0] if session is not None and session.cleanup_errors else None
            if isinstance(exc, (KeyboardInterrupt, SystemExit, DatabaseCapabilityError, ValidationError, InputValidationError)):
                exc.result = result
                if cleanup_error is not None:
                    exc.cleanup_errors = tuple(session.cleanup_errors)
                raise
            raise database_error_from(
                DatabaseWriteError,
                f"原子替换失败（阶段={result.phase}）；请按发布收据核查，不要自动重试",
                cause=exc,
                result=result,
                sql=getattr(exc, "sql", None),
                params=getattr(exc, "params", None),
                cleanup_error=cleanup_error,
            )

    def close(self) -> None:
        """关闭连接池或原生客户端，再释放 SSH 隧道；重复调用不产生副作用。

        关闭后所有查询和写入方法都会抛出  :class:`~hscredit.exceptions.StateError` 。
        """

        if self._closed:
            return
        try:
            self.adapter.close()
        finally:
            try:
                if self._tunnel is not None:
                    self._tunnel.close()
            finally:
                self._closed = True

    def __enter__(self) -> "Database":
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> bool:
        del exc_type, exc_value, traceback
        self.close()
        return False

    def __repr__(self) -> str:
        return f"Database(database_type={self.database_type!r}, closed={self.closed})"


__all__ = ["Database"]
