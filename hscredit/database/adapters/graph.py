"""将只读 Cypher、nGQL 和 AQL 查询统一转换为记录或表格。"""

import re
from collections.abc import Mapping
from contextlib import closing
from ipaddress import IPv6Address
from itertools import islice

import pandas as pd

from ...exceptions import DependencyError, ValidationError
from ..exceptions import DatabaseCapabilityError, DatabaseConnectionError, DatabaseQueryError, database_error_from
from ..graph_query import validate_graph_query
from ..registry import NOSQL_PORTS
from ..types import DatabaseCapabilities, PoolOptions, validate_result_type
from .base import BaseDatabaseAdapter


class _GraphAdapter(BaseDatabaseAdapter):
    """图数据库公共入口。驱动和连接在选择对应数据库时才加载。"""

    is_nosql = True
    capabilities = DatabaseCapabilities(transactions=False, streaming_read=False, metadata_export=False, write_modes=frozenset())
    probe = "RETURN 1 AS ok"

    def __init__(self, *, connect_kwargs, pool_options, adapter_options=None):
        super().__init__(connect_kwargs=connect_kwargs, pool_options=pool_options, adapter_options=adapter_options)
        if pool_options != PoolOptions():
            raise ValidationError("图数据库使用驱动原生连接池，不支持 DBUtils 连接池配置")
        self.client = None
        try:
            self._open(**self.connect_kwargs)
        except BaseException as exc:
            self.close()
            if isinstance(exc, ImportError):
                raise DependencyError(f"缺少图数据库驱动，请安装 hscredit[db-{self.database_type}]") from exc
            raise

    def _open(self, *, host="localhost", port=None, database="", username="", password="", secure=False):
        port = NOSQL_PORTS[self.database_type] if port is None else port
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValidationError("请填写正确的数据库端口")
        if not isinstance(secure, bool):
            raise ValidationError("secure 必须是布尔值")
        if not isinstance(host, str) or not host:
            raise ValidationError("主机地址请填写主机名或 IP，不含协议、端口和路径")
        if ":" in host:
            try:
                host = f"[{IPv6Address(host.removeprefix('[').removesuffix(']'))}]"
            except ValueError:
                raise ValidationError("请填写单个数据库主机地址，端口请单独填写") from None
        elif not re.fullmatch(r"[\w.-]+", host):
            raise ValidationError("主机地址请填写主机名或 IP，不含协议、端口和路径")
        self.database = database
        self.username = username
        self.password = password
        self._connect(host, port, secure)

    @staticmethod
    def _validate_limit(limit):
        if type(limit) is not int or limit < 0:
            raise ValidationError("图查询 limit 必须是非负整数")

    def read_many(self, query, selector=None, *, limit=0):
        """执行一条原生图查询，selector 作为驱动绑定参数，limit 为 0 时读取全部结果。"""
        self.ensure_open()
        query = validate_graph_query(self.database_type, query)
        if selector is not None and (not isinstance(selector, Mapping) or not all(isinstance(key, str) for key in selector)):
            raise ValidationError("图查询参数必须是键为字符串的映射")
        self._validate_limit(limit)
        params = dict(selector or {})
        try:
            with closing(self._records(query, params)) as rows:
                return list(islice(rows, limit or None))
        except (DatabaseQueryError, ValidationError):
            raise
        except Exception as exc:
            raise database_error_from(DatabaseQueryError, f"读取 {self.database_type} 图查询结果失败", cause=exc, params=params)

    def read_one(self, query, selector=None):
        rows = self.read_many(query, selector, limit=1)
        return rows[0] if rows else None

    def read(self, query, selector=None, *, many=None, limit=0):
        if many is not None and not isinstance(many, bool):
            raise ValidationError("图查询 many 必须是布尔值或 None")
        self._validate_limit(limit)
        if many is False or (many is None and limit == 1):
            return self.read_one(query, selector)
        return self.read_many(query, selector, limit=limit)

    def query(self, sql, params=None, result="dataframe"):
        """统一返回 DataFrame、记录列表或按字段首次出现顺序对齐的元组列表。"""
        validate_result_type(result)
        records = self.read_many(sql, params)
        if result == "records":
            return records
        if result == "rows":
            columns = dict.fromkeys(key for row in records for key in row)
            return [tuple(row.get(key) for key in columns) for row in records]
        return pd.DataFrame.from_records(records)

    def ping(self):
        """在当前数据库或图空间内执行探测查询。"""
        return self.query(self.probe, result="rows") == [(1,)]

    def execute(self, sql, params=None):
        raise DatabaseCapabilityError("图数据库仅支持只读查询，请使用 read_many 或 query")

    executemany = execute
    open_stream = execute
    count_rows = execute

    def close(self):
        if not self.closed:
            try:
                if self.client is not None:
                    self.client.close()
            finally:
                super().close()


class Neo4jAdapter(_GraphAdapter):
    """通过 Bolt 读取 Neo4j。

    **参数**

    :param connect_kwargs: host、port、username、password、database 和 secure，默认使用账号的默认库。

    **属性**

    client
        Neo4j 原生驱动。

    **参考样例**

    >>> with Database("neo4j", host="localhost", username="reader", password=password) as db:
    ...     rows = db.read_many("MATCH (n) WHERE n.score > $min_score RETURN n.score AS score", {"min_score": 600})
    """

    database_type = "neo4j"

    def _connect(self, host, port, secure):
        from neo4j import GraphDatabase

        scheme = "bolt+s" if secure else "bolt"
        auth = (self.username, self.password) if self.username or self.password else None
        self.client = GraphDatabase.driver(f"{scheme}://{host}:{port}", auth=auth, connection_timeout=15)

    def _records(self, query, params):
        from neo4j import READ_ACCESS
        from neo4j.graph import Node, Path, Relationship

        def convert(value):
            # Record.data() 会丢弃节点标识、标签和边属性，保留这些字段以便后续关联。
            if isinstance(value, Node):
                return {"element_id": value.element_id, "labels": sorted(value.labels), "properties": dict(value)}
            if isinstance(value, Relationship):
                return {
                    "element_id": value.element_id,
                    "type": value.type,
                    "start": value.start_node.element_id if value.start_node is not None else None,
                    "end": value.end_node.element_id if value.end_node is not None else None,
                    "properties": dict(value),
                }
            if isinstance(value, Path):
                return {"nodes": convert(list(value.nodes)), "relationships": convert(list(value.relationships))}
            if isinstance(value, list):
                return [convert(item) for item in value]
            if isinstance(value, Mapping):
                return {key: convert(item) for key, item in value.items()}
            return value

        with self.client.session(database=self.database or None, default_access_mode=READ_ACCESS) as session:
            # 显式事务 close() 总是回滚，即使完整读完也不提交。
            with closing(session.begin_transaction()) as transaction:
                result = transaction.run(query, parameters=params)
                for record in result:
                    yield {key: convert(value) for key, value in record.items()}


class NebulaGraphAdapter(_GraphAdapter):
    """通过 graphd 读取 NebulaGraph 3.x。

    **参数**

    :param connect_kwargs: host、port、username、password 和必填的图空间 database。

    **属性**

    client
        NebulaGraph 连接池。

    **参考样例**

    >>> with Database("nebula", host="localhost", database="risk", username="reader", password=password) as db:
    ...     rows = db.read_many("MATCH (c:customer) RETURN id(c) AS customer_id LIMIT 10")
    """

    database_type = "nebula"
    probe = "YIELD 1 AS ok"

    def _connect(self, host, port, secure):
        if not self.database or not re.fullmatch(r"[\w-]+", self.database):
            raise ValidationError("请填写 NebulaGraph 图空间名，仅支持字母、数字、下划线和连字符")
        if secure:
            raise ValidationError("NebulaGraph 暂不支持直接启用 TLS")

        from nebula3.Config import Config
        from nebula3.gclient.net import ConnectionPool

        config = Config()
        config.timeout = 30000
        self.client = ConnectionPool()
        if not self.client.init([(host, port)], config):
            raise DatabaseConnectionError("无法初始化 NebulaGraph 连接池")

    def _records(self, query, params):
        with self.client.session_context(self.username, self.password) as session:
            # execute_py 将 Python 参数转换为 Thrift 值，并对失败响应抛出异常。
            session.execute_py(f"USE `{self.database}`")
            result = session.execute_py(query, params)
            columns = result.keys()
            if len(set(columns)) != len(columns):
                raise ValidationError("图查询结果存在重复字段名，请指定不同的别名")
            for index in range(result.row_size()):
                yield {key: value.cast_primitive() for key, value in zip(columns, result.row_values(index))}


class ArangoDBAdapter(_GraphAdapter):
    """通过 HTTP(S) 读取 ArangoDB AQL 结果。

    **参数**

    :param connect_kwargs: host、port、username、password、database 和 secure，默认使用 _system 库。

    **属性**

    client
        ArangoDB 原生客户端。

    **参考样例**

    >>> with Database("arangodb", host="localhost", database="risk", username="reader", password=password) as db:
    ...     rows = db.read_many("FOR c IN customers FILTER c.score > @score RETURN c", {"score": 600})
    """

    database_type = "arangodb"
    probe = "RETURN 1"

    def _connect(self, host, port, secure):
        from arango import ArangoClient

        scheme = "https" if secure else "http"
        self.client = ArangoClient(hosts=f"{scheme}://{host}:{port}")
        self.db = self.client.db(self.database or "_system", username=self.username, password=self.password)

    def _records(self, query, params):
        aql = self.db.aql
        plan = aql.explain(query, bind_vars=params)
        if plan.get("isModificationQuery") or any(item["type"] != "read" for item in plan["collections"]):
            raise ValidationError("ArangoDB 查询计划包含非只读操作")
        with aql.execute(query, bind_vars=params) as cursor:
            for item in cursor:
                yield item if isinstance(item, Mapping) else {"值": item}
