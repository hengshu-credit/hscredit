"""使用 Elasticsearch 原生客户端检索文档，并通过时间点快照分页读取。"""

from collections.abc import Mapping

from ...exceptions import DependencyError, ValidationError
from ..exceptions import DatabaseCapabilityError, DatabaseConnectionError, DatabaseQueryError, database_error_from
from ..types import DatabaseCapabilities, PoolOptions
from .base import BaseDatabaseAdapter


class ElasticsearchAdapter(BaseDatabaseAdapter):
    """Elasticsearch 8.17+ 的只读文档适配器。

    **参数**

    :param connect_kwargs: 原生客户端连接参数，支持 hosts、api_key、basic_auth 和 ca_certs。
        单节点可用 host、port（默认 9200）和 secure（启用 HTTPS）代替 hosts。
    :param pool_options: 使用原生连接池，节点连接数由连接参数 connections_per_node 指定。

    **属性**

    client
        当前连接持有的 Elasticsearch 客户端。

    **参考样例**

    >>> with Database("es", hosts="http://localhost:9200") as db:
    ...     rows = db.read_many("logs-*", {"term": {"trace_id": "demo"}}, limit=100)
    """

    database_type = "elasticsearch"
    is_nosql = True
    capabilities = DatabaseCapabilities(transactions=False, streaming_read=False, metadata_export=False, write_modes=frozenset())

    def __init__(self, *, connect_kwargs, pool_options, adapter_options=None):
        super().__init__(connect_kwargs=connect_kwargs, pool_options=pool_options, adapter_options=adapter_options)
        if pool_options != PoolOptions():
            raise ValidationError("Elasticsearch 使用原生连接池，请通过 connections_per_node 配置节点连接数")
        try:
            from elasticsearch import Elasticsearch
        except ImportError as exc:
            raise DependencyError("缺少 Elasticsearch 可选依赖，请安装 hscredit[db-elasticsearch]") from exc
        options = dict(self.connect_kwargs)
        if "host" in options:
            if "hosts" in options or "cloud_id" in options:
                raise ValidationError("Elasticsearch 单节点 host 不能与 hosts 或 cloud_id 同时使用")
            host = options.pop("host")
            port = options.pop("port", 9200)
            secure = options.pop("secure", False)
            if not isinstance(host, str) or not host.strip() or type(port) is not int or not 1 <= port <= 65535:
                raise ValidationError("请填写 Elasticsearch 主机名和有效 TCP 端口")
            if not isinstance(secure, bool):
                raise ValidationError("Elasticsearch secure 必须是布尔值")
            options["hosts"] = [{"scheme": "https" if secure else "http", "host": host.strip(), "port": port}]
        self.client = Elasticsearch(**options)

    def ping(self) -> bool:
        """执行 HEAD 请求探测连接，无需访问具体索引。"""
        self.ensure_open()
        try:
            success = self.client.ping()
        except Exception as exc:
            raise database_error_from(DatabaseConnectionError, "Elasticsearch 连接探测失败", cause=exc, params=self.connect_kwargs)
        if not success:
            raise DatabaseConnectionError("Elasticsearch 连接探测失败，请检查地址和认证信息")
        return True

    def read(self, index, selector=None, *, many=None, limit=0, **options):
        if many is not None and not isinstance(many, bool):
            raise ValidationError("Elasticsearch many 必须是布尔值或 None")
        self._validate_limit(limit)
        if many is False or (many is None and limit == 1):
            return self.read_one(index, selector, **options)
        return self.read_many(index, selector, limit=limit, **options)

    def read_one(self, index, selector=None, **options):
        rows = self.read_many(index, selector, limit=1, **options)
        return rows[0] if rows else None

    @staticmethod
    def _validate_limit(limit):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValidationError("Elasticsearch limit 必须是非负整数")

    @staticmethod
    def _hits(response):
        if response["timed_out"] or response["_shards"]["failed"]:
            raise DatabaseQueryError("Elasticsearch 查询超时或分片失败，结果不完整")
        return response["hits"]["hits"]

    def read_many(self, index, selector=None, *, projection=None, sort=None, limit=0, page_size=1000):
        """返回匹配文档的 _source 列表。limit 为 0 时读取全部匹配文档。"""
        self.ensure_open()
        if not isinstance(index, str) or not index.strip():
            raise ValidationError("Elasticsearch 索引名或索引模式必须是非空字符串")
        if selector is not None and not isinstance(selector, Mapping):
            raise ValidationError("Elasticsearch selector 必须是 Query DSL 查询条件映射")
        self._validate_limit(limit)
        if isinstance(page_size, bool) or not isinstance(page_size, int) or not 1 <= page_size <= 10000:
            raise ValidationError("Elasticsearch page_size 必须是 1 到 10000 的整数")

        search = dict(query=selector, source=projection, sort=sort, track_total_hits=False, allow_partial_search_results=False)
        try:
            if 0 < limit <= page_size:
                response = self.client.search(index=index, size=limit, **search)
                return [hit["_source"] for hit in self._hits(response)]
            return self._read_pages(index, search, limit, page_size)
        except DatabaseQueryError:
            raise
        except Exception as exc:
            raise database_error_from(DatabaseQueryError, f"读取 Elasticsearch 索引 {index!r} 失败", cause=exc, params=selector)

    def _read_pages(self, index, search, limit, page_size):
        keep_alive = "1m"
        if not search["sort"]:
            search["sort"] = ["_score", "_shard_doc"]
        snapshot = self.client.open_point_in_time(index=index, keep_alive=keep_alive, allow_partial_search_results=False)
        pit_id = snapshot["id"]
        rows = []
        after = None
        try:
            while not limit or len(rows) < limit:
                size = min(page_size, limit - len(rows)) if limit else page_size
                response = self.client.search(pit={"id": pit_id, "keep_alive": keep_alive}, search_after=after, size=size, **search)
                pit_id = response.get("pit_id", pit_id)
                hits = self._hits(response)
                rows.extend(hit["_source"] for hit in hits)
                if len(hits) < size or len(rows) == limit:
                    break
                after = hits[-1]["sort"]
        except BaseException as exc:
            try:
                self.client.close_point_in_time(id=pit_id)
            except Exception as cleanup_error:
                if isinstance(exc, Exception):
                    raise database_error_from(
                        DatabaseQueryError,
                        f"读取 Elasticsearch 索引 {index!r} 失败",
                        cause=exc,
                        params=search["query"],
                        cleanup_error=cleanup_error,
                    )
            raise
        self.client.close_point_in_time(id=pit_id)
        return rows

    def query(self, sql, params=None, result="dataframe"):
        raise DatabaseCapabilityError("Elasticsearch 读取请使用 read、read_one 或 read_many 并传入 Query DSL")

    def close(self):
        if not self.closed:
            try:
                self.client.close()
            finally:
                super().close()
