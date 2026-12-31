"""数据库适配器注册表。

内置适配器以导入字符串保存，仅在创建对应连接时加载模块。
"""

import importlib
from typing import Dict, Iterable, Tuple, Type, Union

from ..exceptions import ValidationError
from .adapters.base import BaseDatabaseAdapter

AdapterEntry = Union[str, Type[BaseDatabaseAdapter]]

NOSQL_PORTS = {"mongodb": 27017, "redis": 6379, "elasticsearch": 9200, "neo4j": 7687, "nebula": 9669, "arangodb": 8529}

_BUILTIN_ADAPTERS: Dict[str, AdapterEntry] = {
    "mysql": "hscredit.database.adapters.mysql:MySQLAdapter",
    "hive": "hscredit.database.adapters.hive:HiveAdapter",
    "impala": "hscredit.database.adapters.impala:ImpalaAdapter",
    "oracle": "hscredit.database.adapters.oracle:OracleAdapter",
    "starrocks": "hscredit.database.adapters.starrocks:StarRocksAdapter",
    "clickhouse": "hscredit.database.adapters.clickhouse:ClickHouseAdapter",
    "maxcompute": "hscredit.database.adapters.maxcompute:MaxComputeAdapter",
    "redis": "hscredit.database.adapters.redis:RedisAdapter",
    "mongodb": "hscredit.database.adapters.mongodb:MongoDBAdapter",
    "elasticsearch": "hscredit.database.adapters.elasticsearch:ElasticsearchAdapter",
    "neo4j": "hscredit.database.adapters.graph:Neo4jAdapter",
    "nebula": "hscredit.database.adapters.graph:NebulaGraphAdapter",
    "arangodb": "hscredit.database.adapters.graph:ArangoDBAdapter",
}

_ADAPTERS: Dict[str, AdapterEntry] = dict(_BUILTIN_ADAPTERS)
_ALIASES: Dict[str, str] = {
    "mariadb": "mysql",
    "odps": "maxcompute",
    "max_computer": "maxcompute",
    "maxcomputer": "maxcompute",
    "mongo": "mongodb",
    "es": "elasticsearch",
    "nebulagraph": "nebula",
    "nebula_graph": "nebula",
    "arango": "arangodb",
}
_REGISTERED_ALIASES: Dict[str, Tuple[str, ...]] = {}


def _normalize_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValidationError("数据库类型必须是非空字符串")
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def canonical_adapter_name(name: str) -> str:
    """解析数据库类型或别名的规范名称。

    :param name: 数据库类型、内置别名或自定义别名，不区分大小写和连字符。
    :type name: str
    :return: 注册表使用的小写下划线名称。
    :rtype: str
    :raises ValidationError: ``name`` 不是非空字符串。
    """

    normalized = _normalize_name(name)
    return _ALIASES.get(normalized, normalized)


def register_adapter(
    name: str,
    adapter_class: Type[BaseDatabaseAdapter],
    *,
    aliases: Iterable[str] = (),
    replace: bool = False,
) -> None:
    """注册自定义数据库适配器及其别名。

    :param name: 新适配器的规范名称。
    :type name: str
    :param adapter_class:  :class:`BaseDatabaseAdapter`  的实现类。
    :type adapter_class: Type[BaseDatabaseAdapter]
    :param aliases: 默认值为 ``()`` 。可选别名集合
    :type aliases: Iterable[str]
    :param replace: 是否允许替换同名适配器和冲突别名，默认 ``False`` 。
    :type replace: bool
    :return: ``None`` 。
    :raises ValidationError: 名称、适配器类型或别名冲突无效。

    **参考样例**

    >>> register_adapter("custom_db", CustomDatabaseAdapter, aliases=["custom"])
    >>> Database("custom", host="127.0.0.1")
    """

    canonical = _normalize_name(name)
    if not isinstance(adapter_class, type) or not (issubclass(adapter_class, BaseDatabaseAdapter) or all(callable(getattr(adapter_class, method, None)) for method in ("query", "execute", "executemany", "close"))):
        raise ValidationError("adapter_class 必须是实现 query、execute、executemany、close 的适配器类")
    if canonical in _ADAPTERS and not replace:
        raise ValidationError(f"数据库适配器 {canonical!r} 已经注册")
    if canonical in _ALIASES and not replace:
        raise ValidationError(f"数据库名称 {canonical!r} 已经注册为别名")

    normalized_aliases = tuple(_normalize_name(alias) for alias in aliases)
    if len(set(normalized_aliases)) != len(normalized_aliases) or canonical in normalized_aliases:
        raise ValidationError("数据库别名不能重复或与自身规范名称相同")
    for alias in normalized_aliases:
        if alias in _ADAPTERS:
            raise ValidationError(f"别名 {alias!r} 与已注册规范名称冲突，请按规范名称替换适配器")
        owner = _ALIASES.get(alias)
        if owner is not None and owner != canonical and not replace:
            raise ValidationError(f"数据库适配器别名 {alias!r} 已经注册给 {owner!r}")

    if replace:
        _ALIASES.pop(canonical, None)
        for alias in _REGISTERED_ALIASES.get(canonical, ()):
            if _ALIASES.get(alias) == canonical:
                _ALIASES.pop(alias, None)

    _ADAPTERS[canonical] = adapter_class
    _REGISTERED_ALIASES[canonical] = normalized_aliases
    for alias in normalized_aliases:
        _ALIASES[alias] = canonical


def _load_entry(canonical: str, entry: AdapterEntry) -> Type[BaseDatabaseAdapter]:
    if isinstance(entry, type):
        return entry
    module_name, separator, class_name = entry.partition(":")
    if not separator:
        raise ValidationError(f"数据库适配器导入路径无效: {entry!r}")
    module = importlib.import_module(module_name)
    adapter_class = getattr(module, class_name)
    if not isinstance(adapter_class, type):
        raise ValidationError(f"数据库适配器 {canonical!r} 不是类")
    _ADAPTERS[canonical] = adapter_class
    return adapter_class


def get_adapter_class(name: str) -> Type[BaseDatabaseAdapter]:
    """按数据库类型或别名获取适配器类。

    内置适配器在第一次获取时才导入，从而保持所有数据库驱动均为可选依赖。

    :param name: 数据库类型或别名。
    :type name: str
    :return: 已加载的适配器类。
    :raises ValidationError: 数据库类型未注册或导入入口无效。
    """

    canonical = canonical_adapter_name(name)
    entry = _ADAPTERS.get(canonical)
    if entry is None:
        available = ", ".join(available_adapters())
        raise ValidationError(f"不支持数据库类型 {name!r}，支持的数据库类型: {available}")
    return _load_entry(canonical, entry)


def available_adapters() -> Tuple[str, ...]:
    """返回当前已注册的规范数据库类型。

    :return: 按名称排序且不包含别名的数据库类型元组。
    :rtype: tuple[str, ...]
    """

    return tuple(sorted(_ADAPTERS))


__all__ = [
    "register_adapter",
    "get_adapter_class",
    "available_adapters",
    "canonical_adapter_name",
]
