"""数据库导入的 NoSQL 查询格式、连接选项和表格转换。"""

import json
import re
from base64 import b64encode
from datetime import date, datetime
from ipaddress import IPv6Address

import pandas as pd

from hscredit.database.graph_query import validate_graph_query
from hscredit.database.registry import NOSQL_PORTS

_FIELDS = {
    "mongodb": {"collection", "filter", "projection", "sort", "skip", "limit"},
    "elasticsearch": {"index", "query", "_source", "sort", "limit"},
    "redis": {"keys", "decode_json"},
}


def connection_options(request):
    """只接受单个主机，禁止通过 URI 覆盖连接表单中的认证、TLS 或转发参数。"""
    engine = request.db_type
    host = request.address.strip()
    if ":" in host:
        try:
            host = str(IPv6Address(host.removeprefix("[").removesuffix("]")))
        except ValueError:
            raise ValueError("主机地址请填写单个主机名或 IP，端口请单独填写") from None
    elif not re.fullmatch(r"[\w.-]+", host):
        raise ValueError("主机地址请填写单个主机名或 IP，不能包含协议或路径")
    if request.tunnel and request.secure:
        raise ValueError("NoSQL 经 SSH 转发时不能核对远端 TLS 主机名，请选择 TLS 直连或 SSH 隧道")
    options = {"host": host, "port": request.port or NOSQL_PORTS[engine]}
    database = request.database.strip()
    username, password = request.username, request.password.get_secret_value()
    if engine == "elasticsearch":
        if username or password:
            if not username:
                raise ValueError("使用 Elasticsearch 密码认证时请填写用户名")
            options["basic_auth"] = (username, password)
        return dict(options, secure=request.secure, request_timeout=30, max_retries=0)

    if username:
        options["username"] = username
    if password:
        options["password"] = password
    if engine == "redis":
        if database and not re.fullmatch(r"[0-9]{1,10}", database):
            raise ValueError("Redis 数据库编号须为非负整数")
        return dict(options, db=int(database or 0), ssl=request.secure, socket_connect_timeout=10, socket_timeout=30)
    if engine == "mongodb":
        if not database:
            raise ValueError("请填写 MongoDB 数据库名")
        if request.auth_source.strip():
            options["authSource"] = request.auth_source.strip()
        if request.tunnel:
            options["directConnection"] = True
        return dict(options, database=database, tls=request.secure, serverSelectionTimeoutMS=10000, connectTimeoutMS=10000)
    if engine == "nebula":
        if not re.fullmatch(r"[\w-]+", database):
            raise ValueError("请填写 NebulaGraph 图空间名，仅支持字母、数字、下划线和连字符")
        if request.secure:
            raise ValueError("NebulaGraph 暂不支持 TLS 直连")
    return dict(options, database=database, secure=request.secure)


def _unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("JSON 字段名重复")
    return result


def _check_conditions(value, forbidden):
    if isinstance(value, dict):
        if value.keys() & forbidden:
            raise ValueError("导入不支持脚本或写入操作")
        for item in value.values():
            _check_conditions(item, forbidden)
    elif isinstance(value, list):
        for item in value:
            _check_conditions(item, forbidden)


def _field_list(value):
    return isinstance(value, list) and all(isinstance(field, str) and field for field in value)


def parse_query(engine, text, limits):
    """连接前校验所有查询。只转交已知的读取选项，不允许传入任意驱动参数。"""
    if not text.strip():
        raise ValueError("请填写 NoSQL 查询")
    if engine not in _FIELDS:
        return validate_graph_query(engine, text)
    try:
        query = json.loads(text, object_pairs_hook=_unique_fields)
        if engine == "mongodb":
            _check_conditions(query, {"$where", "$function", "$accumulator", "$out", "$merge"})
        elif engine == "elasticsearch":
            _check_conditions(query, {"script", "_script", "script_score"})
    except (json.JSONDecodeError, RecursionError):
        raise ValueError("请检查 NoSQL 查询的 JSON 格式和嵌套深度") from None
    if not isinstance(query, dict) or query.keys() - _FIELDS[engine]:
        raise ValueError("查询必须是 JSON 对象，且仅包含以下字段：" + "、".join(sorted(_FIELDS[engine])))
    if engine == "redis":
        if not query.get("keys") or not _field_list(query["keys"]):
            raise ValueError("Redis keys 须为非空字符串列表")
        if not isinstance(query.get("decode_json", False), bool):
            raise ValueError("Redis decode_json 须为布尔值")
        if limits and len(query["keys"]) > limits[0]:
            raise ValueError(f"字典查询最多支持 {limits[0]} 个 Redis 键")
        return query

    mongo = engine == "mongodb"
    resource, selector, fields = ("collection", "filter", "projection") if mongo else ("index", "query", "_source")
    if not isinstance(query.get(resource), str) or not query[resource].strip():
        raise ValueError(f"请填写非空的 {resource}")
    if not isinstance(query.get(selector, {}), dict):
        raise ValueError(f"{selector} 须为 JSON 对象")
    if fields in query and not (_field_list(query[fields]) or (mongo and isinstance(query[fields], dict))):
        raise ValueError(f"{fields} 请填写字段名列表" + ("或投影对象" if mongo else ""))
    for name in ("skip", "limit"):
        if name in query and (type(query[name]) is not int or query[name] < 0):
            raise ValueError(f"{name} 须为非负整数")
    if "sort" in query:
        order = query["sort"]
        if not isinstance(order, list) or not order:
            raise ValueError("sort 须为非空数组")
        if mongo:
            for pair in order:
                if not isinstance(pair, list) or len(pair) != 2 or not isinstance(pair[0], str) or not pair[0] or type(pair[1]) is not int or pair[1] not in (-1, 1):
                    raise ValueError('MongoDB sort 请按 [["score", -1]] 格式填写，方向为 1 或 -1')
        elif any(not isinstance(item, (str, dict)) for item in order):
            raise ValueError("Elasticsearch sort 须为字段名或排序对象组成的数组")
    return query


def _redis_rows(database, query):
    keys = query["keys"]
    values = database.read_many(keys)
    if len(values) != len(keys):
        raise ValueError("Redis 查询结果不完整，请重新导入")
    rows = []
    for key, value in zip(keys, values):
        if not query.get("decode_json"):
            rows.append({"键": key, "值": value})
            continue
        try:
            item = {} if value is None else json.loads(value, object_pairs_hook=_unique_fields)
        except (ValueError, RecursionError):
            raise ValueError("Redis 值无法解析为 JSON 对象，请检查数据或关闭 decode_json") from None
        if not isinstance(item, dict) or "键" in item:
            raise ValueError("展开 Redis 值需要 JSON 对象，且不能与保留字段「键」同名")
        rows.append({"键": key, **item})
    return rows


def _scalar(value):
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            return "base64:" + b64encode(value).decode("ascii")
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))
    if value is None or isinstance(value, (bool, int, float, str, datetime, date)):
        return value
    # ObjectId、Decimal128 以及图驱动的专用时间等对象不能直接保存为 Parquet。
    return str(value)


def _table(rows):
    # 先按对象对齐稀疏文档。大整数编号和空值共存时，不能先转 float 再推断类型。
    frame = pd.DataFrame(rows, dtype=object)
    for name in frame:
        values = [_scalar(value) for value in frame[name]]
        kind = pd.api.types.infer_dtype(values, skipna=True)
        if kind == "integer":
            try:
                frame[name] = pd.array(values, dtype="Int64")
                continue
            except (OverflowError, TypeError, ValueError):
                kind = "mixed"
        if kind in {"mixed", "mixed-integer"}:
            values = [None if pd.isna(value) else str(value) for value in values]
        frame[name] = values
    return frame


def read_frame(database, engine, query, limits):
    """通过 Database.read_many 取数。字典查询多读一行以检测溢出，不静默截断。"""
    limit = limits[0] + 1 if limits else 0
    if engine == "redis":
        rows = _redis_rows(database, query)
    elif engine in ("mongodb", "elasticsearch"):
        requested = query.get("limit", 0)
        if requested and (not limit or requested < limit):
            limit = requested
        if engine == "mongodb":
            rows = database.read_many(query["collection"], query.get("filter", {}), projection=query.get("projection"), sort=query.get("sort"), skip=query.get("skip", 0), limit=limit)
        else:
            rows = database.read_many(query["index"], query.get("query"), projection=query.get("_source"), sort=query.get("sort"), limit=limit)
    else:
        rows = database.read_many(query, limit=limit)
    if limits and (len(rows) > limits[0] or len({field for row in rows for field in row}) > limits[1]):
        raise ValueError(f"字典查询结果最多支持 {limits[0]} 行、{limits[1]} 列，请缩小查询范围")
    return _table(rows)
