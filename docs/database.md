# 数据库

`hscredit.database` 为风控建模和数据分析提供统一的数据存储入口。SQL 后端支持参数化查询、流式读取、DataFrame 建表、分批写入和字段清单导出。Redis 和 MongoDB 支持单条及批量读写，Elasticsearch 支持按 Query DSL 检索文档。各后端按需加载驱动。

完整类与方法签名见 {doc}`api/database`。

## 安装

按实际数据库安装对应扩展：

| 数据库 | 安装命令 | 驱动与连接策略 |
|:---|:---|:---|
| MySQL / MariaDB | `pip install hscredit[db-mysql]` | PyMySQL + DBUtils |
| Hive | `pip install hscredit[db-hive]` | Impyla + DBUtils |
| Impala | `pip install hscredit[db-impala]` | Impyla + DBUtils |
| Oracle | `pip install hscredit[db-oracle]` | python-oracledb 原生连接池 |
| StarRocks | `pip install hscredit[db-starrocks]` | MySQL 协议 + 可选 Stream Load |
| ClickHouse | `pip install hscredit[db-clickhouse]` | clickhouse-connect 原生 DataFrame 流 |
| MaxCompute | `pip install hscredit[db-maxcompute]` | PyODPS DB-API + 原生表读写 |
| Redis | `pip install hscredit[db-redis]` | redis-py 原生 ConnectionPool / BlockingConnectionPool |
| MongoDB | `pip install hscredit[db-mongodb]` | PyMongo MongoClient 内建连接池 |
| Elasticsearch | `pip install "hscredit[db-elasticsearch]"` | Elasticsearch 8.17 至 8.x，官方 Python 客户端原生连接池 |
| Neo4j | `pip install "hscredit[db-neo4j]"` | neo4j，Bolt 直连，默认端口 7687 |
| NebulaGraph | `pip install "hscredit[db-nebula]"` | nebula3-python，graphd 连接池，默认端口 9669 |
| ArangoDB | `pip install "hscredit[db-arangodb]"` | python-arango，HTTP(S) 直连，默认端口 8529 |
| 全部数据库 | `pip install hscredit[database-all]` | 安装以上全部数据库驱动 |

驱动按需加载。缺少驱动时，对应的 `Database` 初始化会抛出 `DatabaseConnectionError`，其原因是 `DependencyError`，其他模块仍可导入。连接后可调用 `db.ping()` 验证当前连接。

## 建立连接池

连接参数直接传给数据库驱动；连接池参数单独放在 `pool_options` 中，避免与驱动参数混淆：

```python
import os

from hscredit import Database

db = Database(
    "mysql",
    host="127.0.0.1",
    port=3306,
    user="risk_user",
    password=os.environ["RISK_DB_PASSWORD"],
    database="risk_db",
    pool_options={
        "mincached": 1,
        "maxcached": 5,
        "maxconnections": 10,
        "blocking": True,
    },
)
```

`Database` 支持上下文管理器。退出上下文或调用 `close()` 后，连接会归还并关闭池资源：

```python
with Database("mysql", **connect_params) as db:
    frame = db.query("SELECT 1 AS value")
```

密码、AccessKey、Token 和带凭据 DSN 不会进入 `repr`、用户错误信息或日志。

### 通过 SSH 隧道连接

基础安装包含 SSH 隧道支持。按数据库类型安装驱动，例如 MySQL 使用 `pip install "hscredit[db-mysql]"`。在 `Database` 中用 `tunnel` 提供跳板机配置，`host` 和 `port` 仍填写跳板机可访问的数据库地址和端口。SSH 公钥认证需要跳板机已授权对应公钥，本地配置配对的私钥。

```python
import os
from pathlib import Path

from hscredit import Database

with Database(
    "mysql",
    host="mysql.internal",
    port=3306,
    database="risk",
    user="risk_user",
    password=os.environ["MYSQL_PASSWORD"],
    tunnel={
        "host": "jump.example.com",
        "port": 22,
        "username": "jump_user",
        "auth": "key",
        "private_key_path": Path.home() / ".ssh" / "id_ed25519",
        "passphrase": os.getenv("SSH_KEY_PASSPHRASE"),
    },
) as db:
    frame = db.query("SELECT 1 AS ok")
```

`auth` 可选 `key`（公钥）、`password`（默认，跳板机登录密码）和 `key_password`（公钥与跳板机登录密码）。在 `tunnel` 中用 `password` 填跳板机登录密码，用 `passphrase` 解密私钥。可用 `private_key` 提供私钥内容，或用 `private_key_path` 提供文件路径。平台或 Python 进程使用当前运行账号的 `known_hosts` 校验跳板机，也可以用 `known_hosts` 指定文件，或用 `host_fingerprint` 指定已核验的 `SHA256:…` 主机指纹。

`query`、`execute`、`executemany`、`stream_query` 和 `write` 继续使用各数据库原有的权限和参数。连接池复用实例的隧道，退出 `with` 或调用 `close()` 时先关闭数据库资源，再释放隧道。在 Jupyter 中可直接调用这些同步方法。

`Database(tunnel=...)` 支持 MySQL / MariaDB、Hive、Impala、Oracle、ClickHouse 和 StarRocks 的单地址 TCP 连接。Oracle 的 `dsn` 使用 `主机[:端口]/服务名`，ClickHouse 分别提供 `host` 和 `port`。StarRocks 通过转发的 SQL 端口读写，使用默认 SQL 写入方式。MaxCompute 的 SSH 隧道查询可在工作台中使用。 [平台使用指南](platform-database-import)

## 类外快捷操作

不需要复用连接池时，可以直接把连接配置和操作参数交给 `hscredit.database` 的同名快捷函数。
配置中的数据库类型使用精简键 `db_type`：

```python
from hscredit.database import read_query, execute, write

mysql_config = {
    "db_type": "mysql",
    "host": "127.0.0.1",
    "port": 3306,
    "user": "risk",
    "password": "password",
    "database": "risk",
}

frame = read_query(mysql_config, "SELECT id FROM events")
affected = execute(mysql_config, "DELETE FROM events WHERE id=%s", params=(1,))
result = write(
    mysql_config,
    "risk.events",
    frame,
    key_columns="id",  # mode 默认是 a
)
```

第一个参数也可以是已有 Database 实例或原生 DB-API 连接：

```python
frame = read_query(database, sql)
frame = read_query(pymysql.connect(**connect_kwargs), sql)

# 无法自动识别方言，或 PyMySQL 连接实际指向 StarRocks 时显式指定
frame = read_query(connection, sql, db_type="starrocks")
```

快捷层覆盖全部公开数据操作：

- SQL：`query`、`execute`、`executemany`、`stream_query`、`read_query`、
  `export_schema`、`create_table`、`write`、`stream_write`；
- Redis/MongoDB：`read_one`、`read_many`、`read`、`write_one`、`write_many`、
  `write`、`delete_one`、`delete_many`、`delete`、`exists`。

资源所有权规则：

- 配置创建的连接池在非流式操作完成后自动关闭；
- 配置创建的流式查询在流完成、失败、主动停止或关闭后释放连接池；
- 传入的 Database 实例和原生 DB-API 连接视为借用，不由快捷函数关闭；
- 原生连接继续使用现有提交/回滚和游标关闭契约；不属于 DB-API 的原生客户端应使用配置或
  Database 实例。
- MaxCompute 的 `export_schema`、`write` 和 `stream_write` 依赖 ODPS 元数据/Tunnel 入口，不能仅凭
  原生 DB-API 连接完成；这两项应传入配置或 Database 实例。

快捷函数可从 `hscredit.database` 或 `hscredit.database.shortcuts` 显式导入，但不会注册成
`hscredit.query`、`hscredit.read` 等包顶层名称。需要连续执行多个操作时，仍建议显式创建
Database，以复用连接池而不是每次重新创建。

## Redis 与 MongoDB 的统一 NoSQL 方法

Redis 和 MongoDB 对外使用相同的方法名；参数中的 `resource` 在 Redis 表示 key 或 keys，在 MongoDB 表示集合名：

| 方法 | Redis | MongoDB |
|:---|:---|:---|
| `read_one` / `read_many` | `GET` / `MGET` | `find_one` / `find` |
| `write_one` / `write_many` | `SET` / `MSET` | 单条或批量 insert/update/replace |
| `delete_one` / `delete_many` | 单 key / 多 key `DELETE` | `delete_one` / `delete_many` |
| `exists` | key 是否存在 | 是否存在匹配文档 |
| `read` / `write` / `delete` | 按单 key、keys 或映射自动分派 | 按 `limit`、文档形态和 `many` 自动分派 |

Redis 连接示例：

```python
redis_db = Database(
    "redis",
    url="redis://127.0.0.1:6379/0",
    decode_responses=True,
    pool_options={
        "max_connections": 20,
        "blocking": True,
        "timeout": 2,
    },
)

redis_db.write("score:1001", "720", ttl=3600)
redis_db.write({"score:1002": "680", "score:1003": "700"})
assert redis_db.read("score:1001") == "720"
scores = redis_db.read(["score:1002", "score:1003"])
redis_db.delete(["score:1001", "score:1002", "score:1003"])
```

MongoDB 的 `MongoClient` 自身管理连接池，`pool_options` 会转换为 PyMongo 的 `minPoolSize`、`maxPoolSize`、`maxConnecting`、`waitQueueTimeoutMS` 和 `maxIdleTimeMS`：

```python
mongo_db = Database(
    "mongodb",
    uri="mongodb://127.0.0.1:27017/risk",
    database="risk",
    pool_options={"min_pool_size": 1, "max_pool_size": 20},
)

mongo_db.write("model_score", {"user_id": 1001, "score": 720})
mongo_db.write(
    "model_score",
    [{"user_id": 1002, "score": 680}, {"user_id": 1003, "score": 700}],
)
high_scores = mongo_db.read(
    "model_score",
    {"score": {"$gte": 700}},
    sort=[("score", -1)],
)
mongo_db.write_one(
    "model_score",
    {"$set": {"score": 730}},
    selector={"user_id": 1001},
    mode="update",
)
mongo_db.delete("model_score", {"user_id": 1001})
```

自适应规则保持可预测且优先保护数据：

- Redis 的字符串或 bytes key 使用单条方法，key 序列和 key-value 映射使用批量方法。
- MongoDB `read()` 默认返回匹配文档列表；`limit=1` 或 `many=False` 返回单个文档。
- MongoDB `write()` 对单个映射使用 `write_one()`，对文档序列使用 `write_many()`。
- MongoDB `delete()` 默认只删除首个匹配文档；批量删除必须显式传入 `many=True`。空 selector 的批量删除还必须设置 `allow_all=True`。

所有写入、更新和删除返回 `NoSQLWriteResult`，统一暴露 `acknowledged`、`affected_count`、`matched_count`、`modified_count` 和 `identifiers`。需要发布订阅、pipeline、聚合等高级能力时，可使用 `db.native_client`；Redis 和 MongoDB 不接受 SQL `query()`。

## 从 Elasticsearch 读取天枢日志

使用 `Database("es", hosts=...)` 或 `Database("elasticsearch", ...)`。第一个读取参数接受索引、别名或月索引通配符，第二个参数是 Elasticsearch Query DSL 的 `query` 子句。连接参数沿用官方客户端，可传 `api_key` 或 `basic_auth=(用户名, 密码)`，私有 CA 使用 `ca_certs`。

以下示例通过同一个项目和根执行追踪号查订单执行记录及其三方调用。将 `project_id` 和 `trace_id` 替换为实际值，索引前缀与天枢部署的 `RULE_SEARCH_INDEX_PREFIX` 一致。

```python
import os
import pandas as pd
from hscredit.database import Database

prefix = os.getenv("RULE_SEARCH_INDEX_PREFIX", "tianshu")
project_id = 42
trace_id = "order-demo-001"
project = {"term": {"project_id": project_id}}

with Database("es", hosts=os.environ["RULE_SEARCH_URL"], api_key=os.environ["RULE_SEARCH_API_KEY"]) as db:
    logs = db.read_many(
        f"{prefix}-execution-log-v1-*",
        {"bool": {"filter": [project, {"term": {"trace_id": trace_id}}]}},
        projection=["id", "trace_id", "rule_code", "attempt_no", "success", "cost_ms", "created_at"],
        sort=[{"created_at": "asc"}, {"id": "asc"}],
    )
    calls = db.read_many(
        f"{prefix}-runtime-call-v1-*",
        {"bool": {"filter": [project, {"term": {"root_trace_id": trace_id}}, {"term": {"module_type": "DATASOURCE"}}]}},
        projection=["root_trace_id", "call_id", "action_type", "target_code", "success", "cost_ms"],
        sort=[{"created_at": "asc"}, {"id": "asc"}],
    )

orders = pd.DataFrame.from_records(logs)
third_party_calls = pd.DataFrame.from_records(calls)
```

天枢的 `execution-log` 按物理执行行存储，`runtime-call` 可包含同一次三方调用的多个尝试和步骤。供应商原始请求、响应和执行详情封装在加密的 `body` 中，明文按天枢日志详情的授权流程读取。ES 异步接收日志，刚执行的订单可能仍在投递中。

`read_one` 返回首条命中的 `_source` 字典，无匹配时返回 `None`。`read_many` 返回字典列表，无匹配时返回 `[]`。`read` 默认与 `read_many` 一致，`many=False` 或单独指定 `limit=1` 时返回单条。`projection` 用于选取 `_source` 字段，嵌套对象和数组保留原结构。

`limit` 控制总条数，默认 0 表示取全部匹配结果。`page_size` 控制单次请求的条数，默认为 1,000。跨页时使用同一时间点快照（PIT）和 `search_after`。结果列表驻留在内存中，大范围分析可用 `range` 按 `created_at` 划分时间窗，并用 `projection` 选取所需字段。

## 图数据库只读查询

选择与引擎对应的原生语句，在第二个参数中传入绑定值。图数据库支持 `read_many`、`read_one`、`read` 和 `query`。前三个方法返回记录字典列表或单条记录，`query` 默认返回 DataFrame，也可指定 `result="records"` 或 `result="rows"`。连接使用只读账号，查询只接受一条读取语句，不支持注释、写操作、过程调用和自定义扩展函数。

```python
import os
from hscredit.database import Database

connection = dict(host=os.environ["GRAPH_HOST"], username=os.environ["GRAPH_USER"], password=os.environ["GRAPH_PASSWORD"])

with Database("neo4j", **connection, database="neo4j", secure=True) as db:
    customers = db.query(
        "MATCH (c:Customer) WHERE c.score >= $minimum RETURN c.id AS customer_id, c.score AS score LIMIT 100",
        params={"minimum": 600},
    )
```

| 类型和别名 | 数据库设置 | 取数示例 |
| --- | --- | --- |
| `neo4j` | 省略 `database` 时使用账号默认库 | `db.read_many("MATCH (a)-[r]->(b) RETURN a.id AS src, b.id AS dst, type(r) AS edge LIMIT 100")` |
| `nebula`、`nebulagraph`、`nebula_graph` | `database` 必填，指定图空间。暂不支持 TLS 直连 | `db.read_many("MATCH (c:customer) RETURN id(c) AS customer_id, c.customer.score AS score LIMIT 100")` |
| `arangodb`、`arango` | 默认 `_system`，支持 `secure=True` | `db.read_many("FOR c IN customers FILTER c.score >= @min LIMIT 100 RETURN c", {"min": 600})` |

图查询返回的节点、路径和嵌套属性可保留在记录中。用于建模时建议直接返回命名的标量字段。ArangoDB 的标量结果统一放入「值」列。大结果集应在原生查询中限制返回量，`read_many(limit=...)` 控制客户端收集的条数。

## 参数化查询与 SQL 执行

普通查询默认返回 DataFrame，也可以返回记录字典或原始行：

```python
frame = db.query(
    "SELECT user_id, score FROM model_score WHERE score >= %s",
    params=(600,),
)

records = db.query(
    "SELECT user_id, score FROM model_score WHERE score >= %s",
    params=(600,),
    result="records",
)

rows = db.query("SELECT 1", result="rows")
```

执行 DDL/DML 时使用 `execute()` 或 `executemany()`：

```python
db.execute("DELETE FROM model_score WHERE batch_id = %s", params=(batch_id,))
db.executemany(
    "INSERT INTO audit_log(event_id, event_name) VALUES (%s, %s)",
    [(1, "开始"), (2, "完成")],
)
```

数据值始终通过驱动参数绑定传递，不应使用字符串格式化拼接用户数据。表名、字段名等数据库对象由适配器分段引用。

## 流式读取、进度条与主动中断

`stream_query()` 返回 `QueryStream`，每次产生一个 DataFrame 分块：

```python
stream = db.stream_query(
    "SELECT * FROM feature_db.user_profile WHERE created_at >= %s",
    params=("2026-01-01",),
    chunksize=50_000,
    progress=True,
)

for chunk in stream:
    consume(chunk)
    if should_stop():
        stream.stop("达到抽样上限")

partial = stream.to_dataframe()
print(partial.attrs["completed"])
print(partial.attrs["rows_read"])
```

进度行为有明确约束：

- `progress=False` 时不执行额外统计 SQL。
- `progress=True` 默认只显示累计读取行数、速度和耗时，不查询总数。
- `progress=True, count_total=True` 时，适配器才生成并执行 `SELECT COUNT(1) FROM (...)`。
- `count_sql` 表示明确执行自定义统计 SQL；已知总数可以直接传入 `total_rows`，不执行统计查询。
- `progress=False` 时不能设置 `count_total=True` 或 `count_sql`；`total_rows` 也不能与这两项同时使用。
- `retain=True` 默认保留已读分块，因此 `stop()` 或读取期间按 `Ctrl+C` 后可直接合并部分结果。
- 只需要恒定内存消费时设置 `retain=False`；此模式不会保留已经消费的数据，也不能调用 `to_dataframe()` 合并历史分块。

需要直接获得一个完整或部分 DataFrame 时，使用自动消费流的便捷接口：

```python
frame = db.read_query(
    sql,
    params=params,
    chunksize=50_000,
    progress=True,
)
```

若读取被主动中断，返回值的 `DataFrame.attrs` 会记录 `completed=False`、`rows_read`、`total_rows`、`state`、`interrupted_at` 和 `interrupt_reason`。

### 大 JSON 字段按路径读取

当查询包含非常大的 JSON 字段、但实际只需要少量子字段时，可以通过 `columns` 和 `json_fields` 把路径提取下推到数据库。原始 JSON 不会传输到 Python：

```python
json_fields = {
    "huge_json": {
        "customer_id": "$.customer.id",
        "city": ("$.address.city", "未知"),
        "risk_tags": ("$.risk.tags", []),
    }
}

stream = db.stream_query(
    """
    SELECT id, created_at, huge_json
    FROM feature_db.user_profile
    WHERE created_at >= %s
    """,
    params=("2026-01-01",),
    columns=["id", "created_at"],
    json_fields=json_fields,
    result="records",
    chunksize=50_000,
    progress=True,
)

for records in stream:
    consume(records)
```

`json_fields` 使用“JSON 源字段 → 输出字段 → 字段定义”的顺序：

- 字符串定义只包含 JSONPath，路径缺失或结果为 `null` 时返回 `None`；
- `(JSONPath, 默认值)` 二元组可以指定缺失默认值；列表、字典等可变默认值会为每行独立复制；
- 不指定返回类型，也不在 Python 中强制转换；值保持目标数据库 JSON 函数的原始返回形式；
- `columns` 是需要原样保留的普通字段，不能包含任何 JSON 源字段；输出顺序为 `columns` 后接 `json_fields` 的定义顺序；
- 原始 SQL 必须输出 `columns` 和 JSON 源字段，公共层再包装为只选择所需结果的外层查询；
- JSONPath 必须以 `$` 开头，并拒绝引号、反斜线、分号、注释和控制字符，避免路径被当作 SQL 片段。

`result` 沿用整个 Database 模块已有取值：

| result | `stream_query()` 每批结果 | `read_query()` 合并结果 |
|:---|:---|:---|
| `dataframe` | DataFrame | DataFrame |
| `records` | `list[dict]` | `list[dict]` |
| `rows` | 原始行元组列表 | 原始行元组列表 |

主动停止和键盘中断仍会保留当前已读数据。DataFrame 的读取状态位于 `attrs`；使用列表结果时，可从 `QueryStream.state`、`rows_read` 和 `interrupt_reason` 查看流状态。默认不会查询总数；显式设置 `count_total=True` 或 `count_sql` 时，统计 SQL 针对原始查询执行，不会重复计算 JSON 投影表达式。

各适配器分别使用 MySQL `JSON_EXTRACT`、Oracle `JSON_VALUE/JSON_QUERY`、StarRocks `GET_JSON_STRING`、ClickHouse `JSON_VALUE/JSON_QUERY`、Hive/Impala `GET_JSON_OBJECT` 和 MaxCompute `JSON_EXTRACT`。第三方适配器可实现 `json_extract_expression()` 获得相同公共接口。

## 自动建表

`create_table()` 根据 DataFrame 字段类型生成后端 DDL，各数据库可以通过 `dialect_options` 指定物理表参数：

```python
db.create_table(
    first_chunk,
    "feature_db.user_profile",
    dialect_options={
        "key_columns": ["user_id"],
        "engine": "InnoDB",
        "table_comment": "用户特征宽表",
        "column_comments": {
            "user_id": "用户编号",
            "risk_score": "风险分",
        },
    },
)
```

常用方言参数包括 `key_columns`、`column_types`、`column_comments`、`table_comment`、`storage`、`engine`、`partition_columns`、`order_by`、`buckets` 和 `lifecycle`。具体可用项由目标适配器决定。

`column_types` 默认只接受由字母、数字、空格及平衡的 `()` / `<>` 组成的安全类型表达式，例如 `DECIMAL(18, 2)`、`ARRAY<STRING>`、`Nullable(String)`。不接受引号、注释、分号或原样 SQL 片段。

### 字符串长度与 JSON 内容推断

没有显式指定 `column_types` 时，适配器会分析当前用于建表的 DataFrame。流式写入只分析首个有效分块，不会预执行、抽样或重复消费后续用户迭代器。

字符串画像包含最大字符数、最大 UTF-8 字节数以及 JSON 标记。JSON 使用严格规则：所有非空值都必须是字符串、都能被标准 JSON 解析，并且顶层都是对象或数组。JSON 标量（如 `123`、`true`、`"text"`）、无效 JSON、混合普通文本或混入 Python `dict/list` 时均不会自动推断为 JSON。显式 `column_types` 始终优先。

| 后端 | 普通字符推断 | JSON 字符串推断 |
|:---|:---|:---|
| MySQL / MariaDB | 观察长度增加 20% 余量并落到稳定 VARCHAR 档位；超过 `varchar_max_length=255` 后按 UTF-8 字节数使用 `TEXT`、`MEDIUMTEXT`、`LONGTEXT` | `JSON` |
| Oracle | 长度不超过 `varchar_max_length=4000` 时使用自适应 `VARCHAR2(n CHAR)`，否则使用 `CLOB` | 默认 `CLOB` 兼容旧版本；`native_json=True` 时使用原生 `JSON` |
| StarRocks | 使用自适应 `VARCHAR(n)`；超过单字段 65533 字节时明确报错 | `JSON`，SQL 协议写入自动使用 `parse_json(%s)` |
| ClickHouse | `String`，不按长度截断 | `json_type="auto"` 在服务器 25.3+ 使用 `JSON`，旧版本回退 `String`；也可显式指定 `JSON` 或 `String` |
| Hive / Impala | `STRING`，保留后端无固定长度语义 | 继续使用 `STRING`，不伪造后端原生 JSON 类型 |
| MaxCompute | `STRING` | `JSON` |

可以通过 `infer_json=False` 关闭内容识别。Oracle 可调整 `varchar_max_length`；ClickHouse 可用 `json_type` 固定兼容策略。MySQL 还支持以下容量参数：

- `varchar_max_length`：VARCHAR 的字符数上限，默认 255；
- `varchar_max_bytes`：VARCHAR 的行内字节预算，默认 65533；
- `string_length_headroom`：观察长度的扩容系数，默认 1.2，不能小于 1；
- `charset_max_bytes_per_character`：未知或自定义字符集的单字符最大字节数。对 `utf8mb4`、`utf8`、`latin1` 等已知字符集，不能设置为低于其安全宽度的值。

由于推断只依据首个建表分块，生产任务应让首批数据具有代表性；字段容量或后端版本要求明确时，优先使用 `column_types` 覆盖。

## 统一写入、流式写入与 mode

SQL 数据库优先使用统一的 `write()`。第一个参数是目标表名，第二个参数是数据；默认
`mode="a"`，因此通常不必显式写 mode：

```python
result = db.write(
    "feature_db.user_profile",
    dataframe,
    key_columns="user_id",
    batch_size=10_000,
)
```

类外快捷方法保持相同顺序，只在最前面增加数据库配置、`Database` 实例或原生 DB-API 连接：

```python
from hscredit.database import write

result = write(
    mysql_config,
    "feature_db.user_profile",
    dataframe,
    key_columns="user_id",
)
```

`write()` 内部使用与 `stream_write()` 相同的分批写入流水线。需要强调数据源是 DataFrame
分块或行记录迭代器时，也可以继续直接调用 `stream_write()`。

`stream_write()` 接受单个 DataFrame、DataFrame 分块迭代器、映射记录迭代器或位置记录迭代器。位置记录必须同时提供 `columns`：

```python
result = db.stream_write(
    dataframe_chunks,
    "feature_db.user_profile",
    mode="r",
    batch_size=10_000,
    key_columns=["user_id"],
)
```

四种 mode 的含义固定：

| mode | 行为 |
|:---:|:---|
| `a` | 追加；主键冲突时保留已有记录，不写入冲突新行 |
| `r` | 追加；主键冲突时以新记录覆盖已有记录 |
| `o` | 保留目标表结构，清空数据后重新写入 |
| `d` | 先校验新 DDL，再删除目标表、重建结构并写入 |

目标表不存在时，`a/r/o/d` 都会根据首个有效数据分块调用建表逻辑，再执行写入；无需预先
调用 `create_table()`。建表使用相同的 `key_columns` 和 `dialect_options`，因此主键、表模型、
存储格式、分区、字段类型和注释等配置会保持一致。目标表已经存在时，`a/r/o` 不修改表结构，
`d` 仍按定义删除并重建。自动推断只观察首个有效分块，长文本容量或字段类型有明确要求时应通过
`dialect_options={"column_types": ...}` 显式指定。

写入流水线会先用后端只读元数据判断表是否存在，并在任何建表、清空或删除动作前校验 mode、
表模型和键字段能力。因此已有表写入不会额外要求 CREATE 权限，不支持的请求也不会遗留空表。
若另一个任务恰好同时创建了目标表，建表失败后只会在二次确认该表已经存在时继续写入；其他
DDL 错误仍按原异常返回。

`a/r` 只有在数据库及目标表模型能原生保证对应语义时才开放；需要键语义的后端在新建表时应
显式传入 `key_columns`。不支持时抛出 `DatabaseCapabilityError`，不会使用并发不安全的客户端
“先查再写”。

缺表执行 `r` 时，Hive 会自动使用 ORC 并生成 `TBLPROPERTIES ("transactional"="true")`；
显式指定其他存储格式会在建表前拒绝。MaxCompute 同样会在 CREATE DDL 中写入 transactional
表属性，并把 `key_columns` 生成为 `NOT NULL PRIMARY KEY`，创建可执行 upsert 的 Delta 表。
Hive 集群本身还必须启用 `DbTxnManager` 等 ACID 配置；连接参数不能代替服务端配置。Impala
文件表只支持 insert-only 事务，不接受 `transactional=True`；`r` 必须使用 `storage="KUDU"`。

### 后端写入能力

| 后端 / 表模型 | `a` | `r` | `o` | `d` | 说明 |
|:---|:---:|:---:|:---:|:---:|:---|
| MySQL / MariaDB | ✓ | ✓ | ✓ | ✓ | `a` 仅捕获重复键错误；批次遇到其他错误时整体回滚 |
| Oracle 主键表 | ✓ | ✓ | ✓ | ✓ | `a/r` 使用不同 MERGE 分支 |
| Hive 普通表 | ✓ | — | ✓ | ✓ | 传入 `key_columns` 时不能保证冲突忽略 |
| Hive 事务表 | ✓ | 条件支持 | ✓ | ✓ | `r` 需要 ORC、transactional 属性、MERGE 与 `key_columns` |
| Impala Parquet 表 | ✓ | — | ✓ | ✓ | 不提供唯一键语义 |
| Impala Kudu 表 | ✓ | ✓ | ✓ | ✓ | `INSERT` 丢弃重复主键行，`UPSERT` 覆盖 |
| StarRocks Duplicate Key | — | — | ✓ | ✓ | 重复键模型不保证冲突忽略或覆盖 |
| StarRocks Primary / Unique Key | — | ✓ | ✓ | ✓ | 原生 upsert；无可靠冲突忽略模式 |
| ClickHouse MergeTree | ✓ | — | ✓ | ✓ | `a` 不接受主键冲突保证 |
| ClickHouse ReplacingMergeTree | — | ✓ | ✓ | ✓ | `r` 为最终一致性，读取可按场景使用 `FINAL` |
| MaxCompute 普通表 | ✓ | — | ✓ | ✓ | 无主键唯一约束 |
| MaxCompute 事务/Delta 表 | ✓ | 条件支持 | ✓ | ✓ | 缺表 `r` 创建 Delta 主键表；写入使用临时表 MERGE |

`WriteResult` 记录接收行数、驱动可确认的插入/更新/跳过数、已提交批次数、失败批次和一致性。后端未返回权威行数时，相应字段保持 `None`，不会按批次长度伪造。

`o/d` 是破坏性操作。`d` 会在 DROP 前完成字段、类型、注释、表模型和 DDL 参数校验；但 DROP 与 CREATE 不是所有后端都能组成原子事务，生产使用前仍应依赖数据库备份、权限控制和变更流程。

## 导出数据库表结构

`export_schema()` 按“每个字段一行”返回 DataFrame。只把输出列名映射为中文，数据库返回的表类型、引擎、数据类型、可空标记、默认值和注释保持原始值：

```python
schema = db.export_schema(
    targets=[
        "risk_db",                       # 整个数据库
        "feature_db.user_profile",       # 指定表
        "catalog_name.risk_db.orders",   # catalog.database.table
    ],
)
```

不传 `targets` 时扫描当前账号可见对象。精确指定的多级表名不存在或不可访问时抛出 `DatabaseMetadataError`；全库扫描中个别对象无权限时，其余结果仍会返回，错误明细保存在 `DataFrame.attrs["错误"]`。

输出列包括数据库类型、目录、数据库名、模式名、表名、完整表名、表类型、表注释、表引擎、字段名、字段序号、数据类型、完整数据类型、Pandas 类型、是否可空、默认值、主键/唯一键/分区键/排序键/分桶键和字段注释。

### Excel 导出

表结构文件只支持 `.xlsx`，并始终通过 `hscredit.excel.dataframe2excel` 生成：

```python
schema = db.export_schema(
    targets=["risk_db", "feature_db.user_profile"],
    output="数据库表结构.xlsx",
    excel_params={
        "sheet_name": "字段清单",
        "title": "数据库字段信息",
        "theme_color": "2639E9",
        "auto_width": True,
    },
)
```

默认参数为 `sheet_name="表结构"`、`title="数据库表结构"`、`index=False`、`decimal=None`、`auto_filter=True` 和 `auto_width=True`。`excel_params` 中的显式值优先。不提供 CSV、TSV 或旧版 `.xls` 导出。

## 扩展其他数据库

第三方适配器通过注册表接入，注册动作不会加载其他数据库驱动：

```python
from hscredit import Database, register_adapter
from hscredit.database.adapters.base import BaseDatabaseAdapter


class CustomDatabaseAdapter(BaseDatabaseAdapter):
    database_type = "custom_db"

    # 实现 query、open_stream、create_table、write_batch、inspect_schema 等契约。
    # SQL 适配器应覆盖 table_exists；方言能力校验放在 validate_write，不能产生副作用。


register_adapter("custom_db", CustomDatabaseAdapter, aliases=("custom",))
custom = Database("custom", endpoint="https://database.example")
```

适配器应声明 `DatabaseCapabilities`，按需覆盖连接池、计数 SQL、标识符引用、类型映射、元数据扫描和写入模式。`table_exists()` 必须只读，`validate_write()` 必须在任何 DDL/DML 前完成无副作用校验；`ensure_table()` 负责按需建表和并发建表二次确认。NoSQL 适配器应显式声明 `is_nosql = True`，统一 `write()` 才会委托其原生自适应写入。无法原生保证的能力应明确拒绝，不能静默降级。

## 异常与集成验证

数据库模块使用以下异常：

- `DatabaseConnectionError`：连接、连接池或原生客户端初始化失败。
- `DatabaseQueryError`：查询、DDL 或 DML 执行失败。
- `DatabaseWriteError`：流式写入失败，可从 `result` 获取部分提交状态。
- `DatabaseMetadataError`：元数据读取或 Excel 导出失败。
- `DatabaseCapabilityError`：数据库或表模型不能保证所请求语义。

SQL 查询、执行或写入失败时，异常文本会直接包含实际执行的 SQL 和数据库驱动返回的原始错误。
即使 `stream_write()` 又包装了一层 `DatabaseWriteError`，SQL 上下文也会沿异常链透传到最外层：

```python
from hscredit.database import DatabaseError

try:
    db.execute(
        "UPDATE risk.events SET score=%s WHERE id=%s",
        params=(720, 1001),
    )
except DatabaseError as exc:
    print(exc)
    # SQL执行失败
    # 执行SQL:
    # UPDATE risk.events SET score=%s WHERE id=%s
    # 数据库错误: OperationalError: ...数据库原始错误...

    print(exc.sql)           # 实际执行 SQL
    print(exc.driver_error)  # 原始驱动异常对象
    print(exc.params)        # 绑定参数，仅在确有排查需要时显式读取
```

为避免密码、Token、身份证号等敏感值进入日志，`str(exc)` 和 traceback 不主动拼接绑定参数；
若数据库驱动在错误文本中回显了某个绑定值，可见错误会整体替换为脱敏提示。原始驱动异常仍保留
在 `exc.driver_error`，可能包含数据库回显的敏感值，因此不要直接写入日志。参数原样保存在
`exc.params`，记录前同样应自行脱敏；`executemany()` 失败时该属性会保留当前失败批次已经物化的
参数列表，异常格式化还会扫描该批参数以判断驱动文本是否需要脱敏，排查完成后不应长期持有异常
对象。为保证 traceback 不回显原始驱动文本，`exc.__cause__` 是脱敏代理异常；需要错误码、原始
类型或驱动专有属性的代码应迁移到 `exc.driver_error`。

流式读取的取数/转换失败是主错误；即使随后关闭游标或连接也失败，主错误仍会抛出，清理异常可从
`exc.cleanup_error` 查看。ClickHouse `insert_df`、StarRocks Stream Load、MaxCompute Tunnel 等
不生成 SQL 的原生写入会显示数据库原始错误和目标操作，但 `exc.sql` 为 `None`。

真实集成测试位于 `tests/test_database/integration/`。Redis 使用 `HSCREDIT_TEST_REDIS_URL`，MongoDB 使用 `HSCREDIT_TEST_MONGODB_URI` 和可选的 `HSCREDIT_TEST_MONGODB_DATABASE`。Elasticsearch 使用 `HSCREDIT_TEST_ELASTICSEARCH_URL` 和可选的 `HSCREDIT_TEST_ELASTICSEARCH_API_KEY`，在测试集群创建并清理独立的 `hscredit-it-*` 索引。未配置服务时对应测试会跳过。
