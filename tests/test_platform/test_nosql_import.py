"""从 Web 请求经 Database 门面读取文档、键值和图查询，核对落盘与重放。"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from hscredit.database import DatabaseQueryError
from hscredit.database.adapters.base import BaseDatabaseAdapter
from hscredit.exceptions import DependencyError
from hscredit.web import create_app
from hscredit.web.database_import import DatabaseConnectionRequest
from hscredit.web.database_tunnel import database_route
from tests.test_database.test_ssh_tunnel import jump_host
from tests.test_platform.test_flow_sources import run_source, source_block

IMPORT = "/api/datasets/database"
DICTIONARY = "/api/datasets/dictionary/database"
CONNECTION = {"address": "data.test", "username": "reader", "password": "private-value", "database": "risk"}


@pytest.fixture
def source(tmp_path, monkeypatch):
    state = SimpleNamespace(engines=[], adapters=[], probe=Mock(return_value=True), read=Mock())

    class Adapter(BaseDatabaseAdapter):
        is_nosql = True

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            state.adapters.append(self)

        def ping(self):
            return state.probe()

        def read_many(self, resource, selector, **options):
            return state.read(resource, selector, **options)

    def resolve(engine):
        state.engines.append(engine)
        return Adapter

    monkeypatch.setattr("hscredit.database.client.get_adapter_class", resolve)
    with TestClient(create_app(tmp_path)) as client:
        yield client, state
    assert all(adapter.closed for adapter in state.adapters)


@pytest.mark.parametrize(
    "engine,port,query",
    [
        ("mongodb", 27017, '{"collection":"clients","filter":{"评分":{"$gte":600}},"projection":{"_id":0},"sort":[["评分",-1]],"skip":3,"limit":2}'),
        ("elasticsearch", 9200, '{"index":"risk-*","query":{"match_all":{}},"_source":["评分","客户"],"sort":[{"评分":"desc"}],"limit":2}'),
        ("redis", 6379, '{"keys":["a","b"],"decode_json":true}'),
        ("neo4j", 7687, "MATCH (n) RETURN n.score AS 评分, n.id AS 客户 LIMIT 2"),
        ("nebula", 9669, "MATCH (n:client) RETURN n.client.score AS 评分, id(n) AS 客户 LIMIT 2"),
        ("arangodb", 8529, "FOR n IN clients LIMIT 2 RETURN {评分:n.score, 客户:n._key}"),
    ],
)
def test_probe_and_import_via_database(source, tmp_path, engine, port, query):
    client, state = source
    config = dict(CONNECTION, db_type=engine, database="2" if engine == "redis" else "risk")
    if engine == "mongodb":
        config["auth_source"] = "admin"
    assert client.post(IMPORT + "/test", json=config).status_code == 200
    assert state.adapters[0].closed and not state.read.called
    state.probe.assert_called_once()
    assert client.get("/api/datasets").json() == []
    rows = [{"客户": "0001", "评分": 712}, {"客户": "0002", "评分": 650}]
    state.read.return_value = [json.dumps(r).encode() for r in rows] if engine == "redis" else rows
    response = client.post(IMPORT, json=dict(config, name="客户评分", query=query))
    assert response.status_code == 200, response.text
    assert state.engines == [engine, engine] and state.adapters[1].closed
    options = state.adapters[1].connect_kwargs
    assert options["port"] == port and options["host"] == config["address"]
    assert options == state.adapters[0].connect_kwargs
    if engine == "mongodb":
        assert options["authSource"] == "admin" and options["database"] == "risk"
        state.read.assert_called_once_with("clients", {"评分": {"$gte": 600}}, projection={"_id": 0}, sort=[["评分", -1]], skip=3, limit=2)
    elif engine == "redis":
        assert options["db"] == 2
        state.read.assert_called_once_with(["a", "b"], None)
        rows = [dict(row, 键=key) for row, key in zip(rows, ("a", "b"))]
    elif engine == "elasticsearch":
        assert options["basic_auth"] == ("reader", config["password"])
        state.read.assert_called_once_with("risk-*", {"match_all": {}}, projection=["评分", "客户"], sort=[{"评分": "desc"}], limit=2)
    else:
        assert options["database"] == "risk" and options["username"] == "reader"
        state.read.assert_called_once_with(query, None, limit=0)
    asset = response.json()
    metadata = (tmp_path / "datasets" / asset["id"] / "metadata.json").read_text(encoding="utf-8")
    assert all(item not in metadata for item in (config["address"], config["password"], query))
    assert client.get("/api/datasets/" + asset["id"] + "/preview").json()["rows"] == rows
    assert state.read.call_count == 1


def test_nested_and_sparse_records_keep_ids_and_types(source):
    client, state = source
    state.read.return_value = [
        {"编号": 9007199254740993, "节点": {"标签": ["客户"], "年龄": 20}, "分组": 0, "序列": [1, 2]},
        {"分组": "未分类", "余额": 0.5},
    ]
    result = client.post(IMPORT, json=dict(CONNECTION, db_type="mongodb", name="稀疏文档", query='{"collection":"risk"}'))
    assert result.status_code == 200, result.text
    data = client.app.state.workspace.read_dataset(result.json()["id"])
    assert data["编号"].iloc[0] == 9007199254740993 and data["编号"].isna().iloc[1]
    assert data["分组"].tolist() == ["0", "未分类"]
    assert json.loads(data["节点"].iloc[0]) == {"标签": ["客户"], "年龄": 20}
    assert json.loads(data["序列"].iloc[0]) == [1, 2]
    assert data["余额"].iloc[1] == 0.5


def test_redis_preserves_order_missing_duplicate_and_binary_keys(source):
    client, state = source
    config = dict(CONNECTION, db_type="redis", database="0", name="键值")
    state.read.return_value = [b"007", None, b"\xff", b"007"]
    result = client.post(IMPORT, json=dict(config, query='{"keys":["k","missing","v","k"]}'))
    rows = client.get("/api/datasets/" + result.json()["id"] + "/preview").json()["rows"]
    assert [row["键"] for row in rows] == ["k", "missing", "v", "k"]
    assert [row["值"] for row in rows] == ["007", None, "base64:/w==", "007"]
    for bad in (b"invalid", b"[1]", '{"键":"冲突"}'):
        state.read.return_value = [bad]
        failed = client.post(IMPORT, json=dict(config, query='{"keys":["k"],"decode_json":true}'))
        assert failed.status_code == 400 and "Redis" in failed.text
    assert len(client.get("/api/datasets").json()) == 1


@pytest.mark.parametrize(
    "engine,query",
    [
        ("mongodb", '{"collection":"x","filter":{"$or":[{"$where":"..."}]}}'),
        ("mongodb", '{"collection":"x","limit":true}'),
        ("mongodb", '{"collection":"x","sort":[["field",2]]}'),
        ("mongodb", '{"collection":"x","skip":-2}'),
        ("mongodb", '{"collection":"x","collection":"y"}'),
        ("mongodb", '{"collection":"x","filter":[] }'),
        ("elasticsearch", '{"index":"test","query":{"script":{}}}'),
        ("elasticsearch", '{"index":"test","_source":false}'),
        ("elasticsearch", '{"index":"test","size":1}'),
        ("redis", '{"keys":"x"}'),
        ("redis", '{"keys":["x"],"command":"DEL"}'),
        ("redis", '{"keys":[]}'),
        ("neo4j", "MATCH (n) DELETE n"),
        ("nebula", "YIELD 1; DROP SPACE risk"),
        ("arangodb", "FOR c IN customers REMOVE c IN customers"),
        ("mysql", "SELECT 1"),
    ],
)
def test_reject_invalid_or_mutating_requests_before_connection(source, engine, query):
    client, state = source
    config = dict(CONNECTION, db_type=engine, database="0", query=query, name="异常查询")
    assert client.post(IMPORT, json=config).status_code == 400
    assert not state.engines


def test_dictionary_preview_caps_and_no_partial_import(source):
    client, state = source
    config = dict(CONNECTION, db_type="mongodb", query='{"collection":"dict"}')
    state.read.return_value = [{"name": "score", "label": "分数"}]
    assert client.post(DICTIONARY, json=config).json() == {"headers": ["name", "label"], "rows": [["score", "分数"]]}
    assert state.read.call_args.kwargs["limit"] == 10001
    for rows in ([{"x": 1, "y": 2}] * 10001, [{str(i): i for i in range(81)}]):
        state.read.return_value = rows
        assert client.post(DICTIONARY, json=config).status_code == 400
    state.read.return_value = []
    assert "为空" in client.post(IMPORT, json=dict(config, name="空表")).text
    state.read.side_effect = DatabaseQueryError(config["password"])
    failed = client.post(IMPORT, json=dict(config, name="失败"))
    assert failed.status_code == 400 and config["password"] not in failed.text
    state.probe.return_value = False
    assert client.post(IMPORT + "/test", json=dict(CONNECTION, db_type="neo4j")).status_code == 400
    state.probe.side_effect = DependencyError("缺驱动")
    assert "hscredit[db-nebula]" in client.post(IMPORT + "/test", json=dict(CONNECTION, db_type="nebula")).text
    assert client.get("/api/datasets").json() == []


def test_graph_snapshot_replay_and_explicit_refresh(source, monkeypatch, tmp_path):
    client, state = source
    connection = dict(CONNECTION, db_type="neo4j")
    recipe = {"db_type": "neo4j", "query": "MATCH (n) RETURN n.score AS 评分, n.flag AS 坏"}
    state.read.return_value = [{"评分": 661, "坏": 1}, {"评分": 730, "坏": 0}]
    asset = client.post(IMPORT, json={**connection, **recipe, "name": "图样本"}).json()
    script = source_block(client.app.state.workspace, asset, "query_database", ["评分"], "坏", recipe)
    assert connection["password"] not in script and connection["address"] not in script
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    state.read.return_value = [{"评分": 720, "坏": 0}]
    assert run_source(script)["评分"].tolist() == [661, 730] and state.read.call_count == 1
    monkeypatch.setenv("HSCREDIT_FLOW_REFRESH", "1")
    monkeypatch.setenv("HSCREDIT_FLOW_DB_CONNECTION", json.dumps(connection))
    assert run_source(script)["评分"].tolist() == [720]
    state.read.assert_called_with(recipe["query"], None, limit=0)
    monkeypatch.setenv("HSCREDIT_FLOW_DB_CONNECTION", json.dumps(dict(connection, db_type="redis")))
    with pytest.raises(ValueError, match="数据库类型"):
        run_source(script)


def test_connection_validation():
    tunnel = {"host": "jump.test", "username": "reader", "password": "ssh-secret"}
    mongo = DatabaseConnectionRequest(**CONNECTION, db_type="mongodb", tunnel=tunnel)
    assert mongo.connection_options()["directConnection"] is True
    for extra in [
        {"db_type": "mongodb", "address": "mongodb://reader@example.org"},
        {"db_type": "redis", "database": "-1"},
        {"db_type": "nebula", "database": ""},
        {"db_type": "nebula", "secure": True},
        {"db_type": "neo4j", "secure": True, "tunnel": tunnel},
    ]:
        with pytest.raises(ValueError):
            DatabaseConnectionRequest(**{**CONNECTION, **extra}).connection_options()


def test_nosql_forwarding_preserves_target_and_releases_listener(tmp_path):
    async def exercise():
        async with jump_host(tmp_path) as (config, port, forwarded):
            tunnel = dict(config)
            tunnel["private_key"] = tunnel.pop("private_key_path").read_text(encoding="utf-8")
            for engine in ("mongodb", "redis", "elasticsearch", "neo4j", "nebula", "arangodb"):
                request = DatabaseConnectionRequest(db_type=engine, address="127.0.0.1", port=port, database="0" if engine == "redis" else "risk", tunnel=tunnel)
                async with database_route(request) as (options, proxy):
                    assert proxy is None and options["port"] != port
                    reader, writer = await asyncio.open_connection(options["host"], options["port"])
                    assert await asyncio.wait_for(reader.read(), timeout=5) == b"db-target"
                    writer.close()
                    await writer.wait_closed()
                with pytest.raises(OSError):
                    await asyncio.open_connection(options["host"], options["port"])
            assert forwarded == [("127.0.0.1", port)] * 6

    asyncio.run(exercise())
