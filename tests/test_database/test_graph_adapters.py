"""只读图查询、原生参数绑定和驱动资源释放。"""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest

from hscredit.database import Database, DatabaseCapabilityError, DatabaseConnectionError, DatabaseQueryError
from hscredit.database.graph_query import validate_graph_query
from hscredit.exceptions import DependencyError, StateError, ValidationError


@pytest.mark.parametrize(
    "engine, query",
    [
        ("neo4j", "MATCH (c:Customer) RETURN c.id AS customer_id, c.score AS score LIMIT 100"),
        ("neo4j", "OPTIONAL MATCH (a)-->(b) RETURN 'DELETE; //', b.`delete`"),
        ("neo4j", "UNWIND $users AS u RETURN u"),
        ("nebula", "MATCH (c:customer) RETURN id(c) AS customer_id, c.customer.score AS score LIMIT 100"),
        ("NebulaGraph", 'GO FROM "a" OVER follow YIELD dst(edge) AS d | LIMIT 100'),
        ("nebula-graph", "LOOKUP ON player WHERE player.age > $age YIELD id(vertex) AS id"),
        ("arango", "FOR c IN customers LIMIT 100 RETURN {customer_id: c._key, score: c.score}"),
        ("arangodb", "WITH users FOR v IN 1..2 OUTBOUND @start friends RETURN MERGE(v, {active: true})"),
    ],
)
def test_graph_read_only_syntax(engine, query):
    assert validate_graph_query(engine, " " + query + "; \n") == query


@pytest.mark.parametrize(
    "engine, query",
    [
        ("mysql", "SELECT 1"),
        ("neo4j", ""),
        ("neo4j", "MATCH (n) DETACH DELETE n"),
        ("neo4j", "MATCH (n) WITH n SET n.score=0 RETURN n"),
        ("neo4j", "MATCH (n) CALL { WITH n CREATE (v) } RETURN n"),
        ("neo4j", r"MATCH (n) \u0044ELETE n"),
        ("neo4j", "RETURN apoc.cypher.runFirstColumn('MATCH (n) RETURN n', {}, true)"),
        ("neo4j", "RETURN 1; RETURN 2"),
        ("neo4j", "RETURN 1 // 行尾"),
        ("neo4j", "RETURN '没有闭合"),
        ("nebula", "YIELD 1; DROP SPACE risk"),
        ("nebula", "USE risk; RETURN 1"),
        ("nebula", "GO FROM 1 OVER e YIELD dst(edge) | DELETE VERTEX $-.id"),
        ("nebula", "YIELD 1 # 注释"),
        ("arangodb", "FOR c IN customers REMOVE c IN customers"),
        ("arangodb", "LET updated = (UPDATE {} IN c RETURN NEW) RETURN updated"),
        ("arangodb", "FOR x IN c /* 注释 */ RETURN x"),
        ("arangodb", "RETURN example::function()"),
    ],
)
def test_graph_queries_reject_mutations_and_ambiguous_syntax(engine, query):
    with pytest.raises(ValidationError):
        validate_graph_query(engine, query)


@pytest.fixture
def neo4j(monkeypatch):
    driver = MagicMock()
    graph = SimpleNamespace(Node=type("Node", (dict,), {}), Path=type("Path", (), {}), Relationship=type("Relationship", (dict,), {}))
    monkeypatch.setitem(sys.modules, "neo4j", SimpleNamespace(GraphDatabase=driver, READ_ACCESS="READ"))
    monkeypatch.setitem(sys.modules, "neo4j.graph", graph)
    return driver, graph


def test_neo4j_reads_native_parameters_and_closes_transaction(neo4j):
    module, graph = neo4j
    driver = module.driver.return_value
    tx = driver.session.return_value.__enter__.return_value.begin_transaction.return_value
    node = graph.Node(score=620)
    node.labels = {"客户"}
    node.element_id = "1"
    tx.run.return_value = [{"客户": node}, {"客户": None}]
    query = "MATCH (n) WHERE n.score > $score RETURN n AS 客户"
    with Database("neo4j", host="db", database="risk", username="reader", password="pw", secure=True) as db:
        assert db.native_client is driver
        expected = {"客户": {"element_id": "1", "labels": ["客户"], "properties": {"score": 620}}}
        assert db.read_many(query, {"score": 500}) == [expected, {"客户": None}]
        module.driver.assert_called_once_with("bolt+s://db:7687", auth=("reader", "pw"), connection_timeout=15)
        driver.session.assert_called_once_with(database="risk", default_access_mode="READ")
        tx.run.assert_called_once_with(query, parameters={"score": 500})
        tx.close.assert_called_once()
        tx.commit.assert_not_called()
        assert db.read(query, many=False) == expected
        assert db.read(query, limit=1) == expected
        assert db.read(query, limit=1, many=True) == [expected]
        assert db.query(query).to_dict("records") == [expected, {"客户": None}]
        assert db.query(query, result="records") == [expected, {"客户": None}]
        tx.run.return_value = []
        assert db.read_one(query) is None
        tx.run.return_value = [{"ok": 1}]
        assert db.ping()
        assert tx.run.call_args == call("RETURN 1 AS ok", parameters={})
    db.close()
    driver.close.assert_called_once()
    with pytest.raises(StateError):
        db.read(query)


def test_neo4j_read_only_and_driver_failure(neo4j):
    module, _ = neo4j
    driver = module.driver.return_value
    tx = driver.session.return_value.__enter__.return_value.begin_transaction.return_value
    with Database("neo4j") as db:
        for operation in (db.execute, db.stream_query, db.write):
            with pytest.raises(DatabaseCapabilityError):
                operation("MATCH (n) DELETE n")
        with pytest.raises(ValidationError):
            db.read("RETURN 1", many=False, limit=-1)
        for query, params, limit in [("RETURN 1", [], 0), ("RETURN 1", {1: 2}, 0), ("RETURN 1", {}, True), ("RETURN 1", {}, -1), ("MERGE (n)", {}, 0)]:
            with pytest.raises(ValidationError):
                db.read_many(query, params, limit=limit)
        driver.session.assert_not_called()
        tx.run.side_effect = RuntimeError("查询参数 secret-value")
        with pytest.raises(DatabaseQueryError) as caught:
            db.read_many("RETURN $p", {"p": "secret-value"})
        assert "secret-value" not in str(caught.value)
        tx.close.assert_called_once()


def test_nebula_uses_graph_space_and_typed_parameters(monkeypatch):
    pool = MagicMock()
    session = pool.session_context.return_value.__enter__.return_value
    result = session.execute_py.return_value
    result.keys.return_value = ["分数", "节点"]
    result.row_size.return_value = 1
    result.row_values.return_value = [SimpleNamespace(cast_primitive=lambda: 670), SimpleNamespace(cast_primitive=lambda: {"vid": "c"})]
    monkeypatch.setitem(sys.modules, "nebula3.Config", SimpleNamespace(Config=SimpleNamespace))
    monkeypatch.setitem(sys.modules, "nebula3.gclient.net", SimpleNamespace(ConnectionPool=lambda: pool))
    with Database("NebulaGraph", host="db", database="risk", username="reader", password="pw") as db:
        query = "MATCH (n:customer) WHERE id(n) == $id RETURN n.customer.score AS 分数, n AS 节点"
        assert db.query(query, {"id": "c"}, result="rows") == [(670, {"vid": "c"})]
        assert pool.init.call_args.args[0] == [("db", 9669)]
        pool.session_context.assert_called_once_with("reader", "pw")
        assert session.execute_py.call_args_list == [call("USE `risk`"), call(query, {"id": "c"})]
        pool.session_context.return_value.__exit__.assert_called_once()
        result.keys.return_value = ["ok"]
        result.row_values.return_value = [SimpleNamespace(cast_primitive=lambda: 1)]
        assert db.ping()
        assert session.execute_py.call_args == call("YIELD 1 AS ok", {})
        result.keys.return_value = ["x", "x"]
        with pytest.raises(ValidationError, match="重复"):
            db.read_many(query)
    pool.close.assert_called_once()
    pool.reset_mock()
    pool.init.return_value = False
    with pytest.raises(DatabaseConnectionError):
        Database("nebula", database="risk")
    pool.close.assert_called_once()


@pytest.mark.parametrize("space", ["", "bad space", "x`; DROP SPACE risk; `x"])
def test_nebula_rejects_unsafe_graph_space(space):
    with pytest.raises(DatabaseConnectionError) as caught:
        Database("nebula", database=space)
    assert isinstance(caught.value.__cause__, ValidationError)


def test_arango_explains_then_reads_cursor_and_handles_scalar_results(monkeypatch):
    arango = MagicMock()
    client = arango.ArangoClient.return_value
    aql = client.db.return_value.aql
    aql.explain.return_value = {"collections": [{"name": "customers", "type": "read"}]}
    cursor = aql.execute.return_value
    cursor.__enter__.return_value = [{"分数": 620}, {"客户": "c"}]
    monkeypatch.setitem(sys.modules, "arango", arango)
    with Database("arango", host="db", secure=True, username="reader", password="pw") as db:
        query = "FOR c IN customers FILTER c.score > @score RETURN c"
        assert db.query(query, {"score": 600}, result="rows") == [(620, None), (None, "c")]
        arango.ArangoClient.assert_called_once_with(hosts="https://db:8529")
        client.db.assert_called_once_with("_system", username="reader", password="pw")
        aql.explain.assert_called_once_with(query, bind_vars={"score": 600})
        aql.execute.assert_called_once_with(query, bind_vars={"score": 600})
        cursor.__exit__.assert_called_once()
        cursor.__enter__.return_value = [1]
        assert db.ping()
        assert db.read("RETURN 1") == [{"值": 1}]
        aql.execute.reset_mock()
        aql.explain.return_value = {"collections": [{"name": "customers", "type": "write"}]}
        with pytest.raises(ValidationError, match="非只读"):
            db.read_many(query)
        aql.execute.assert_not_called()
    client.close.assert_called_once()


@pytest.mark.parametrize("engine, module", [("neo4j", "neo4j"), ("nebula", "nebula3.Config"), ("arangodb", "arango")])
def test_graph_drivers_are_optional(monkeypatch, engine, module):
    monkeypatch.setitem(sys.modules, module, None)
    with pytest.raises(DatabaseConnectionError) as caught:
        Database(engine, database="risk")
    assert isinstance(caught.value.__cause__, DependencyError)
    assert f"hscredit[db-{engine}]" in str(caught.value.__cause__)
