"""验证 Elasticsearch 公共读取入口、分页完整性和快照回收。"""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hscredit.database import Database, DatabaseCapabilityError, DatabaseConnectionError, DatabaseQueryError, read_many
from hscredit.exceptions import StateError, ValidationError


@pytest.fixture
def driver(monkeypatch):
    client = Mock()
    constructor = Mock(return_value=client)
    monkeypatch.setitem(sys.modules, "elasticsearch", SimpleNamespace(Elasticsearch=constructor))
    client.open_point_in_time.return_value = {"id": "snapshot"}
    return client


def page(*values, pit_id="current"):
    return {
        "pit_id": pit_id,
        "hits": {"hits": [{"_source": {"id": n}, "sort": [17, n]} for n in values]},
        "_shards": {"failed": 0},
        "timed_out": False,
    }


@pytest.mark.parametrize("secure, scheme", [(True, "https"), (False, "http")])
def test_es_single_host_and_ping(driver, secure, scheme):
    auth = ("reader", "secret")
    driver.ping.return_value = True
    with Database("es", host="es.internal", port=9243, secure=secure, basic_auth=auth) as db:
        sys.modules["elasticsearch"].Elasticsearch.assert_called_once_with(
            hosts=[{"host": "es.internal", "port": 9243, "scheme": scheme}],
            basic_auth=auth,
        )
        assert db.adapter.ping() is True
        driver.ping.return_value = False
        with pytest.raises(DatabaseConnectionError):
            db.adapter.ping()
        driver.ping.side_effect = RuntimeError("secret")
        with pytest.raises(DatabaseConnectionError) as error:
            db.adapter.ping()
        assert "secret" not in str(error.value)
    with pytest.raises(StateError):
        db.adapter.ping()


@pytest.mark.parametrize("options", [{"hosts": "https://es.internal:9200"}, {"secure": "false"}, {"port": 0}])
def test_es_rejects_invalid_or_conflicting_endpoints(driver, options):
    with pytest.raises(DatabaseConnectionError):
        Database("es", host="127.0.0.1", **options)
    sys.modules["elasticsearch"].Elasticsearch.assert_not_called()


def test_read_many_preserves_order_and_uses_latest_snapshot(driver):
    driver.search.side_effect = [page(5, 6), page(7, pit_id="last")]
    selector = {"term": {"trace_id": "sample"}}
    result = read_many(
        {"db_type": "es", "hosts": "http://localhost:9200"},
        "logs-*",
        selector,
        projection=["id"],
        sort=["created_at"],
        limit=3,
        page_size=2,
    )
    assert result == [{"id": 5}, {"id": 6}, {"id": 7}]
    first, second = [call.kwargs for call in driver.search.call_args_list]
    assert first["query"] == second["query"] == selector
    assert first["source"] == second["source"] == ["id"]
    assert first["sort"] == second["sort"] == ["created_at"]
    assert first["pit"]["id"] == "snapshot"
    assert second["pit"]["id"] == "current"
    assert second["search_after"] == [17, 6]
    assert second["size"] == 1
    driver.close_point_in_time.assert_called_once_with(id="last")
    driver.close.assert_called_once()


def test_one_and_many_keep_distinct_empty_and_single_results(driver):
    driver.search.side_effect = [page(), page(8), page(9), page()]
    with Database("elasticsearch", hosts="http://localhost:9200") as db:
        assert db.read_one("logs") is None
        assert db.read("logs", limit=1) == {"id": 8}
        assert db.read("logs", many=True, limit=1) == [{"id": 9}]
        assert db.read_many("logs") == []
        with pytest.raises(DatabaseCapabilityError):
            db.write("logs", {"id": 1})


@pytest.mark.parametrize("fault", [{"timed_out": True}, {"_shards": {"failed": 1}}])
def test_partial_page_raises_and_releases_snapshot(driver, fault):
    driver.search.side_effect = [page(1), {**page(2, pit_id="last"), **fault}]
    with Database("es", hosts="http://localhost:9200") as db:
        with pytest.raises(DatabaseQueryError):
            db.read_many("logs", page_size=1)
    driver.close_point_in_time.assert_called_once_with(id="last")


@pytest.mark.parametrize("options", [{"limit": -1}, {"page_size": 0}, {"limit": True}, {"many": 1}])
def test_invalid_read_does_not_open_snapshot(driver, options):
    with Database("es", hosts="http://localhost:9200") as db:
        with pytest.raises(ValidationError):
            db.read("logs", **options)
    driver.open_point_in_time.assert_not_called()
    driver.search.assert_not_called()


def test_query_error_preserves_primary_failure_and_redacts_selector(driver):
    search_error = RuntimeError("invalid order-private")
    close_error = RuntimeError("connection lost")
    driver.search.side_effect = search_error
    driver.close_point_in_time.side_effect = close_error
    with Database("es", hosts="http://localhost:9200") as db:
        with pytest.raises(DatabaseQueryError) as caught:
            db.read_many("logs", {"term": {"trace_id": "order-private"}})
    assert caught.value.driver_error is search_error
    assert caught.value.cleanup_error is close_error
    assert "order-private" not in str(caught.value)
