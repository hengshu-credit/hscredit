"""验证 Python 和 SQL 格式化的语义、注释和异常反馈，不执行用户代码。"""

import ast

import pytest
from fastapi.testclient import TestClient

from hscredit.web import create_app


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path)) as value:
        yield value


@pytest.mark.parametrize(
    "code",
    [
        "# 保留注释\ndef run( frame ):\n return frame.dropna( ).copy()\n",
        'target={"三十天":lambda df:df["MOB6"]>30,"七天":lambda df:df["MOB1"]>7}\n',
        'message="保持字符串里的  两个空格"\nvalues=[1,2,3]\n',
    ],
)
def test_format_preserves_ast_and_is_idempotent(client, code):
    response = client.post("/api/code/format-python", json={"code": code})
    assert response.status_code == 200, response.text
    formatted = response.json()["code"]
    assert formatted != code
    assert ast.dump(ast.parse(formatted)) == ast.dump(ast.parse(code))
    if code.startswith("#"):
        assert formatted.startswith("# 保留注释\n")
    assert client.post("/api/code/format-python", json={"code": formatted}).json()["code"] == formatted


def test_format_never_executes_source(client, tmp_path):
    marker = tmp_path / "must-not-exist.txt"
    code = f"from pathlib import Path\nPath({str(marker)!r}).write_text('不应执行')\nraise RuntimeError('不应执行')\n"
    response = client.post("/api/code/format-python", json={"code": code})
    assert response.status_code == 200, response.text
    assert not marker.exists()
    assert "不应执行" in response.json()["code"]


def test_format_invalid_or_oversized_input_reports_error(client):
    response = client.post("/api/code/format-python", json={"code": "def broken(\n"})
    assert response.status_code == 400
    assert "Python 语法有误" in response.json()["detail"]
    assert "code" not in response.json()
    assert client.post("/api/code/format-python", json={"code": "x" * 200001}).status_code == 422


def test_format_empty_and_formatted_input(client):
    for code in ["", "x = 1\n"]:
        response = client.post("/api/code/format-python", json={"code": code})
        assert response.status_code == 200
        assert response.json()["code"] == code


@pytest.mark.parametrize("engine", ["mysql", "starrocks", "clickhouse", "hive", "impala", "oracle", "maxcompute"])
def test_format_sql_without_connection_or_execution(client, engine, monkeypatch):
    from hscredit.web import database_import

    monkeypatch.setattr(database_import, "database_route", lambda *_: pytest.fail("格式化不应连接数据库"))
    code = "with t as (select field_name,cn_name from fields) select field_name,cn_name from t where cn_name='保留  空格';"
    payload = {"db_type": engine, "code": code}
    response = client.post("/api/code/format-sql", json=payload)
    assert response.status_code == 200, response.text
    formatted = response.json()["code"]
    assert "\n" in formatted and "SELECT" in formatted and "'保留  空格'" in formatted and formatted.endswith(";")
    assert client.post("/api/code/format-sql", json={**payload, "code": formatted}).json()["code"] == formatted
    assert client.get("/api/datasets").json() == []


@pytest.mark.parametrize("code", ["select (", "select 1; select 2", "delete from fields", "select * from fields for update"])
def test_sql_formatter_rejects_invalid_queries(client, code):
    response = client.post("/api/code/format-sql", json={"db_type": "mysql", "code": code})
    assert response.status_code == 400
    assert "code" not in response.json()


def test_sql_formatter_only_accepts_dialect_and_code(client):
    payload = {"db_type": "mysql", "code": "select 1"}
    for extra in ({"password": "ignored"}, {"db_type": "unsupported"}, {"code": "x" * 200001}):
        assert client.post("/api/code/format-sql", json={**payload, **extra}).status_code == 422
