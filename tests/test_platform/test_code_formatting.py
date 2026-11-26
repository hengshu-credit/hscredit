"""验证 Python 格式化保持代码语义、注释和异常反馈，不执行用户代码。"""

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
