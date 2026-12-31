"""图数据库原生查询的只读入口校验，不依赖可选驱动。"""

import re

from ..exceptions import ValidationError
from .registry import canonical_adapter_name

_STARTS = {
    "neo4j": r"MATCH|OPTIONAL\s+MATCH|WITH|UNWIND|RETURN",
    "nebula": r"MATCH|OPTIONAL\s+MATCH|WITH|UNWIND|RETURN|YIELD|GO|LOOKUP|FETCH\s+PROP|FIND|GET\s+SUBGRAPH",
    "arangodb": r"FOR|LET|WITH|RETURN",
}
_FORBIDDEN = {
    "neo4j": set("CREATE INSERT MERGE SET REMOVE DELETE DETACH FOREACH CALL LOAD USE DROP ALTER GRANT DENY REVOKE TERMINATE".split()),
    "nebula": set("CREATE INSERT UPSERT UPDATE DELETE ALTER DROP CLEAR SET SUBMIT REBUILD BALANCE KILL GRANT REVOKE USE CALL".split()),
    "arangodb": set("INSERT UPDATE REPLACE REMOVE UPSERT CALL APPLY".split()),
}
# 屏蔽字符串与引用标识符内的关键字。保留占位符，防止拼接成另一条合法语句。
_QUOTED = re.compile(r"""'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*"|`[^`\\]*`""")


def validate_graph_query(db_type: str, query: str) -> str:
    """返回去掉末尾分号的单条图查询。调用方仍需使用数据库只读账号。"""
    engine = canonical_adapter_name(db_type)
    if engine not in _STARTS:
        raise ValidationError("图查询仅支持 Neo4j、NebulaGraph 和 ArangoDB")
    if not isinstance(query, str) or not query.strip():
        raise ValidationError("请填写图数据库查询语句")
    statement = query.strip().removesuffix(";").rstrip()
    # Cypher 在词法分析前处理 Unicode 转义，禁止其改变引号或关键字边界。
    if "\0" in statement or (engine == "neo4j" and re.search(r"\\[uU]", statement)):
        raise ValidationError("图查询含不支持的转义字符，请改用绑定参数")
    code = _QUOTED.sub("?", statement)
    if re.search(r"""['"`\\;#]|//|/\*|\*/""", code) or not re.match(rf"(?:{_STARTS[engine]})\b", code, re.I):
        raise ValidationError("请填写一条只读图查询，不支持注释、多语句或未配对的引号")
    words = set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", code.upper()))
    if words & _FORBIDDEN[engine]:
        raise ValidationError("图查询不允许写入、调用过程或管理操作")
    if (engine == "neo4j" and re.search(r"\.\s*(?:\w+|\?)\s*\(", code)) or (engine == "arangodb" and "::" in code):
        raise ValidationError("图查询不支持扩展函数或自定义函数")
    return statement
