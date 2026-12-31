"""比较安装清单、请求定义和真实注册表，并运行可复用的 Excel 交付约定。"""

import json
import re
import runpy
from contextlib import closing
from pathlib import Path

import pandas as pd
import pytest
from jsonschema import Draft202012Validator
from openpyxl import load_workbook

from hscredit.skills_runtime import SkillExecutionError, execute_skill
from hscredit.skills_runtime.registry import ensure_default_operations

ROOT = Path(__file__).resolve().parents[2]
INSTALLER = runpy.run_path(str(ROOT / "skills" / "install.py"))
SKILLS = INSTALLER["RUNTIME_SKILLS"]


def test_installable_catalog_covers_runtime_and_native_writing():
    assert INSTALLER["IMPLEMENTED_SKILLS"] == (*SKILLS, "hswriter")
    assert set(SKILLS) == set(ensure_default_operations().list_skills())
    assert not ensure_default_operations().list_operations("hswriter")
    assert set(INSTALLER["IMPLEMENTED_SKILLS"]) == {p.parent.name for p in (ROOT / "skills").glob("*/SKILL.md")}


def _schema(skill):
    return json.loads((ROOT / "skills" / skill / "schemas/request.schema.json").read_text(encoding="utf-8"))


def _capabilities(directory, **params):
    return execute_skill("hscredit", {"version": "1", "operation": "capabilities", "parameters": params, "output": {"directory": str(directory)}})["summary"]


@pytest.mark.parametrize("name", SKILLS)
def test_request_schemas_and_operation_examples_match_runtime(name):
    schema = _schema(name)
    Draft202012Validator.check_schema(schema)
    registered = set(ensure_default_operations().list_operations(name))
    operation = schema["properties"]["operation"]
    assert set(operation.get("enum", [operation.get("const")])) == registered
    folder = ROOT / "skills" / name
    for document in ("SKILL.md", "references/operations.md"):
        text = (folder / document).read_text(encoding="utf-8")
        for block in re.findall(r"\x60{3}json\s*\n(.*?)\n\x60{3}", text, re.S):
            sample = json.loads(block)
            if isinstance(sample, dict) and "version" in sample and "operation" in sample:
                Draft202012Validator(schema).validate(sample)
                assert sample["operation"] in registered


def test_router_discovers_real_operations_and_subtypes(tmp_path):
    assert set(_schema("hscredit")["properties"]["parameters"]["properties"]["skill"]["enum"]) == set(SKILLS)
    result = _capabilities(tmp_path)["skills"]
    assert set(result) == set(SKILLS)
    for skill, key in [("hsviz", "plot"), ("hsmodel", "model"), ("hsselect", "selector")]:
        detail = _capabilities(tmp_path, skill=skill)
        assert detail["skills"] == {skill: result[skill]}
        assert set(detail[key]) == set(_schema(skill)["properties"]["parameters"]["properties"][key]["enum"])
    with pytest.raises(SkillExecutionError, match="未知技能"):
        _capabilities(tmp_path, skill="unknown")


@pytest.mark.parametrize("operation", ["dataframe_to_excel", "workbook"])
def test_single_sheet_and_multi_block_freeze_panes(tmp_path, operation):
    params = {"sheet_name": "初始化", "freeze_panes": "C5", "title": "内容"}
    if operation == "workbook":
        params = {"blocks": [{"input": "data", "sheet_name": "第一页", "options": {"freeze_panes": "C5"}}, {"input": "data", "sheet_name": "第二页", "options": {"freeze_panes": "B3"}}]}
    request = {"version": "1", "operation": operation, "inputs": {"data": {"kind": "object_ref", "ref": "frame"}}, "parameters": params, "output": {"directory": str(tmp_path)}, "environment": {"mode": "current"}}
    Draft202012Validator(_schema("hsexcel")).validate(request)
    result = execute_skill("hsexcel", request, {"frame": pd.DataFrame({"指标": [123]})})
    with closing(load_workbook(result["artifacts"][0]["path"])) as book:
        assert book.sheetnames == result["summary"]["sheets"]
        assert book.active.freeze_panes == "C5"
        if operation == "workbook":
            assert book["第二页"].freeze_panes == "B3"
        else:
            assert book.sheetnames == ["初始化-2"] and book.active["C5"].value == 123


@pytest.mark.parametrize("cell", ["XFE2", "B1048577", "A0", 3, True, "=A1"])
def test_invalid_freeze_coordinates_rejected_before_publication(tmp_path, cell):
    request = {"version": "1", "operation": "workbook", "inputs": {"data": {"kind": "object_ref", "ref": "frame"}}, "parameters": {"freeze_panes": cell}, "output": {"directory": str(tmp_path)}, "environment": {"mode": "current"}}
    with pytest.raises(SkillExecutionError, match="freeze_panes"):
        execute_skill("hsexcel", request, {"frame": pd.DataFrame({"指标": [123]})})
    assert not list(tmp_path.iterdir())
