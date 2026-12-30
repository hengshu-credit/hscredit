"""从品牌色卡和工作簿实际单元格核对跨技能 Excel 约定。"""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from openpyxl import load_workbook

from hscredit.excel import ExcelWriter
from hscredit.skills_runtime import SkillExecutionError, execute_skill
from hscredit.skills_runtime.excel_policy import THEME_COLORS

ROOT = Path(__file__).parents[2]
CARD = re.findall(r'data-swatch="(#[0-9A-F]{6})"', (ROOT / "docs/assets/brand/hscredit-color-card.svg").read_text(encoding="utf-8"))
SCHEMA = json.loads((ROOT / "skills/hsexcel/schemas/request.schema.json").read_text(encoding="utf-8"))


def _request(directory, **params):
    return {
        "version": "1",
        "operation": "workbook",
        "inputs": {"采购": {"kind": "table", "columns": ["物品", "数量"], "rows": [["铅笔", 12]]}},
        "parameters": params,
        "output": {"directory": str(directory), "name": "采购清单"},
    }


def _run(request):
    Draft202012Validator(SCHEMA).validate(request)
    before = deepcopy(request)
    result = execute_skill("hsexcel", request)
    assert before == request
    return result["summary"]["theme_color"], Path(result["artifacts"][0]["path"])


def test_palette_source_and_skill_catalog_match(tmp_path):
    assert list(THEME_COLORS) == CARD
    request = {"version": "1", "operation": "capabilities", "parameters": {"skill": "hsexcel"}, "output": {"directory": str(tmp_path)}}
    settings = execute_skill("hscredit", request)["summary"]["excel"]
    assert settings == {"skill": "hsexcel", "operation": "workbook", "default_theme": "#2639E9", "theme_colors": CARD}
    for skill in ("hsbin", "hsreport", "hsselect", "hsrule", "hsmodel"):
        schema = json.loads((ROOT / f"skills/{skill}/schemas/request.schema.json").read_text(encoding="utf-8"))
        assert schema["properties"]["parameters"]["properties"]["theme_color"] == SCHEMA["$defs"]["theme"]


def test_simultaneous_exports_use_independent_themes(tmp_path):
    def export(color):
        actual, path = _run(_request(tmp_path / color[1:], theme_color=color.lower(), title="原材料"))
        assert actual == color
        with closing(load_workbook(path)) as book:
            for addr in ("B2", "B4", "C4"):
                assert book.active[addr].fill.fgColor.rgb[-6:] == color[1:]
            if color in ("#BADC58", "#2639E9"):
                assert book.active["B4"].font.color.rgb[-6:] == ("000000" if color == "#BADC58" else "FFFFFF")
        return color

    with ThreadPoolExecutor(max_workers=3) as pool:
        assert list(pool.map(export, CARD)) == CARD
    assert _run(_request(tmp_path / "未指定"))[0] == "#2639E9"


@pytest.mark.parametrize("speed", ["normal", "fast"])
def test_new_content_uses_selected_theme_even_when_template_has_named_styles(tmp_path, speed):
    _, original = _run(_request(tmp_path / "旧版", writer_params={"theme_color": "#BADC58"}))
    request = _request(tmp_path / "新表", template="原件", speed=speed, blocks=[{"input": "采购", "options": {"theme_color": "c00000"}}])
    request["inputs"]["原件"] = {"kind": "file", "path": str(original)}
    theme, output = _run(request)
    assert theme == "#C00000"
    with closing(load_workbook(output)) as book:
        assert book.active["B2"].fill.fgColor.rgb[-6:] == "BADC58"
        assert book.active["B5"].fill.fgColor.rgb[-6:] == "C00000"
        assert book.active["C6"].value == 12


@pytest.mark.parametrize(
    "settings",
    [
        {"theme_color": "#123456"},
        {"writer_params": {"theme_color": "112233"}},
        {"blocks": [{"input": "采购", "options": {"theme_color": "#000000"}}]},
        {"theme_color": "#2639E9", "writer_params": {"theme_color": "#F76E6C"}},
    ],
)
def test_invalid_or_conflicting_themes_fail_before_writing(tmp_path, settings):
    with pytest.raises(SkillExecutionError, match="主题色") as exc:
        execute_skill("hsexcel", _request(tmp_path, **settings))
    assert exc.value.code == "SCHEMA_INVALID" and not list(tmp_path.iterdir())
    # 独立 Python API 不受技能路由约束。
    with ExcelWriter(theme_color="112233") as writer:
        assert writer.theme_color == "112233"
