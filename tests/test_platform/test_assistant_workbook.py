"""回读工作台导出文件，覆盖跨表编排、引用范围和原子发布。"""

from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
from openpyxl import load_workbook

from hscredit.web.assistant_exports import export_skill
from hscredit.web.assistant_skills import AssistantSkills
from hscredit.web.assistant_workbook import export_workbook
from hscredit.web.graph_datasets import karate_dataset
from hscredit.web.storage import Workspace

_REF = "a" * 32
_BIN = {"type": "binning", "reference": _REF, "features": ["评分", "金额"], "method": "uniform", "target": "MOB1", "dpd": 7, "bins": 2}


@pytest.fixture
def source(tmp_path):
    ws = Workspace(tmp_path / "平台")
    data = pd.DataFrame(
        {
            "评分": [1, 2, 3, 4, 5, 6, 7, 8] * 5,
            "金额": [8, 7, 6, 5, 4, 3, 2, 1] * 5,
            "MOB1": [8, 7, 10, 0, 3, None, 7, 30] * 5,
            "类别": ["不得外发"] * 40,
        }
    )
    meta = ws.add_dataset(data, "=1+1")
    ws.replace_dataset(meta["id"], data.assign(MOB1=0), expected_revision=1, processing={"description": "新标签"})
    binding = SimpleNamespace(dataset_id=meta["id"], revision=1)
    return ws, meta, {_REF: (binding, False)}.get, tmp_path / "导出"


def test_catalog_uses_all_visible_metadata_without_samples(source, monkeypatch):
    ws, meta, resolve, folder = source
    ws.add_graph_dataset(karate_dataset(), "图样本")
    for i in range(21):
        ws.add_dataset(pd.DataFrame({"=2+2": [1, None], "字段": ["保密", "保密"]}), f"分组{i}")
    listing = Mock(wraps=ws.list)
    monkeypatch.setattr(ws, "list", listing)
    monkeypatch.setattr(ws, "read_snapshot_columns", lambda *_: pytest.fail("目录不能读取样本"))
    blocks = [{"type": "catalog"}, {"type": "catalog_fields"}, {"type": "catalog", "query": "分组1", "sheet_name": "筛选"}]
    path, result = export_workbook(ws, {"blocks": blocks}, folder, resolve)
    listing.assert_called_once_with("datasets", include_examples=False)
    assert result["工作表"] == ["数据集目录", "字段明细", "筛选"]
    assert path.name == "数据集总览.xlsx"
    with closing(load_workbook(path)) as book:
        rows = list(book["数据集目录"].values)[4:]
        assert len(rows) == 23
        assert any("图样本" in row and "图" in row and 34 in row for row in rows)
        assert any("=1+1" in row and row[3] == 2 for row in rows)
        assert len(list(book["筛选"].values)[4:]) == 11
        details = book["字段明细"]
        assert details.max_row == 4 + 2 * 21 + 4
        assert details["K5"].value == pytest.approx(0.5)
        assert "%" in details["K5"].number_format
        for sheet in book:
            for row in sheet:
                assert all(cell.data_type != "f" and cell.value not in ("不得外发", "保密", meta["id"], _REF) for cell in row)


def test_mixed_sheet_versions_types_and_literal_cells(source, monkeypatch):
    ws, meta, resolve, folder = source
    project = Mock(wraps=ws.read_snapshot_columns)
    monkeypatch.setattr(ws, "read_snapshot_columns", project)
    blocks = [
        {"type": "fields", "reference": _REF, "sheet_name": "总览", "features": ["类别", "MOB1", "评分"]},
        {**_BIN, "sheet_name": "分箱"},
        {"type": "table", "sheet_name": "总览", "title": "=全文", "columns": ["=表头", "占比", "标识"], "rows": [["=SUM(1,2)", 1 / 3, "001"], ["#N/A", None, True]], "percent_cols": ["占比"]},
    ]
    path, result = export_workbook(ws, {"blocks": blocks}, folder, resolve)
    assert result == {"技能": "hsexcel", "操作": "workbook", "工作表": ["总览", "分箱"], "内容块数": 4}
    snapshot, fields = project.call_args.args
    assert project.call_count == 1 and fields == ["评分", "金额", "MOB1"]
    assert snapshot["id"] == meta["id"] and snapshot["revision"] == 1
    with closing(load_workbook(path)) as book:
        sheet = book["总览"]
        assert [sheet.cell(row, 4).value for row in (5, 6, 7)] == ["类别", "MOB1", "评分"]
        assert sheet["F5"].value == "类别" and sheet["I6"].value == "仅作标签"
        assert sheet["K6"].value == pytest.approx(5 / 40)
        for address, value in (("B9", "=全文"), ("B11", "=表头"), ("B12", "=SUM(1,2)"), ("D12", "001"), ("B13", "#N/A")):
            assert sheet[address].data_type == "s" and sheet[address].value == value
        assert sheet["C12"].value == pytest.approx(1 / 3, abs=1e-14) and "%" in sheet["C12"].number_format
        assert sheet["C13"].value is None and sheet["D13"].value is True
        bins = list(book["分箱"].values)
        for start, feature, expected in ((1, "评分", [(20, 10), (15, 5)]), (7, "金额", [(15, 5), (20, 10)])):
            assert feature in bins[start][1] and "MOB1 > 7" in bins[start][1]
            header = bins[start + 2]
            for row, (total, bad) in zip(bins[start + 3 : start + 5], expected):
                assert row[header.index("样本总数")] == total and row[header.index("坏样本数")] == bad
                assert row[header.index("坏样本率")] == pytest.approx(bad / total, abs=1e-14)


def test_legacy_multi_feature_excel_splits_sheets_and_png_stays_single(source):
    ws, meta, _, folder = source
    args = {key: value for key, value in _BIN.items() if key not in ("type", "reference")}
    with pytest.raises(ValueError, match="一个数值字段"):
        export_skill(ws, meta, {"skill": "hsviz", **args}, folder)
    path, result = export_skill(ws, meta, {"skill": "hsexcel", **args}, folder)
    with closing(load_workbook(path)) as book:
        assert result["操作"] == "workbook"
        assert result["工作表"] == book.sheetnames == ["评分", "金额"]
        assert "评分" in book["评分"]["B2"].value and "金额" in book["金额"]["B2"].value


def test_same_feature_across_two_references_keeps_its_source(source):
    ws, meta, resolve, folder = source
    other = ws.add_dataset(pd.DataFrame({"评分": range(20), "MOB1": [3, 12] * 10}), "测试集")
    refs = {_REF: resolve(_REF), "b" * 32: (SimpleNamespace(dataset_id=other["id"], revision=1), False)}
    blocks = [{**_BIN, "reference": ref, "features": ["评分"]} for ref in refs]
    path, result = export_workbook(ws, {"blocks": blocks}, folder, refs.get)
    assert result["工作表"] == ["评分"] and result["内容块数"] == 2
    with closing(load_workbook(path)) as book:
        sheet = book.active
        assert sheet["B2"].data_type == "s" and sheet["B2"].value.startswith(meta["name"] + " · 版本 1")
        assert sheet["B8"].value.startswith("测试集 · 版本 1")
        assert sheet["D5"].value + sheet["D6"].value == 35
        assert sheet["D11"].value + sheet["D12"].value == 20


@pytest.mark.parametrize(
    "invalid",
    [
        {"type": "catalog", "reference": _REF},
        {"type": "catalog_fields", "path": "目录.xlsx"},
        {"type": "table", "columns": ["甲"], "rows": [[1, 2]]},
        {"type": "table", "columns": ["甲"], "rows": [[float("nan")]]},
        {"type": "table", "columns": ["甲"], "rows": [[{"input": "文件"}]]},
        {"type": "table", "columns": ["甲"], "rows": [[1]], "percent_cols": ["乙"]},
        {"type": "fields", "features": ["评分"]},
        {"type": "fields", "reference": _REF, "features": ["不存在"]},
        {"type": "fields", "reference": "b" * 32},
        {**_BIN, "positive_label": 1},
        {**_BIN, "features": ["MOB1"]},
        {**_BIN, "options": {"figures": ["本地路径"]}},
    ],
)
def test_validate_entire_workbook_before_projection_and_publish(source, invalid, monkeypatch):
    ws, _, resolve, _ = source
    publish = Mock()
    monkeypatch.setattr(ws, "read_snapshot_columns", lambda *_: pytest.fail("不能提前读取数据"))
    skills = AssistantSkills(ws, None, None, publish=publish, resolve=resolve)
    with pytest.raises(ValueError):
        skills.call("hscredit_export_workbook", {"blocks": [_BIN, invalid]})
    publish.assert_not_called()
