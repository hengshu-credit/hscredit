"""验证 Excel 技能的多表编排、块级格式和制品事务。"""

from pathlib import Path

import pandas as pd
import pytest
from openpyxl import Workbook, load_workbook
from PIL import Image

from hscredit.skills_runtime import SkillExecutionError, execute_skill


def _workbook(directory, tables, *, overwrite=False, **parameters):
    request = {
        "version": "1",
        "operation": "workbook",
        "inputs": {key: {"kind": "object_ref", "ref": key} for key in tables},
        "parameters": parameters,
        "output": {"directory": str(directory), "name": "总览", "overwrite": overwrite},
        "environment": {"mode": "current", "install_missing": False},
    }
    return execute_skill("hsexcel", request, objects=tables)


def test_legacy_workbook_preserves_order_index_and_reports_actual_sheet_names(tmp_path):
    long_name = "很长的名称" * 7
    names = ["样本", "A:B", "a/b", long_name + "一", long_name + "二", "初始化"]
    tables = {key: pd.DataFrame({"样本数": [i + 1]}, index=["一组"]) for i, key in enumerate(names)}
    receipt = _workbook(tmp_path, tables)
    workbook = load_workbook(receipt["artifacts"][0]["path"], read_only=True)
    try:
        assert workbook.sheetnames == ["样本", "A-B", "a-b-2", long_name[:31], long_name[:29] + "-2", "初始化-2"]
        assert receipt["summary"]["sheets"] == workbook.sheetnames
        for i, sheet in enumerate(workbook):
            assert sheet["B3"].value == "一组"
            assert sheet["C3"].value == i + 1
    finally:
        workbook.close()


def test_workbook_stacks_interleaved_blocks_with_separate_formats_and_picture(tmp_path):
    picture = tmp_path / "图.png"
    Image.new("RGB", (72, 140), "blue").save(picture)
    tables = {
        "目录": pd.DataFrame({"名称": ["测试", "训练"], "样本数": [2, 8]}),
        "分箱": pd.DataFrame({"坏样本率": [1 / 3, 2 / 3]}, index=pd.Index(["低", "高"], name="分箱")),
        "空表": pd.DataFrame(columns=["字段名", "类型"]),
    }
    blocks = [
        {"input": "目录", "sheet_name": "总览", "title": "数据集目录", "options": {"figures": [str(picture)]}},
        {"input": "分箱", "options": {"index": True, "percent_cols": ["坏样本率"]}},
        {"input": "空表", "sheet_name": "总览", "title": "暂缺字段"},
        {"input": "分箱", "sheet_name": "总览", "options": {"header": False}},
        {"input": "目录"},
    ]
    receipt = _workbook(tmp_path, tables, blocks=blocks, index=False, decimal=None, start_row=3)
    (artifact,) = receipt["artifacts"]
    assert artifact["type"] == "excel" and Path(receipt["manifest"]).is_file()
    workbook = load_workbook(artifact["path"])
    try:
        assert receipt["summary"]["sheets"] == workbook.sheetnames == ["总览", "分箱", "目录"]
        overview = workbook["总览"]
        assert len(overview._images) == 1
        assert overview["B3"].value == "数据集目录"
        first = next(cell.row for cell in overview["B"] if cell.value == "名称")
        assert first > 5
        expected = ["测试", "训练", None, "暂缺字段", None, "字段名", None]
        assert [overview.cell(first + i, 2).value for i in range(1, 8)] == expected
        assert overview.cell(first + 8, 2).value == pytest.approx(1 / 3, abs=1e-14)
        assert "%" not in overview.cell(first + 8, 2).number_format
        assert workbook["分箱"]["B4"].value == "低"
        assert "%" in workbook["分箱"]["C4"].number_format
        assert workbook["目录"]["B3"].value == "名称"
    finally:
        workbook.close()


def test_single_table_can_omit_index(tmp_path):
    receipt = execute_skill(
        "hsexcel",
        {
            "version": "1",
            "operation": "dataframe_to_excel",
            "inputs": {"data": {"kind": "object_ref", "ref": "汇总"}},
            "parameters": {"index": False},
            "output": {"directory": str(tmp_path), "name": "单表"},
        },
        objects={"汇总": pd.DataFrame({"样本数": [3]}, index=["序号"])},
    )
    workbook = load_workbook(receipt["artifacts"][0]["path"], read_only=True)
    try:
        assert workbook.active["B2"].value == "样本数"
        assert workbook.active["B3"].value == 3
    finally:
        workbook.close()


def test_existing_template_sheet_is_reused_only_by_exact_name(tmp_path):
    template = Workbook()
    template.active.title = "Data"
    template.active["A1"] = "保留说明"
    source = tmp_path / "模板.xlsx"
    template.save(source)
    template.close()
    receipt = _workbook(
        tmp_path,
        {"数据": pd.DataFrame({"行数": [4]})},
        writer_params={"style_excel": str(source)},
        blocks=[{"input": "数据", "sheet_name": sheet} for sheet in ("data", "Data", "data")],
        index=False,
    )
    workbook = load_workbook(receipt["artifacts"][0]["path"], read_only=True)
    try:
        assert receipt["summary"]["sheets"] == workbook.sheetnames == ["Data", "data-2"]
        assert workbook["Data"]["A1"].value == "保留说明"
        assert workbook["Data"]["B3"].value == 4
        assert workbook["data-2"]["B3"].value == workbook["data-2"]["B6"].value == 4
    finally:
        workbook.close()


@pytest.mark.parametrize(
    "blocks",
    [
        [],
        None,
        {"input": "目录"},
        ["目录"],
        [{"input": "目录"}, {"input": "未知"}],
        [{"input": "目录", "sheet_name": " "}],
        [{"input": "目录", "title": 3}],
        [{"input": "目录", "output": "目录.xlsx"}],
        [{"input": "目录", "options": []}],
        [{"input": "目录", "options": {"index": "false"}}],
        [{"input": "目录", "options": {"save": "目录.xlsx"}}],
        [{"input": "目录", "options": {"writer_params": {}}}],
        [{"input": "目录", "options": {"sheet_name": "非法"}}],
        [{"input": "目录"}, {"input": "目录", "options": {"start_row": 2}}],
    ],
)
def test_invalid_blocks_do_not_publish_any_files(tmp_path, blocks):
    with pytest.raises(SkillExecutionError) as error:
        _workbook(tmp_path, {"目录": pd.DataFrame({"样本数": [1]})}, blocks=blocks)
    assert error.value.code == "SCHEMA_INVALID"
    assert not list(tmp_path.iterdir())


def test_late_write_failure_keeps_previous_artifacts(tmp_path):
    tables = {"样本": pd.DataFrame({"样本数": [3]}), "明细": pd.DataFrame({"字段": ["甲", "乙", "丙"]})}
    receipt = _workbook(tmp_path, {"样本": tables["样本"]})
    originals = [Path(receipt["artifacts"][0]["path"]), Path(receipt["manifest"])]
    before = [file.read_bytes() for file in originals]
    with pytest.raises(SkillExecutionError, match="max_table_cells"):
        _workbook(tmp_path, tables, overwrite=True, writer_params={"max_table_cells": 5})
    assert [file.read_bytes() for file in originals] == before
