"""复核绘图与 Excel 技能的聚合输入、快照边界和实际制品。"""

import json
from zipfile import ZipFile

import pandas as pd
import pytest
from openpyxl import load_workbook
from PIL import Image

from hscredit.web.assistant_exports import export_skill
from hscredit.web.assistant_skills import AssistantSkills
from hscredit.web.storage import Workspace

_ARGS = {"skill": "hsexcel", "features": ["评分"], "target": "MOB1", "dpd": 7, "method": "uniform", "bins": 2}


@pytest.fixture
def source(tmp_path):
    workspace = Workspace(tmp_path / "平台")
    data = pd.DataFrame(
        {
            "评分": [1, 2, 3, 4, 5, 6, 7, 8] * 5,
            "MOB1": [8, 7, 10, 0, 3, None, 7, 30] * 5,
            "FPD": [1, 0, 1, 0, 0, 0, 0, 1] * 5,
            "客户": ["不可出现在结果中"] * 40,
        }
    )
    meta = workspace.add_dataset(data, "测试样本")
    workspace.replace_dataset(meta["id"], data.assign(MOB1=0), expected_revision=1, processing={"description": "更新标签"})
    return workspace, meta, tmp_path / "导出"


def test_excel_contains_only_pinned_unrounded_bin_aggregates(source, monkeypatch):
    workspace, meta, directory = source
    read = workspace.read_snapshot_columns
    projected = []

    def capture(snapshot, columns):
        projected.append((snapshot["id"], snapshot["revision"], columns))
        return read(snapshot, columns)

    monkeypatch.setattr(workspace, "read_snapshot_columns", capture)
    path, result = export_skill(workspace, meta, _ARGS, directory)
    assert projected == [(meta["id"], 1, ["评分", "MOB1"])]
    assert result["操作"] == "dataframe_to_excel" and result["数据版本"] == 1
    assert result["有效样本数"] == 35 and result["坏样本数"] == 15
    assert result["坏样本率"] == pytest.approx(15 / 35)
    assert str(directory) not in str(result) and meta["id"] not in str(result)
    assert "不可出现在结果中" not in str(result)
    assert path.is_relative_to(directory) and path.suffix == ".xlsx"
    with ZipFile(path) as archive:
        assert all("不可出现在结果中".encode() not in archive.read(name) for name in archive.namelist())
    workbook = load_workbook(path, read_only=True)
    try:
        assert workbook.sheetnames == ["分箱统计"]
        rows = list(workbook.active.iter_rows())
        assert "MOB1 > 7" in rows[1][1].value
        header = [cell.value for cell in rows[3]]
        assert {"样本总数", "坏样本率", "分档WOE值", "指标IV值", "LIFT值", "分档KS值"} <= set(header)
        assert "客户" not in header
        assert len(rows[4:]) == 2
        for row, count, bad in zip(rows[4:], [20, 15], [10, 5]):
            assert row[header.index("样本总数")].value == count
            assert row[header.index("坏样本数")].value == bad
            rate = row[header.index("坏样本率")]
            assert rate.value == pytest.approx(bad / count, abs=1e-14) and "%" in rate.number_format
    finally:
        workbook.close()


def test_png_uses_actual_viz_skill_and_respects_reversed_positive(source):
    workspace, meta, directory = source
    path, result = export_skill(workspace, meta, {"skill": "hsviz", "features": ["评分"], "target": "FPD", "positive_label": 0}, directory)
    assert result["操作"] == "plot" and result["数据版本"] == 1
    assert result["有效样本数"] == 40 and result["坏样本数"] == 25
    assert json.dumps(result, allow_nan=False)
    assert path.is_relative_to(directory)
    with Image.open(path) as image:
        assert image.format == "PNG" and image.width > 800 and image.height > 400
        assert image.convert("RGB").getcolors(16) is None


@pytest.mark.parametrize(
    "extra",
    [
        {"skill": "hsmodel"},
        {"features": ["客户"]},
        {"features": ["MOB1"]},
        {"features": ["FPD"]},
        {"features": ["评分", "客户"]},
        {"features": ["不存在"]},
        {"operation": "workbook"},
        {"plot": "hist_plot"},
        {"output": {"directory": "../"}},
        {"inputs": {"kind": "file", "path": "foo.csv"}},
        {"parameters": {"save": "file.xlsx"}},
        {"positive_label": 1},
        {"dpd": float("inf")},
        {"bins": 21},
        {"method": "任意代码"},
    ],
)
def test_invalid_exports_fail_before_reading_or_writing(source, extra, monkeypatch):
    workspace, meta, directory = source
    monkeypatch.setattr(workspace, "read_snapshot_columns", lambda *_: pytest.fail("没有通过校验时不应读取数据"))
    with pytest.raises(ValueError):
        export_skill(workspace, meta, {**_ARGS, **extra}, directory)
    assert not directory.exists()


def test_original_values_and_runtime_errors_are_not_disclosed(source, monkeypatch):
    workspace, meta, directory = source

    def broken(*args, **kwargs):
        raise ValueError("原始客户明细 " + str(directory))

    monkeypatch.setattr("hscredit.skills_runtime.execute_skill", broken)
    with pytest.raises(ValueError, match="导出失败") as error:
        export_skill(workspace, meta, _ARGS, directory)
    assert "原始客户明细" not in str(error.value) and str(directory) not in str(error.value)


def test_export_callback_receives_only_finished_file_and_releases_temp_path(source):
    workspace, meta, _ = source
    with pytest.raises(ValueError, match="本机工作台"):
        AssistantSkills(workspace, meta["id"], 1).call("hscredit_export_skill", _ARGS)
    files = []

    def publish(path):
        assert path.is_file() and path.suffix == ".xlsx"
        files.append(path)
        return "分箱统计-验收.xlsx"

    skills = AssistantSkills(workspace, meta["id"], 1, publish=publish)
    result = skills.call("hscredit_export_skill", _ARGS)
    assert len(files) == 1 and not files[0].exists()
    assert result["工作区文件"] == "分箱统计-验收.xlsx"
    assert str(files[0].parent) not in str(result)
    assert "manifest" not in str(result)
