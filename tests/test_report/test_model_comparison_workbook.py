"""验证模型对比工作簿中的逐标签图表、筛选区域及指标方向。"""

from contextlib import closing

import pytest
from openpyxl import load_workbook
from openpyxl.drawing.spreadsheet_drawing import TwoCellAnchor
from openpyxl.utils import get_column_letter

from hscredit.report.model_comparison import write_model_comparison

_CHAPTERS = ["目录", "1-基本信息", "2-模型性能", "3-模型对比", "4-稳定性分析", "5-模型摘要", "6-样本分布", "7-指标横评", "8-指标口径"]


def _picture_height(sheet, picture):
    """按实际起止行及偏移量计算图高（磅），并独立验证原图比例。"""
    anchor = picture.anchor
    assert isinstance(anchor, TwoCellAnchor) and anchor.editAs == "twoCell"
    first, last = anchor._from, anchor.to
    height = sum(sheet.row_dimensions[i + 1].height for i in range(first.row, last.row)) + (last.rowOff - first.rowOff) / 12700
    width_px = sum(round(sheet.column_dimensions[get_column_letter(i + 1)].width * 8) for i in range(first.col, last.col)) + (last.colOff - first.colOff) / 9525
    assert 0 < width_px <= 980
    assert height == pytest.approx(width_px * 0.75 * picture.height / picture.width, abs=0.001)
    return height


def _check_panel_spacing(sheet):
    """用文件中的实际图高和显式行高核对图前、图后留白，不假设阅读器的默认行高。"""
    titles = [row for (row, col), cell in sheet._cells.items() if col == 2 and cell.value]
    for image in sheet._images:
        start = image.anchor._from.row + 1
        title = max(row for row in titles if row < start)
        assert start == title + 2
        assert sheet.row_dimensions[title].height >= 20
        assert 6 <= sheet.row_dimensions[start - 1].height <= 12
        after = min((row for row in titles if row > start), default=max(sheet.row_dimensions) + 1)
        heights = [sheet.row_dimensions[i].height for i in range(start, after)]
        assert all(height is not None and height > 0 for height in heights)
        gap = sum(heights) - _picture_height(sheet, image)
        assert 10 <= gap <= 16


def _comparison(labels):
    models = ["逻辑回归", "随机森林"]
    samples = ["训练集", "跨期样本"]
    return {
        "primary_label": labels[0],
        "preferred_dataset": samples[-1],
        "threshold": 0.35,
        "datasets": [{"数据集": name, "来源": "=1+1", "版本": "001", "样本数": 100} for name in samples],
        "labels": [{"标签": name, "用途": "训练" if name == labels[0] else "评估", "坏样本定义": "取值为1"} for name in labels],
        "models": [{"模型": name, "验证AUC": 0.68, "默认模型": "是" if i == 0 else "否", "模型参数": "树深度=3", "主要特征": "评分"} for i, name in enumerate(models)],
        "metrics": [{"name": name, "direction": "min" if name == "Brier" else "max", "percent": name == "KS", "description": "指标定义"} for name in ("AUC", "KS", "Brier")],
        "performance": [
            {
                "模型": model,
                "数据集": dataset,
                "标签": label,
                "有效样本数": 80,
                "坏样本率": 0.2 if label == labels[0] else 0,
                "AUC": (0.7321987 if i == 0 else 0.66) if label == labels[0] else None,
                "KS": 0.32 if label == labels[0] else 0,
                "Brier": 0.19 if i == 0 else 0.14,
            }
            for i, model in enumerate(models)
            for dataset in samples
            for label in labels
        ],
        "distribution": [{"数据集": dataset, "标签": label, "维度": "渠道", "分组": "=1+1", "样本数": 100, "样本占比": 1.0, "有效样本数": 80, "金额合计": 23805.6} for dataset in samples for label in labels],
    }


@pytest.mark.parametrize("labels", [["FPD"], ["MOB1>7", "MOB1>3", "MOB1>0"]])
def test_comparison_report(tmp_path, labels):
    path = tmp_path / "模型对比.xlsx"
    data = _comparison(labels)
    write_model_comparison(path, data)
    with closing(load_workbook(path)) as book:
        assert book.sheetnames == _CHAPTERS
        contents = book.active
        assert contents["B2"].value == "模型对比报告" and contents["B2"].style == "header_middle"
        assert [cell.value for cell in contents[4][1:4]] == ["序号", "内容", "备注"]
        for i, name in enumerate(_CHAPTERS[1:], 1):
            assert contents.cell(i + 4, 2).value == i
            assert contents.cell(i + 4, 3).value == name
            assert contents.cell(i + 4, 3).hyperlink.location == f"#'{name}'!B2"
            assert contents.cell(i + 4, 4).value
            assert book[name]["B2"].hyperlink.location == "#'目录'!B2"
            assert book[name]["B2"].style == book[name]["B5"].style == "header_middle"
            assert book[name]["B5"].alignment.horizontal == "left"
        assert "B2:D2" in contents.merged_cells
        assert contents["C16"].value == "逻辑回归、随机森林"
        assert book["1-基本信息"]["B5"].value == "1、项目目标"
        assert "训练标签" in book["1-基本信息"]["B6"].value and labels[0] in book["1-基本信息"]["B6"].value
        cover = book["2-模型性能"]
        assert cover["B2"].value == "二、模型性能评估"
        assert len(cover._images) == len(labels)
        _check_panel_spacing(cover)
        assert len({img.anchor._from.row for img in cover._images}) == len(labels)
        assert cover["B7"].style == "header_left" and cover["C7"].style == "header_middle"
        assert cover["B8"].style == "middle_odd"
        assert any("Brier" in str(cell.value) for row in cover for cell in row)
        assert all(cell.data_type != "f" for sheet in book for row in sheet for cell in row)
        assert any(cell.value == "=1+1" for row in book["6-样本分布"] for cell in row)
        assert any(cell.value == "001" for row in book["1-基本信息"] for cell in row)
        assert book["6-样本分布"]["I8"].number_format == "#,##0.00"
        for title in ("3-模型对比", "7-指标横评", "6-样本分布", "5-模型摘要", "4-稳定性分析"):
            assert book[title].auto_filter.ref and book[title].freeze_panes
        detail = book["3-模型对比"]
        rows = list(detail[detail.auto_filter.ref])
        assert [cell.value for cell in rows[0]] == list(data["performance"][0])
        assert len(rows) == len(data["performance"]) + 1
        for actual, expected in zip(rows[1:], data["performance"]):
            assert [cell.value for cell in actual] == list(expected.values())
            assert actual[5].number_format == "0.0000" and actual[6].number_format == "0.00%"
        matrix = book["7-指标横评"]
        rows = list(matrix[matrix.auto_filter.ref])
        assert len(rows) == 1 + 2 * len(labels) * 3
        first = {row[2].value: row for row in rows[1:4]}
        assert first["AUC"][4].font.bold and not first["AUC"][5].font.bold
        assert first["Brier"][5].font.bold and not first["Brier"][4].font.bold
        assert not any(cell.font.bold for cell in first["KS"][4:])


def test_comparison_report_custom_name_and_single_dataset(tmp_path):
    path = tmp_path / "自定义.xlsx"
    data = _comparison(["FPD"])
    data["datasets"] = data["datasets"][:1]
    data["preferred_dataset"] = "训练集"
    for key in ("performance", "distribution"):
        data[key] = [row for row in data[key] if row["数据集"] == "训练集"]
    write_model_comparison(path, data, sheet="样本分布")
    with closing(load_workbook(path)) as book:
        assert len(book.sheetnames) == len(_CHAPTERS)
        sheet = book["样本分布"]
        assert sheet[sheet.auto_filter.ref][0][0].value == "模型"
        assert {row[1].value for row in sheet[sheet.auto_filter.ref][1:]} == {"训练集"}
        assert any("未做样本外评估" in str(cell.value) for row in book["2-模型性能"] for cell in row)
        assert book.active.title == "目录"
        assert book.active["C7"].hyperlink.location == "#'样本分布'!B2"


def test_many_models_and_samples_preserve_every_pair_when_chart_is_split(tmp_path):
    data = _comparison(["FPD"])
    data["models"] = [{"模型": f"模型{i}"} for i in range(7)]
    data["datasets"] = [{"数据集": f"数据集{i}"} for i in range(5)]
    data["preferred_dataset"] = "数据集1"
    data["performance"] = [{**data["performance"][0], **model, **dataset} for model in data["models"] for dataset in data["datasets"]]
    data["distribution"] = [{**data["distribution"][0], **dataset} for dataset in data["datasets"]]
    path = tmp_path / "分图.xlsx"
    write_model_comparison(path, data)
    with closing(load_workbook(path)) as book:
        cover = book["2-模型性能"]
        assert len(cover._images) == 4
        for left, right in zip(cover._images, cover._images[1:]):
            height = (right.anchor._from.row - left.anchor._from.row - 1) * 12
            assert _picture_height(cover, left) <= height
        matrix = book["7-指标横评"]
        rows = matrix[matrix.auto_filter.ref]
        assert len(rows) == 16 and len(rows[0]) == 11
        assert [cell.value for cell in rows[0][4:]] == [model["模型"] for model in data["models"]]


def test_metric_panels_stability_and_dataset_name_preserved(tmp_path, monkeypatch):
    """从已渲染图元和保存后的明细双向检验负值、训练基准和跨样本变化。"""
    from matplotlib.figure import Figure

    data = _comparison(["FPD"])
    names = ["Gini", "平均精确率", "准确率", "精确率", "召回率", "F1", "LIFT@10%", "LogLoss", "PSI"]
    for key in names:
        data["metrics"].append({"name": key, "percent": False, "direction": "min" if key in ("LogLoss", "PSI") else "max", "description": key})
    for block in ("datasets", "distribution", "performance"):
        for record in data[block]:
            if record["数据集"] == "跨期样本":
                record["数据集"] = "1、跨期样本"
    data["preferred_dataset"] = "1、跨期样本"
    for row in data["performance"]:
        sample = row["数据集"] == "1、跨期样本"
        row.update({key: 0.25 for key in names})
        row.update(AUC=0.43 if sample else 0.73, Gini=-0.14 if sample else 0.46, PSI=0.18 if sample else None)
    seen = {}
    save = Figure.savefig

    def capture(figure, *args, **kwargs):
        for axis in figure.axes:
            seen[axis.get_title()] = ([bar.get_width() for bar in axis.patches], [t.get_text() for t in axis.texts])
        save(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    path = tmp_path / "全指标.xlsx"
    write_model_comparison(path, data)
    assert set(seen) == {m["name"] for m in data["metrics"]}
    assert seen["Gini"][0] == [0.46, -0.14, 0.46, -0.14]
    assert "-0.1400" in seen["Gini"][1]
    assert seen["PSI"][1] == ["0.1800", "0.1800"]
    assert "32.00%" in seen["KS"][1]
    assert "0.4300" in seen["AUC"][1]
    with closing(load_workbook(path)) as book:
        assert len(book["2-模型性能"]._images) == 3
        _check_panel_spacing(book["2-模型性能"])
        stable = book["4-稳定性分析"]
        rows = stable[stable.auto_filter.ref]
        assert len(rows) == 5
        headers = [cell.value for cell in rows[0]]
        assert rows[1][headers.index("AUC变化")].value is None
        assert rows[2][headers.index("AUC变化")].value == pytest.approx(-0.3)
        assert rows[2][headers.index("PSI")].value == 0.18
        assert book["6-样本分布"]["B9"].value == "1、跨期样本"
        assert book["6-样本分布"]["C9"].value == "FPD"


@pytest.mark.parametrize("labels", [["FPD"], ["MOB1>7", "MOB1>3"]])
def test_curve_sheets_follow_analysis_mode(tmp_path, labels, monkeypatch):
    from hscredit.report import _comparison_plots
    from hscredit.report._comparison_curves import comparison_curves

    calls = []
    render = _comparison_plots.write_curve_sections

    def record(writer, ws, data, row, *, axis):
        assert row == 5 and data["curves"]
        calls.append(axis)
        return render(writer, ws, data, row, axis=axis)

    monkeypatch.setattr(_comparison_plots, "write_curve_sections", record)
    data = _comparison(labels)
    points = comparison_curves([1, 0, 1, 0], [0.7, 0.6, 0.4, 0.1], data["threshold"])
    data["curves"] = [{"模型": row["模型"], "标签": row["标签"], "数据集": row["数据集"], **points} for row in data["performance"]]
    path = tmp_path / "多曲线目录.xlsx"
    write_model_comparison(path, data)
    assert calls == (["模型"] if len(labels) == 1 else ["模型", "标签"])
    with closing(load_workbook(path)) as book:
        pages = ["9-多模型曲线"] if len(labels) == 1 else ["9-多模型曲线", "10-多标签曲线"]
        assert book.sheetnames == [*_CHAPTERS, *pages]
        for i, title in enumerate(pages):
            link = f"#'{title}'!B2"
            assert book["目录"].cell(13 + i, 3).hyperlink.location == link
            assert book["2-模型性能"].cell(3, 2 + i * 4).hyperlink.location == link
            assert book[title]["B2"].hyperlink.location == "#'目录'!B2"
            assert all(book[title].column_dimensions[col].width == 18 for col in "BCDEFGHI")
            assert data["preferred_dataset"] in book[title]["B5"].value
            assert len(book[title]._images) == 2 * len(data["datasets"]) * (len(labels) if i == 0 else len(data["models"]))
            _check_panel_spacing(book[title])
            for image, following in zip(book[title]._images, book[title]._images[1:]):
                assert _picture_height(book[title], image) <= (following.anchor._from.row - image.anchor._from.row - 1) * 12
