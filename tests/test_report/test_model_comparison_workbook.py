"""验证模型对比工作簿中的逐标签图表、筛选区域及指标方向。"""

from contextlib import closing

import pytest
from openpyxl import load_workbook

from hscredit.report.model_comparison import write_model_comparison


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
        assert book.sheetnames == ["报告概览", "数据集与标签", "样本分布", "模型对比", "指标横评", "模型摘要", "指标口径"]
        cover = book["报告概览"]
        assert len(cover._images) == len(labels)
        assert len({img.anchor._from.row for img in cover._images}) == len(labels)
        assert cover["E4"].hyperlink.location == "#'模型对比'!B2"
        assert all(cell.data_type != "f" for sheet in book for row in sheet for cell in row)
        assert any(cell.value == "=1+1" for row in book["样本分布"] for cell in row)
        assert any(cell.value == "001" for row in book["数据集与标签"] for cell in row)
        assert book["样本分布"]["I6"].number_format == "#,##0.00"
        for title in ("模型对比", "指标横评", "样本分布", "模型摘要"):
            assert book[title].auto_filter.ref and book[title].freeze_panes
        detail = book["模型对比"]
        rows = list(detail[detail.auto_filter.ref])
        assert [cell.value for cell in rows[0]] == list(data["performance"][0])
        assert len(rows) == len(data["performance"]) + 1
        for actual, expected in zip(rows[1:], data["performance"]):
            assert [cell.value for cell in actual] == list(expected.values())
            assert actual[5].number_format == "0.0000" and actual[6].number_format == "0.00%"
        matrix = book["指标横评"]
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
        assert len(book.sheetnames) == 7
        sheet = book["样本分布"]
        assert sheet[sheet.auto_filter.ref][0][0].value == "模型"
        assert {row[1].value for row in sheet[sheet.auto_filter.ref][1:]} == {"训练集"}
        assert any("未做样本外评估" in str(cell.value) for row in book.active for cell in row)
        assert book.active.title == "报告概览"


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
        cover = book["报告概览"]
        assert len(cover._images) == 4
        for left, right in zip(cover._images, cover._images[1:]):
            height = (right.anchor._from.row - left.anchor._from.row - 1) * 12
            assert left.anchor.ext.cy / 12700 <= height
        matrix = book["指标横评"]
        rows = matrix[matrix.auto_filter.ref]
        assert len(rows) == 16 and len(rows[0]) == 11
        assert [cell.value for cell in rows[0][4:]] == [model["模型"] for model in data["models"]]
