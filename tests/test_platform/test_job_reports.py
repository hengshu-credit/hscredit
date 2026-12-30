"""核对任务详情的工作簿内容、分页和历史任务兼容性。"""

from io import BytesIO
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook, load_workbook
from openpyxl.drawing.image import Image
from PIL import Image as PillowImage

from hscredit.web.server import create_app
from hscredit.web.storage import write_json


@pytest.fixture
def jobs(tmp_path):
    with TestClient(create_app(tmp_path)) as client:

        def record(artifacts, result=None, status="成功", kind="strategy"):
            identifier = uuid4().hex
            directory = tmp_path / "jobs" / identifier
            directory.mkdir()
            write_json(directory / "metadata.json", {"id": identifier, "kind": kind, "created_at": "2026-01-01", "status": status, "config": {}, "artifacts": artifacts})
            if result is not None:
                write_json(directory / "result.json", result)
            return directory, f"/api/jobs/{identifier}"

        yield client, record


def test_locate_raw_field_across_workbook_windows(jobs):
    client, record = jobs
    directory, url = record(["report.xlsx"])
    book = Workbook()
    book.active.title = "评估"
    book.active["CZ112"] = "age_year"
    book.save(directory / "report.xlsx")
    path = url + "/workbooks/report.xlsx/locate"
    assert client.get(path, params={"sheet": "评估", "field": "age_year"}).json() == {"row": 112, "column": 104, "col": "CZ"}
    assert client.get(path, params={"sheet": "评估", "field": "age"}).json() == {}
    assert client.get(path, params={"sheet": "已删除", "field": "age_year"}).status_code == 400


def test_native_report_matches_download_across_sheets_and_pages(jobs):
    client, record = jobs
    directory, url = record(["report.xlsx", "comparison.xlsx"])
    book = Workbook()
    book.active.title = "分箱"
    book.active.append(["分箱边界", "命中数"])
    book.active.append(["≤10", 12])
    book.active["C2"] = 0.125
    book.active["C2"].number_format = "0.00%"
    evaluation = book.create_sheet("评估")
    evaluation["AE51"] = 0.8125
    PillowImage.new("RGB", (4, 3), "red").save(directory / "picture.png")
    evaluation.add_image(Image(directory / "picture.png"), "C5")
    book.save(directory / "report.xlsx")
    book.remove(evaluation)
    book.save(directory / "comparison.xlsx")
    preview = url + "/workbooks/report.xlsx"
    assert client.get(preview).json()["rows"][1] == ["≤10", "12", "12.50%"]
    page = client.get(preview, params={"sheet": "评估", "page": 2, "column_page": 2}).json()
    assert (page["sheets"], page["first_row"], page["columns"], page["rows"]) == (["分箱", "评估"], 51, ["AE"], [["0.8125"]])
    assert page["image_count"] == 1
    assert page["pictures"] == []
    assert client.get(preview, params={"sheet": "评估"}).json()["pictures"] == [{"index": 0, "row": 5, "col": 3}]
    image = client.get(preview + "/images/0", params={"sheet": "评估"})
    assert image.headers["content-type"] == "image/png"
    assert image.content == (directory / "picture.png").read_bytes()
    assert client.get(url + "/workbooks/comparison.xlsx").json()["sheets"] == ["分箱"]
    downloaded = load_workbook(BytesIO(client.get(url + "/files/report.xlsx").content))
    assert downloaded["评估"]["AE51"].value == float(page["rows"][0][0])
    assert client.get(preview, params={"sheet": "未知"}).status_code == 400
    assert client.get(preview, params={"page": 3}).status_code == 400
    assert client.get(url + "/workbooks/other.xlsx").status_code == 404


def test_thumbnail_preserves_aspect_ratio_and_original_downloads(jobs):
    client, record = jobs
    directory, url = record(["report.xlsx", "chart.png"])
    chart = directory / "chart.png"
    PillowImage.new("RGBA", (960, 320), (12, 40, 90, 128)).save(chart)
    original = chart.read_bytes()
    route = url + "/files/chart.png"
    response = client.get(route, params={"thumbnail": True})
    assert response.headers["content-type"] == "image/png"
    with PillowImage.open(BytesIO(response.content)) as thumb:
        assert thumb.size == (240, 80)
        assert thumb.convert("RGBA").getpixel((10, 10))[3] == 128
    assert client.get(route).content == original
    assert client.get(route, params={"inline": True}).headers["content-disposition"].startswith("inline")

    book = Workbook()
    sheet = book.active
    sheet.title = "分箱与评估"
    for index, size in enumerate(((300, 600), (60, 20))):
        source = directory / f"{index}.jpg"
        PillowImage.new("RGB", size, "blue").save(source)
        sheet.add_image(Image(source), f"B{index * 50 + 1}")
    book.save(directory / "report.xlsx")
    book.close()
    for index, expected in enumerate(((72, 144), (60, 20))):
        route = url + f"/workbooks/report.xlsx/images/{index}"
        response = client.get(route, params={"sheet": sheet.title, "thumbnail": True})
        assert response.headers["content-type"] == "image/png"
        with PillowImage.open(BytesIO(response.content)) as thumb:
            assert thumb.format == "PNG" and thumb.size == expected
        assert client.get(route, params={"sheet": sheet.title}).content == (directory / f"{index}.jpg").read_bytes()


def test_thumbnail_rejects_non_images_and_unpublished_files(jobs):
    client, record = jobs
    directory, url = record(["result.json", "broken.png"])
    for name in ("result.json", "broken.png"):
        (directory / name).write_bytes(b"{}")
        response = client.get(url + "/files/" + name, params={"thumbnail": True})
        assert response.status_code == 400
        assert "图片" in response.json()["detail"]
    PillowImage.new("RGB", (10, 20)).save(directory / "private.png")
    assert client.get(url + "/files/private.png?thumbnail=true").status_code == 404


def test_report_keeps_merged_labels_internal_navigation_and_number_formats(jobs):
    from openpyxl.styles import Alignment, Font

    client, record = jobs
    directory, url = record(["report.xlsx"])
    book = Workbook()
    ws = book.active
    ws.title = "目录"
    ws["B2"] = "模型评估报告"
    ws.merge_cells("B2:E2")
    ws["B2"].font = Font(bold=True)
    ws["B4"] = "查看评估指标"
    ws["B4"].hyperlink = "#'模型''评估'!$AE$51"
    ws["B5"] = "外部说明"
    ws["B5"].hyperlink = "https://example.org/"
    metrics = book.create_sheet("模型'评估")
    metrics["AD49"] = "测试集"
    metrics["AD49"].alignment = Alignment(horizontal="center")
    metrics.merge_cells("AD49:AF53")
    metrics["AG51"] = 1234.56789
    metrics["AG51"].alignment = Alignment(horizontal="right")
    metrics["AG51"].number_format = "#,##0.00"
    book.save(directory / "report.xlsx")
    route = url + "/workbooks/report.xlsx"
    directory_page = client.get(route).json()
    assert directory_page["outline"] == [{"text": "模型评估报告", "col": "B", "row": 2}]
    cells = directory_page["cells"]
    assert [(c["text"], c["colspan"], c["bold"]) for c in cells[:1]] == [("模型评估报告", 4, True)]
    assert cells[1]["link"] == {"sheet": metrics.title, "col": "AE", "row": 51}
    assert "link" not in cells[2]
    page = client.get(route, params={"sheet": metrics.title, "page": 2, "column_page": 2}).json()
    merged, number = page["cells"]
    assert (merged["text"], merged["row"], merged["col"], merged["rowspan"], merged["colspan"]) == ("测试集", 51, 31, 3, 2)
    assert number["text"] == "1,234.57" and number["numeric"]
    assert (merged["align"], number["align"]) == ("center", "right")
    assert page["rows"][0] == ["", "", "1,234.57"]
    window = client.get(route, params={"sheet": metrics.title, "page": 2, "first_col": 32, "column_count": 2, "include_catalog": "false"}).json()
    assert window["columns"] == ["AF", "AG"] and window["sheets"] == []
    assert window["cells"][0]["merge"] == [30, 49, 32, 53]
    assert window["cells"][0]["colspan"] == 1 and window["cells"][1]["text"] == "1,234.57"
    assert client.get(route, params={"column_count": 999}).status_code == 422


def test_historical_report_reuses_saved_result_without_dataset(jobs):
    client, record = jobs
    directory, url = record([], {"tables": {"收益 / 命中": [{"名称": "=保留原值", "样本数": 23, "相关系数": 0.123456789}, {"名称": "#N/A", "样本数": None}]}})
    (directory / "report.xlsx").write_bytes(b"unpublished")
    assert client.get(url).json()["artifacts"] == ["report.xlsx"]
    preview = client.get(url + "/workbooks/report.xlsx").json()
    assert preview["rows"] == [["名称", "样本数", "相关系数"], ["=保留原值", "23", "0.123456789"], ["#N/A", "", ""]]
    book = load_workbook(BytesIO(client.get(url + "/files/report.xlsx").content))
    assert book.sheetnames == ["收益   命中"]
    assert book.active["A1"].style == "header_left" and book.active.freeze_panes == "A2"
    assert book.active["A2"].data_type == book.active["A3"].data_type == "s"
    assert book.active["B2"].value == 23
    assert book.active["B3"].value is None
    assert book.active["C2"].value == 0.123456789
    assert book.active["B1"].alignment.horizontal == book.active["B2"].alignment.horizontal == "right"
    assert client.get(url + "/files/history-report.xlsx").status_code == 404


def test_report_bundle_keeps_original_column_levels_without_splitting_labels(tmp_path):
    import pandas as pd
    from hscredit.web.job_reports import write_result_workbook
    from hscredit.web.workflows import ReportBundle

    bundle = ReportBundle(tmp_path)
    columns = pd.MultiIndex.from_tuples([("样本 / 近期", "逾期 / 15天"), ("样本 / 近期", "逾期 / 30天")])
    bundle.table("分组统计", pd.DataFrame([[12, 7]], columns=columns))
    bundle.table("普通表", pd.DataFrame([{"字段 / 名称": "原值"}]))
    result = bundle.result()
    assert result["tables"]["分组统计"] == [{"样本 / 近期 / 逾期 / 15天": 12, "样本 / 近期 / 逾期 / 30天": 7}]
    assert result["table_headers"] == {"分组统计": {"样本 / 近期 / 逾期 / 15天": ["样本 / 近期", "逾期 / 15天"], "样本 / 近期 / 逾期 / 30天": ["样本 / 近期", "逾期 / 30天"]}}
    book = load_workbook(write_result_workbook(tmp_path, result))
    assert book.active["A1"].value == "样本 / 近期" and "A1:B1" in book.active.merged_cells
    assert [c.value for c in book.active[2]] == ["逾期 / 15天", "逾期 / 30天"]
    assert book["普通表"].freeze_panes == "A2"
    book.close()


@pytest.mark.parametrize("existing", [False, True])
def test_strategy_bin_headers_match_in_download_and_preview(jobs, existing):
    from hscredit.web.job_reports import write_result_workbook

    client, record = jobs
    row = {"分箱详情 / 分箱标签": "[20, 30)", "分箱详情 / 样本总数": 50, "首笔 / 15天 / 坏样本率": 0.2, "首笔 / 15天 / LIFT值": 1.4, "MOB1_30+ / 坏样本率": 0.1, "MOB1_30+ / LIFT值": 1.2}
    result = {"strategy_mode": "single", "tables": {"训练集 / 年龄 / 单变量分箱表": [row], "普通表": [{"字段 / 名称": "原值", "字段 / 含义": "原文"}]}}
    directory, url = record(["report.xlsx"], result)
    if existing:
        book = Workbook()
        book.active.append(list(row))
        book.active.append(list(row.values()))
        path = directory / "report.xlsx"
        book.save(path)
        book.close()
    else:
        path = write_result_workbook(directory, result)
    original = path.read_bytes()
    page = client.get(url + "/workbooks/report.xlsx").json()
    assert [(c["text"], c["colspan"]) for c in page["cells"] if c["row"] == 1] == [("分箱详情", 2), ("首笔 / 15天", 2), ("MOB1_30+", 2)]
    assert page["rows"][1] == ["分箱标签", "样本总数", "坏样本率", "LIFT值", "坏样本率", "LIFT值"]
    with BytesIO(client.get(url + "/files/report.xlsx").content) as stream:
        book = load_workbook(stream)
        assert book.active.freeze_panes == "A3"
        assert [c.value for c in book.active[3]] == list(row.values())
        assert book["普通表"]["A1"].value == "字段 / 名称" and book["普通表"].freeze_panes == "A2"
        book.close()
    assert path.read_bytes() == original


@pytest.mark.parametrize("existing", [False, True])
def test_explore_field_summary_keeps_grouped_headers_in_download_and_preview(jobs, existing):
    from hscredit.web.job_reports import write_result_workbook

    client, record = jobs
    groups = [("统计详情", ["特征名", "样本数"]), ("MOB1 / 30", ["IV", "KS"]), ("MOB6@30", ["IV", "KS"])]
    schema = [{"label": group, "children": [{"key": f"{group} / {name}", "label": name} for name in names]} for group, names in groups]
    keys = [child["key"] for group in schema for child in group["children"]]
    rows = [dict(reversed(list(zip(keys, [f"变量{i}", 100, 0.1, 0.2, 0.3, 0.4])))) for i in range(51)]
    tables = {"字段概况": rows, "普通表": [{"名称 / 备注": "原值"}]}
    result = {"tables": tables, "exploration": {"summary_columns": schema}}
    directory, url = record(["report.xlsx"], result, kind="explore")
    path = write_result_workbook(directory, {"tables": tables} if existing else result)
    original = path.read_bytes()
    route = url + "/workbooks/report.xlsx"
    page = client.get(route, params={"sheet": "字段概况"}).json()
    assert [(c["text"], c["colspan"]) for c in page["cells"] if c["row"] == 1] == [(g, 2) for g, _ in groups]
    assert page["rows"][1] == ["特征名", "样本数", "IV", "KS", "IV", "KS"]
    assert page["rows"][2] == ["变量0", "100", "0.1000", "20.00%", "0.3000", "40.00%"]
    assert {c["col"]: c["bar"]["to"] for c in page["cells"] if c["row"] == 3 and "bar" in c} == {4: 20, 6: 40}
    continuation = client.get(route, params={"sheet": "字段概况", "page": 2}).json()["header_context"]
    assert (continuation["first_row"], continuation["last_row"]) == (1, 2)
    with BytesIO(client.get(url + "/files/report.xlsx").content) as stream:
        book = load_workbook(stream)
        ws = book["字段概况"]
        assert {str(r) for r in ws.merged_cells.ranges} == {"A1:B1", "C1:D1", "E1:F1"}
        assert ws.freeze_panes == "A3" and ws.max_row == 53
        assert [c.value for c in ws[3]] == ["变量0", 100, 0.1, 0.2, 0.3, 0.4]
        assert {str(cf.sqref) for cf in ws.conditional_formatting if cf.rules[0].type == "dataBar"} == {"D3:D53", "F3:F53"}
        assert book["普通表"]["A1"].value == "名称 / 备注"
        book.close()
    assert path.read_bytes() == original


def test_summary_formats_only_metrics_and_keeps_raw_precision(jobs):
    from hscredit.web.job_reports import write_result_workbook

    client, record = jobs
    directory, url = record(["report.xlsx"], kind="explore")
    rows = [
        {"特征名": "评分", "样本数": 12345, "零值率": 0.0123, "重复率": 0.6, "IV": 0.132456789, "KS": 0.12789, "AUC": 0.653214, "平均值": 1.23456, "50%": 2.34567},
        {"特征名": "额度", "KS": 0.37},
        {"特征名": "类别", "KS": None},
    ]
    write_result_workbook(directory, {"tables": {"字段概况": rows, "普通表": [{"tasks": 1, "样本数": 12345, "50%": 2.34567}, {"tasks": 2}]}})
    page = client.get(url + "/workbooks/report.xlsx").json()
    assert page["rows"][1] == ["评分", "12,345", "1.23%", "60.00%", "0.1325", "12.79%", "0.6532", "1.2346", "2.3457"]
    cells = {c["row"]: c for c in page["cells"] if c["col"] == 6}
    assert cells[2]["fill"] == "#ffffff" and cells[3]["fill"] == "#e52dd0"
    assert page["rows"][3][5] == "" and "fill" not in cells.get(4, {})
    book = load_workbook(BytesIO(client.get(url + "/files/report.xlsx").content))
    assert [c.value for c in book["字段概况"][2]] == list(rows[0].values())
    assert not book["普通表"].conditional_formatting
    assert all(c.number_format == "General" for c in book["普通表"][2])
    book.close()


def test_summary_quantile_and_interval_columns_have_distinct_number_formats(jobs):
    from hscredit.web.job_reports import write_result_workbook

    client, record = jobs
    directory, url = record(["report.xlsx"], kind="explore")
    rows = [{"特征名": "评分", "Q0.5": 2.34567, "0.5%": 0.0123, "100%": 0.9877}]
    write_result_workbook(directory, {"tables": {"字段概况": rows}})
    page = client.get(url + "/workbooks/report.xlsx").json()
    assert page["rows"][1] == ["评分", "2.3457", "1.23%", "98.77%"]
    book = load_workbook(BytesIO(client.get(url + "/files/report.xlsx").content))
    assert [c.value for c in book["字段概况"][2]] == list(rows[0].values())
    book.close()


def test_legacy_model_ks_rows_and_prefixed_summary_keep_their_scope(jobs):
    client, record = jobs
    tables = {
        "模型 / 评估指标": [{"统计项": "KS", "训练集": 0.421, "测试集": 0.2}, {"统计项": "样本数", "训练集": 400, "测试集": 180}],
        "步骤 / 字段概况": [{"统计详情 / 特征名": "评分", "统计详情 / 样本数": 1500, "标签 / KS": 0.321}],
        "模型对比": [{"模型名称": "逻辑回归", "KS / 训练集": 0.41, "AUC / 训练集": 0.69}],
    }
    _, url = record([], {"tables": tables}, kind="model")
    book = load_workbook(BytesIO(client.get(url + "/files/report.xlsx").content))
    metrics, summary, comparison = book.worksheets
    assert [cell.value for cell in metrics[1]] == ["统计项", "训练集", "测试集"]
    assert [str(cf.sqref) for cf in metrics.conditional_formatting] == ["B2:C2"]
    assert metrics["B2"].number_format == "0.00%" and metrics["C3"].number_format == "General"
    assert summary["B2"].number_format == "#,##0" and summary["C2"].number_format == "0.00%"
    for sheet, address in [(summary, "C2"), (comparison, "B2")]:
        assert any(address in cf.sqref for cf in sheet.conditional_formatting)
        assert sheet[address].number_format == "0.00%"
    book.close()


@pytest.mark.parametrize("status", ["排队中", "运行中", "停止中", "已停止", "失败"])
def test_partial_workbooks_stay_private(jobs, status):
    client, record = jobs
    directory, url = record(["report.xlsx"], status=status)
    (directory / "report.xlsx").touch()
    for route in ("/files/report.xlsx", "/workbooks/report.xlsx", "/workbooks/report.xlsx/images/0?sheet=表"):
        assert client.get(url + route).status_code == 404
    assert client.get(url + "/workbooks/report.xlsx/images/0?sheet=表&thumbnail=true").status_code == 404


def test_workbook_page_carries_only_headers_for_a_continuing_table(jobs):
    from openpyxl.styles import Font

    client, record = jobs
    directory, url = record(["report.xlsx"])
    book = Workbook()
    sheet = book.active
    for row in (["订单", None, None, "金额", None], ["分箱", "坏样本率", None, "分箱", "坏样本率"]):
        sheet.append(row)
    sheet.merge_cells("A1:B1")
    sheet.merge_cells("D1:E1")
    for row in sheet.iter_rows(max_row=2):
        for cell in row:
            if cell.value:
                cell.font = Font(bold=True)
    for r in range(3, 53):
        sheet.append([r, 0.1, None, r, 0.2])
    sheet["A101"] = "下一章"
    book.save(directory / "report.xlsx")
    route = url + "/workbooks/report.xlsx"
    continuation = client.get(route, params={"page": 2}).json()["header_context"]
    assert (continuation["first_row"], continuation["last_row"]) == (1, 2)
    assert [c["text"] for c in continuation["cells"]] == ["订单", "金额", "分箱", "坏样本率", "分箱", "坏样本率"]
    assert client.get(route, params={"page": 3}).json()["header_context"] is None


def test_wide_window_keeps_matrix_rows_occupied_only_in_other_columns(jobs):
    from openpyxl.styles import Font

    client, record = jobs
    directory, url = record(["report.xlsx"])
    book = Workbook()
    ws = book.active
    ws["A50"], ws["BM50"] = "字段", "相关系数"
    ws["A50"].font = ws["BM50"].font = Font(bold=True)
    ws["A51"], ws["BM51"] = "甲", 1
    ws["A52"] = "乙"
    ws["BM53"] = 0.2
    ws["A55"] = "下一章"
    ws["A55"].font = Font(bold=True)
    book.save(directory / "report.xlsx")
    page = client.get(url + "/workbooks/report.xlsx", params={"page": 2, "first_col": 65}).json()
    assert page["data_rows"] == [51, 52, 53]
    assert [c["row"] for c in page["cells"]] == [51, 53]


def test_condition_preview_uses_entire_rule_range_and_raw_numbers(jobs):
    from openpyxl.formatting.rule import ColorScaleRule, DataBarRule

    client, record = jobs
    directory, url = record(["report.xlsx"])
    book = Workbook()
    sheet = book.active
    sheet["A1"], sheet["A51"], sheet["A52"] = 0, 0.25, 1
    sheet["A51"].number_format = "0%"
    sheet["B1"], sheet["B51"], sheet["B52"] = 1, 2, 3
    sheet["B53"] = 999
    sheet["C1"], sheet["C51"], sheet["C52"], sheet["C53"] = 0, 2, 10, 999
    sheet.conditional_formatting.add("C1 C51:C52", ColorScaleRule(start_type="min", start_color="000000", mid_type="percentile", mid_value=50, mid_color="FF0000", end_type="max", end_color="FFFFFF"))
    sheet.conditional_formatting.add("A1:A52", ColorScaleRule(start_type="min", start_color="000000", end_type="max", end_color="FFFFFF"))
    sheet.conditional_formatting.add("B1:B52", DataBarRule(start_type="min", end_type="max", color="336699"))
    book.save(directory / "report.xlsx")
    page = client.get(url + "/workbooks/report.xlsx?page=2").json()
    cells = {(c["row"], c["col"]): c for c in page["cells"]}
    assert cells[51, 1]["text"] == "25%"
    assert cells[51, 1]["fill"] == "#404040"
    assert cells[51, 2]["bar"] == {"from": 0, "to": 50, "color": "#336699"}
    assert "bar" not in cells[53, 2]
    assert cells[51, 3]["fill"] == "#ff0000"
    assert cells[52, 3]["fill"] == "#ffffff"
    assert "fill" not in cells[53, 3]


def test_task_report_exports_and_previews_scale_and_centered_bars(jobs):
    from hscredit.web.job_reports import write_result_workbook

    client, record = jobs
    directory, url = record(["report.xlsx"])
    write_result_workbook(directory, {"tables": {"指标": [{"特征名": "甲", "IV": 0.01, "坏账改善": -0.5}, {"特征名": "乙", "IV": 0.12, "坏账改善": 1}]}})
    page = client.get(url + "/workbooks/report.xlsx").json()
    cells = {(c["row"], c["col"]): c for c in page["cells"]}
    assert cells[2, 2]["fill"] != cells[3, 2]["fill"]
    assert cells[2, 3]["bar"]["from"] == 25
    assert cells[2, 3]["bar"]["to"] == cells[3, 3]["bar"]["from"] == 50
    assert cells[3, 3]["bar"]["to"] == 100
    assert cells[2, 3]["bar"]["color"] != cells[3, 3]["bar"]["color"]


def test_deep_page_reads_only_target_rows_and_preserves_cross_page_metadata(tmp_path, monkeypatch):
    from datetime import datetime

    from openpyxl.styles import Font
    from openpyxl.worksheet._reader import WorkSheetParser

    from hscredit.web.job_reports import workbook_page

    path = tmp_path / "长报告.xlsx"
    book = Workbook()
    sheet = book.active
    sheet.append(["字段", "样本数", "占比", "日期"])
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    for i in range(2, 2002):
        sheet.append(["变量名称" * 6 + str(i), i, i / 4000, datetime(2025, 1, 2)])
    sheet.merge_cells("A1999:A2001")
    sheet["C2001"].number_format = "0.00%"
    sheet["D2001"].number_format = "yyyy-mm-dd"
    sheet["B2201"] = "末页"
    book.save(path)
    book.close()

    parsed = []
    parse_row = WorkSheetParser.parse_row

    def count_rows(parser, row):
        parsed.append(int(row.get("r")))
        return parse_row(parser, row)

    monkeypatch.setattr(WorkSheetParser, "parse_row", count_rows)
    page = workbook_page(path, None, 41)
    assert page["rows"][0] == ["", "2001", "50.02%", "2025-01-02"]
    assert page["cells"][0]["text"] == "变量名称" * 6 + "1999"
    assert page["cells"][0]["merge"] == (1, 1999, 1, 2001)
    assert [c["text"] for c in page["header_context"]["cells"]] == ["字段", "样本数", "占比", "日期"]
    assert workbook_page(path, None, 43)["cells"] == []
    assert workbook_page(path, None, 45)["rows"] == [["", "末页", "", ""]]
    assert not set(parsed).intersection(range(51, 1951))

    # 同名文件原子替换后不能沿用旧的 XML 分页索引。
    replacement = Workbook()
    replacement.active["A2001"] = "新报告"
    replacement.save(path)
    replacement.close()
    assert workbook_page(path, None, 41)["rows"] == [["新报告"]]


def test_image_catalog_shared_by_reader_and_figures_but_not_replaced_books(tmp_path, monkeypatch):
    from hscredit.web import job_reports

    path = tmp_path / "图表.xlsx"
    png = tmp_path / "图.png"
    calls = []
    catalog = job_reports.sheet_images

    def count_catalog(book, sheet):
        calls.append(sheet.title)
        return catalog(book, sheet)

    monkeypatch.setattr(job_reports, "sheet_images", count_catalog)
    for n in (2, 3):
        book = Workbook()
        ws = book.active
        PillowImage.new("RGB", (4, n), "red").save(png)
        for i in range(n):
            ws.add_image(Image(png), f"C{1 + 50 * i}")
        book.save(path)
        book.close()
        for i in range(n):
            page = job_reports.workbook_page(path, ws.title, i + 1)
            assert page["image_count"] == n
            assert page["pictures"] == [{"row": 1 + 50 * i, "col": 3, "index": i}]
            assert job_reports.workbook_image(path, ws.title, i) == (png.read_bytes(), "image/png")
            with PillowImage.open(BytesIO(job_reports.image_thumbnail(path, ws.title, i))) as thumb:
                assert thumb.size == (4, n)
    assert calls == ["Sheet", "Sheet"]


def test_flow_workbook_indexes_outputs_without_duplicating_partitions(tmp_path):
    from hscredit.web.job_reports import write_result_workbook

    outputs = {
        "s": {"ports": {"out": {"step": "n1", "label": "取数", "summary": {"行数": 60}}}},
        "p": {"ports": {"train": {"step": "n2", "label": "训练集", "summary": {"行数": 40}}, "test": {"step": "n2", "label": "留出集", "summary": {"行数": 20}}, "out": {"step": "n2", "aggregate": True}}},
        "m": {"ports": {"out": {"step": "n3", "label": "=1+1", "summary": {"训练样本数": 40}, "files": ["model_n3.joblib"]}}},
    }
    book = load_workbook(write_result_workbook(tmp_path, {"node_outputs": outputs, "tables": {"分区": [{"行数": 60}]}}))
    try:
        assert book.sheetnames == ["节点结果总览", "分区"]
        overview = list(book.worksheets[0].values)
        assert [row[1] for row in overview[1:]] == ["取数", "训练集", "留出集", "=1+1"]
        assert overview[-1][2:] == ("训练样本数 40", None, "model_n3.joblib")
        assert book.worksheets[0]["B5"].data_type == "s"
        assert book.worksheets[1]["A2"].value == 60
    finally:
        book.close()
