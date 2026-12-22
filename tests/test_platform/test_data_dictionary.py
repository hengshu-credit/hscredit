"""验证数据字典预览、版本持久化与数据资产隔离。"""

import io
import json
from urllib.parse import unquote

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook, load_workbook

from hscredit.web import create_app
from hscredit.web.storage import Workspace
from tests.test_platform import test_database_import
from tests.test_platform.test_subset_versions import binding, configuration

source = test_database_import.source
ENTRY = {"field": "age_year", "name": "授信年龄", "description": "授信时年龄", "unit": "岁"}


def update(*entries, revision=1, version=0):
    return {"entries": entries, "expected_revision": revision, "expected_dictionary_revision": version}


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path)) as session:
        yield session


def test_saved_dictionary_survives_restart_without_touching_data(tmp_path):
    frame = pd.DataFrame({"age_year": [20, 30], "loan_amt": [300, 400]})
    with TestClient(create_app(tmp_path)) as client:
        workspace = client.app.state.workspace
        meta = workspace.add_dataset(frame, "客户")
        url = "/api/datasets/" + meta["id"]
        path = url + "/dictionary"
        assert client.get(path).json() == {"revision": 1, "dictionary_revision": 0, "dictionary": []}
        assert client.put(path, json=update(ENTRY)).json() == {"dictionary_revision": 1, "dictionary": [ENTRY]}
        assert client.put(path, json=update()).status_code == 409
        assert client.put(path, json=update(ENTRY, version=1, revision=2)).status_code == 409
        client.patch(url, json={"name": "改名后"})
        copy = client.post(url + "/copy", json={"expected_revision": 1}).json()
        assert copy["dictionary"] == [ENTRY]
        assert client.put("/api/datasets/" + copy["id"] + "/dictionary", json=update()).status_code == 200
    with TestClient(create_app(tmp_path)) as client:
        persisted = client.get(url).json()
        assert persisted["name"] == "改名后" and persisted["revision"] == 1 and persisted["history"] == []
        assert persisted["dictionary"] == [ENTRY]
        assert client.get(url + "/preview").json()["rows"] == frame.to_dict("records")
        assert client.get(path).json()["dictionary"] == [ENTRY]
        assert client.put(path, json=update(version=1)).json()["dictionary"] == []
        assert client.get(path).json()["dictionary_revision"] == 2


def test_invalid_updates_do_not_change_dictionary(client):
    ws = client.app.state.workspace
    dataset = ws.add_dataset(pd.DataFrame({"age_year": [30]}), "原表")
    path = "/api/datasets/" + dataset["id"] + "/dictionary"
    for entries in ([ENTRY, ENTRY], [dict(ENTRY, field="不存在")], [dict(ENTRY, name="  ")]):
        assert client.put(path, json=update(*entries)).status_code == 400
    for invalid in (dict(ENTRY, sql="select 1"), dict(ENTRY, unit="元" * 501), dict(ENTRY, name=None)):
        assert client.put(path, json=update(invalid)).status_code == 422
    assert client.get(path).json()["dictionary_revision"] == 0
    graph = client.post("/api/datasets/graph/demo").json()
    assert client.put("/api/datasets/" + graph["id"] + "/dictionary", json=update()).status_code == 400
    assert client.post("/api/datasets/" + graph["id"] + "/dictionary/export", json={}).status_code == 400


@pytest.mark.parametrize("template", [False, True])
def test_styled_dictionary_export_and_reimport(client, template):
    ws = client.app.state.workspace
    fields = ["001", "age_year", "未填写", "=1+2"]
    data = ws.add_dataset(pd.DataFrame([[1, 2, 3, 4]], columns=fields), "现金贷")
    path = "/api/datasets/" + data["id"] + "/dictionary"
    assert client.put(path, json=update(ENTRY)).status_code == 200
    description = "很长的业务说明，" * 18
    draft = [dict(ENTRY, name="年龄草稿", description=description), {"field": "001", "name": "客户编码", "unit": "001"}, {"field": "=1+2", "name": "", "description": "=SUM(A2:A3)", "unit": "#N/A"}]
    response = client.post(path + "/export", json={"revision": 1, "template": template, "entries": draft})
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    title = "字典模板" if template else "数据字典"
    assert unquote(response.headers["content-disposition"]) == f"attachment; filename*=UTF-8''现金贷-{title}.xlsx"
    book = load_workbook(io.BytesIO(response.content))
    assert book.sheetnames == [title]
    sheet = book.active
    headers = ["字段名", "中文名称", "业务说明", "单位 / 取值"]
    assert [cell.value for cell in sheet[1]] == headers
    assert sheet.freeze_panes == "B2" and sheet.auto_filter.ref == "A1:D5"
    assert sheet.sheet_format.defaultRowHeight == 26 and sheet.sheet_format.customHeight
    assert all(row.height is None for row in sheet.row_dimensions.values())
    assert sheet["A1"].font.bold and sheet["A1"].fill.patternType == "solid"
    assert sheet["A2"].fill != sheet["A3"].fill
    assert sheet["C3"].alignment.wrap_text and sheet.column_dimensions["C"].width >= 40
    assert all(c.number_format == "@" and c.data_type not in {"e", "f"} for row in sheet.iter_rows(min_row=2) for c in row)
    expected = [[name, "", "", ""] for name in fields]
    if not template:
        expected[0][1:] = ["客户编码", "", "001"]
        expected[1][1:] = ["年龄草稿", description, "岁"]
        expected[3][1:] = ["", "=SUM(A2:A3)", "#N/A"]
    book.close()
    imported = client.post("/api/datasets/dictionary/file", files={"file": ("字典.xlsx", response.content)})
    assert imported.json() == {"headers": headers, "rows": expected, "sheets": [title], "sheet": title}
    assert client.get(path).json() == {"revision": 1, "dictionary_revision": 1, "dictionary": [ENTRY]}
    assert not list(ws.root.rglob("*.xlsx"))


def test_dictionary_export_defaults_and_validation(client):
    ws = client.app.state.workspace
    data = ws.add_dataset(pd.DataFrame({"age_year": [25]}), "样本")
    path = "/api/datasets/" + data["id"] + "/dictionary"
    client.put(path, json=update(ENTRY)).raise_for_status()
    for payload, expected in [({}, "授信年龄"), ({"entries": []}, None), ({"template": True}, None)]:
        response = client.post(path + "/export", json=payload)
        book = load_workbook(io.BytesIO(response.content))
        assert book.active["B2"].value == expected
        book.close()
    for payload in [{"revision": 2}, {"entries": [ENTRY, ENTRY]}, {"entries": [dict(ENTRY, field="未注册")]}, {"entries": [dict(ENTRY, description="控制\x01字符")]}]:
        assert client.post(path + "/export", json=payload).status_code == 400


def test_versions_subsets_and_processing_keep_own_annotations(client, tmp_path):
    ws = client.app.state.workspace
    frame = pd.DataFrame({"age_year": range(60), "loan_amt": range(60)})
    identifier = ws.add_dataset(frame, "源")["id"]
    path = "/api/datasets/" + identifier
    assert client.put(path + "/dictionary", json=update(ENTRY)).status_code == 200
    train, test = client.post(path + "/split/apply", json=configuration(10)).json()["datasets"]
    assert train["dictionary"] == test["dictionary"] == [ENTRY]
    other = dict(ENTRY, name="训练年龄")
    assert client.put("/api/datasets/" + train["id"] + "/dictionary", json=update(other)).status_code == 200
    assert Workspace(tmp_path).get("datasets", train["id"])["dictionary"] == [other]
    new_train, _ = client.post(path + "/split/apply", params=binding(train), json=configuration(11)).json()["datasets"]
    assert new_train["dictionary"] == [other] and new_train["id"] == train["id"]
    assert client.get(path).json()["dictionary"] == [ENTRY]
    ws.replace_dataset(identifier, frame.assign(x=0), expected_revision=1, processing={"description": "新增"})
    assert client.put(path + "/dictionary", json=update(other, revision=2)).status_code == 200
    ws.replace_dataset(identifier, frame[["loan_amt"]], expected_revision=2, processing={"description": "移除"})
    assert ws.dataset_version(identifier, 1)["dictionary"] == [ENTRY]
    assert ws.dataset_version(identifier, 2)["dictionary"] == [other]
    assert ws.dataset_version(identifier)["dictionary"] == []
    assert client.post(path + "/processing/restore", json={"revision": 1, "expected_revision": 3}).json()["dictionary"] == [ENTRY]


def test_file_table_and_paste_preserve_identifiers(client):
    path = "/api/datasets/dictionary/file"
    contents = "字段名,中文名称,说明\n001,客户,NA\n002,订单,空".encode("gb18030")
    response = client.post(path, files={"file": ("字典.csv", contents)}, data={"encoding": "gb18030"})
    assert response.json()["rows"][0] == ["001", "客户", "NA"]
    assert client.post(path, files={"file": ("字典.csv", contents)}).status_code == 400
    book = Workbook()
    book.active.append(["field", "label"])
    book.active.append(["a", "甲"])
    second = book.create_sheet("业务")
    second.append(["字段名", "中文名称"])
    second.append(["b", "乙"])
    buf = io.BytesIO()
    book.save(buf)
    files = {"file": ("字段.xlsx", buf.getvalue())}
    assert client.post(path, files=files).json()["sheets"] == ["Sheet", "业务"]
    assert client.post(path, files=files, data={"sheet": "业务"}).json()["rows"] == [["b", "乙"]]
    assert client.post(path, files=files, data={"sheet": "错误"}).status_code == 400
    book.create_sheet("封面", 0).append(["数据说明"])
    buf = io.BytesIO()
    book.save(buf)
    files = {"file": ("含封面.xlsx", buf.getvalue())}
    cover = client.post(path, files=files).json()
    assert cover["sheets"] == ["封面", "Sheet", "业务"] and cover["error"]
    assert client.post(path, files=files, data={"sheet": "业务"}).json()["rows"] == [["b", "乙"]]
    assert client.post(path, files={"file": ("错误.csv", b"x,x\n1,2")}).status_code == 400
    for header in ("字段名\t中文名称\n", ""):
        result = client.post("/api/datasets/dictionary/parse", json={"format": "paste", "text": header + "a\t甲\nb\t乙"})
        assert result.json()["rows"] == [["a", "甲"], ["b", "乙"]]
    assert client.get("/api/datasets").json() == []


def test_large_dictionary_csv_preserves_all_rows_and_multiline_cells(client):
    description = "字段说明" * 45
    csv = '字段名,中文名称,业务说明\r\n001,年龄,"第一行\r\n第二行"\r\n' + "".join(f"x{i},名称,{description}\r\n" for i in range(10_000))
    content = csv.encode("utf-8-sig")
    assert len(content) > 5 * 1024**2
    response = client.post("/api/datasets/dictionary/file", files={"file": ("大字典.csv", content)})
    assert response.status_code == 200
    rows = response.json()["rows"]
    assert len(rows) == 10_001
    assert rows[0] == ["001", "年龄", "第一行\r\n第二行"]
    assert rows[-1] == ["x9999", "名称", description]


def test_large_dictionary_literal_file_and_editor(client):
    text = '{"age_year":"授信年龄"}' + " " * (5 * 1024**2)
    expected = [["age_year", "授信年龄", "", ""]]
    assert client.post("/api/datasets/dictionary/file", files={"file": ("大字典.json", text.encode())}).json()["rows"] == expected
    assert client.post("/api/datasets/dictionary/parse", json={"text": text}).json()["rows"] == expected


@pytest.mark.parametrize("text", ['{"a":"甲","b":{"name":"乙","desc":"说明","unit":"天"}}', "{'a':'甲','b':{'中文名称':'乙','业务说明':'说明','单位':'天'},}", "mapping = dict(a='甲', b=dict(label='乙', description='说明', unit='天'))"])
def test_json_python_and_files(client, text):
    expected = [["a", "甲", "", ""], ["b", "乙", "说明", "天"]]
    assert client.post("/api/datasets/dictionary/parse", json={"text": text}).json()["rows"] == expected
    assert client.post("/api/datasets/dictionary/file", files={"file": ("字段.dict", text.encode("utf-8-sig"))}).json()["rows"] == expected


def test_literal_and_list_validation(client):
    url = "/api/datasets/dictionary/parse"
    for invalid in ("{}", "{'x':'甲', 'x':'乙'}", '{"x":"甲","x":"乙"}', "dict(a=func())", "2+3", "data = {}; data.clear()", "['a']", "{", "{'a': None}"):
        assert client.post(url, json={"text": invalid}).status_code == 400
    rows = [{"field": "age", "label": "年龄"}, {"field": "p", "label": "地区", "unit": "省"}]
    assert client.post(url, json={"text": json.dumps(rows)}).json() == {"headers": ["field", "label", "unit"], "rows": [["age", "年龄", ""], ["p", "地区", "省"]]}
    assert client.post(url, json={"text": "{'x':{'name':'渠道','values':{1:'门店', 2:'官网'}}}"}).json()["rows"][0][-1] == "1=门店，2=官网"


def test_dictionary_database_query_is_read_only_and_does_not_import(source, tmp_path):
    client, driver, body = source
    body.pop("name")
    path = "/api/datasets/dictionary/database"
    assert client.post(path, json=dict(body, sql="DELETE FROM loans")).status_code == 400
    assert not driver.cursors
    driver.columns, driver.rows = ["field_name", "label", "unit"], [("age_year", "年龄", "岁"), ("code", "编码", None)]
    response = client.post(path, json=body)
    assert response.json() == {"headers": driver.columns, "rows": [["age_year", "年龄", "岁"], ["code", "编码", ""]]}
    assert driver.pool_closed and all(c.closed for c in driver.cursors)
    assert not list(tmp_path.rglob("metadata.json"))
    assert body["password"] not in response.text and body["sql"] not in response.text
    driver.columns = [str(i) for i in range(81)]
    driver.rows = [tuple(range(81))]
    assert client.post(path, json=body).status_code == 400
