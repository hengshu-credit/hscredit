"""逐行核对目标预览的原始缺失、灰区和处理后好坏样本。"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hscredit.web import create_app
from hscredit.web.targets import preview_counts


def check(row, total, missing, grey, excluded, bad):
    valid = total - excluded
    assert row["总样本数"] == total
    assert row["缺失样本数"] == missing
    assert row["灰样本数"] == grey
    assert row["剔除样本数"] == row["剔除样本"] == excluded
    assert row["有效样本数"] == row["有效样本"] == valid
    assert row["坏样本数"] == row["坏样本"] == bad
    assert row["好样本数"] == row["好样本"] == valid - bad
    if valid:
        assert row["坏样本率"] == pytest.approx(bad / valid)
    else:
        assert row["坏样本率"] is None


@pytest.mark.parametrize("op,grey,bad", [(">", 3, 1), (">=", 2, 2), ("<", 0, 4), ("<=", 0, 5)])
@pytest.mark.parametrize("policy", ["drop", "positive", "negative"])
@pytest.mark.parametrize("remove", [True, False])
def test_overdue_grey_and_missing_are_distinct(op, grey, bad, policy, remove):
    frame = pd.DataFrame({"逾期": [-2, 0, 1, 3, 7, 8, None]})
    options = dict(label_mode="overdue", overdue=["逾期"], dpds=[7, 7.0], overdue_operator=op, del_grey=remove, handle_missing_target=policy)
    (row,) = preview_counts(frame, options, detailed=True)
    check(row, 7, 1, grey, (grey if remove else 0) + int(policy == "drop"), bad + int(policy == "positive"))
    # 探索图和助手使用的简版结构仍保持原有键。
    (legacy,) = preview_counts(frame, options)
    assert legacy == {key: row[key] for key in ("标签", "有效样本", "好样本", "坏样本", "剔除样本", "坏样本率")}


def test_dictionary_and_vector_preview_preserves_order_and_original_missing(tmp_path):
    frame = pd.DataFrame({"天数": [0, 1, 2, -1, None]})
    target = {"原值": {"field": "天数"}, "比较": {"field": "天数", "operator": "!=", "value": 0}, "向量": [None, 2, 0, None, 1]}
    with TestClient(create_app(tmp_path)) as client:
        ds = client.app.state.workspace.add_dataset(frame, "字典")
        url = f"/api/datasets/{ds['id']}/target-preview?revision=1"
        body = {"target": target, "target_order": ["向量", "比较", "原值"], "del_grey": True, "handle_missing_target": "negative"}
        response = client.post(url, json=body)
        assert response.status_code == 200, response.text
        rows = response.json()
        assert [row["标签"] for row in rows] == body["target_order"]
        check(rows[0], 5, 2, 1, 1, 1)
        check(rows[1], 5, 1, 0, 0, 3)
        check(rows[2], 5, 1, 2, 2, 1)
        (manual,) = client.post(url, json={"target": {"纯向量": target["向量"]}}).json()
        check(manual, 5, 2, 1, 2, 1)
        assert client.post(url, json={**body, "handle_missing_target": "raise"}).status_code == 400
        assert client.get("/api/jobs").json() == []


def test_existing_binary_and_empty_labels(tmp_path):
    frame = pd.DataFrame({"状态": ["好", "坏", None, "好"], "空": [np.nan] * 4})
    with TestClient(create_app(tmp_path)) as client:
        ds = client.app.state.workspace.add_dataset(frame, "状态")
        url = f"/api/datasets/{ds['id']}/target-preview"
        body = {"targets": ["状态", "空"], "positive_labels": {"状态": "坏"}}
        first, empty = client.post(url, json=body).json()
        check(first, 4, 1, 0, 1, 1)
        check(empty, 4, 4, 0, 4, 0)
        first, empty = client.post(url, json={**body, "handle_missing_target": "positive"}).json()
        check(first, 4, 1, 0, 0, 2)
        check(empty, 4, 4, 0, 0, 4)
        assert client.post(url, json={**body, "handle_missing_target": "raise"}).status_code == 400


def test_overdue_preview_counts_match_source_rows(tmp_path):
    path = Path(__file__).resolve().parents[2] / "examples" / "hscredit_yyp.xlsx"
    frame = pd.read_excel(path, usecols=["MOB1"]) if path.exists() else pd.DataFrame({"MOB1": [-1, 0, 1, 3, 5, 7, 8, None]})
    with TestClient(create_app(tmp_path)) as client:
        ds = client.app.state.workspace.add_dataset(frame, "逾期")
        response = client.post(f"/api/datasets/{ds['id']}/target-preview", json={"tag": "MOB1", "operator": ">", "dpd": [7, 3, 0], "del_grey": True})
        assert response.status_code == 200, response.text
        assert [row["标签"] for row in response.json()] == ["MOB1_7+", "MOB1_3+", "MOB1_0+"]
        days = frame["MOB1"]
        for row, limit in zip(response.json(), [7, 3, 0]):
            grey = ((days > 0) & (days <= limit)).sum()
            check(row, len(frame), days.isna().sum(), grey, days.isna().sum() + grey, (days > limit).sum())
