"""通过真实数据集接口核对目标变量继承、独立覆盖、持久化及并发冲突。"""

from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from hscredit.web import create_app

LABELS = {"targets": ["FPD", "复贷"], "positive_labels": {"FPD": 1, "复贷": 0}, "primary_index": 1}
OVERDUE = {"label_mode": "overdue", "overdue": ["MOB1"], "dpds": [7, 3, 0], "overdue_operator": ">=", "del_grey": True, "primary_index": 1}
DICTIONARY = {
    "target": {"长逾期": {"field": "MOB1", "operator": ">", "value": 7}, "首期": {"field": "FPD", "operator": "==", "value": 1}},
    "target_order": ["首期", "长逾期"],
    "primary_index": 1,
    "handle_missing_target": "negative",
}


def upload(client, frame, name):
    response = client.post("/api/datasets", files={"file": ("sample.csv", frame.to_csv(index=False).encode("utf-8-sig"), "text/csv")}, data={"name": name})
    assert response.status_code == 200, response.text
    return response.json()["id"]


def catalog(client):
    response = client.get("/api/datasets")
    assert response.status_code == 200, response.text
    return {row["id"]: row for row in response.json()}


def save(client, identifier, definition, *, descendants=False):
    before = catalog(client)
    previous = before[identifier]
    version = previous["target_revision"]
    response = client.put(
        f"/api/datasets/{identifier}/target",
        json={"expected_revision": previous["revision"], "expected_target_revision": version, "definition": definition, "apply_to_children": descendants},
    )
    assert response.status_code == 200, response.text
    after = catalog(client)
    assert response.json()["target_revision"] == after[identifier]["target_revision"] == version + 1
    assert {key: (row["revision"], row["rows"]) for key, row in after.items()} == {key: (row["revision"], row["rows"]) for key, row in before.items()}
    return after


def check(item, source, definition):
    assert item.get("target_source_id") == source
    if definition is None:
        assert item.get("target_definition") is None
    else:
        assert {key: item["target_definition"][key] for key in definition} == definition


def split(first, second):
    parts = [{"name": "第一组", "ratio": 0.5}, {"name": "第二组", "ratio": 0.5}]
    return {"type": "split", "config": {"method": "random", "parts": parts, "random_state": 17}, "children": [first, second]}


def test_nested_targets_follow_nearest_ancestor_and_survive_reopen(tmp_path):
    path = Path(__file__).resolve().parents[2] / "examples" / "hscredit_yyp.xlsx"
    if path.exists():
        frame = pd.read_excel(path, usecols=["FPD", "MOB1"])
    else:
        frame = pd.DataFrame({"FPD": [0, 1] * 200, "MOB1": [0, 1, 3, 9, 16] * 80})
    frame["复贷"] = (frame.index % 3 == 0).astype(int)
    with TestClient(create_app(tmp_path)) as client:
        root = upload(client, frame, "主样本")
        other = upload(client, frame, "其他样本")
        initial = catalog(client)
        assert initial[root]["target_revision"] == 0
        check(initial[root], None, None)
        save(client, root, LABELS)

        train, test, oot, hold = ({"type": "dataset", "name": name} for name in ("训练", "测试", "跨期", "留出"))
        tree = split(split(split(train, test), oot), hold)
        saved = client.post(f"/api/datasets/{root}/split-tree/apply", json={"expected_revision": 1, "tree": tree})
        assert saved.status_code == 200, saved.text
        train, test, oot, hold = [row["id"] for row in saved.json()["datasets"]]
        items = catalog(client)
        groups = {tuple(row["group_path"]): key for key, row in items.items() if "group_path" in row}
        group, inner = groups[(0,)], groups[(0, 0)]
        parents = {group: root, inner: group, train: inner, test: inner, oot: group, hold: root}
        assert {key: items[key]["target_parent_id"] for key in parents} == parents
        for key in parents:
            check(items[key], root, LABELS)
        for key in (root, inner, train):
            check(client.get(f"/api/datasets/{key}?revision=1").json(), root, LABELS)

        save(client, group, OVERDUE)
        save(client, train, DICTIONARY)
        items = save(client, root, DICTIONARY)
        for key in (group, inner, test, oot):
            check(items[key], group, OVERDUE)
        check(items[hold], root, DICTIONARY)
        check(items[train], train, DICTIONARY)
        check(client.get(f"/api/datasets/{train}").json(), train, DICTIONARY)
        check(items[other], None, None)
        assert items[other]["target_revision"] == 0
        assert {items[key]["target_revision"] for key in parents} == {items[root]["target_revision"]}

    with TestClient(create_app(tmp_path)) as client:
        restored = catalog(client)
        check(restored[train], train, DICTIONARY)
        check(restored[test], group, OVERDUE)
        assert restored[train]["target_revision"] == items[root]["target_revision"]
        cleared = save(client, train, None)
        check(cleared[train], group, OVERDUE)

        # 只重置所选分支的后代，之后它们应自动跟随该分支的下一次变更。
        save(client, inner, DICTIONARY)
        save(client, train, OVERDUE)
        applied = save(client, group, LABELS, descendants=True)
        for key in (inner, train, test, oot):
            check(applied[key], group, LABELS)
        check(applied[hold], root, DICTIONARY)
        applied = save(client, group, OVERDUE)
        check(applied[train], group, OVERDUE)
        applied = save(client, root, LABELS, descendants=True)
        for key in parents:
            check(applied[key], root, LABELS)
        check(applied[other], None, None)
        save(client, test, OVERDUE)
        cleared = save(client, root, None, descendants=True)
        for key in (root, *parents):
            check(cleared[key], None, None)
        assert client.get("/api/jobs").json() == []


def test_stale_requests_and_invalid_definitions_leave_targets_unchanged(tmp_path):
    frame = pd.DataFrame({"FPD": [0, 1] * 60, "复贷": [1, 1, 0] * 40, "MOB1": [0, 2, 6, 8] * 30})
    with TestClient(create_app(tmp_path)) as client:
        root = upload(client, frame, "原始")
        items = save(client, root, OVERDUE)
        url = f"/api/datasets/{root}/target"
        request = {"expected_revision": 1, "expected_target_revision": items[root]["target_revision"], "definition": LABELS, "apply_to_children": False}
        assert client.put(url, json={**request, "expected_revision": 2}).status_code == 409
        for definition in (
            {"targets": ["不存在"]},
            {"target": {"字典": {"field": "不存在"}}},
            {"label_mode": "overdue", "overdue": ["不存在"], "dpds": [7]},
            {"targets": ["FPD"], "primary_index": 1},
            {"targets": ["FPD"], "positive_labels": {"FPD": 3}},
        ):
            response = client.put(url, json={**request, "definition": definition})
            assert response.status_code == 400, response.text
        # 逐行向量可临时预览，但数据集定义必须能在任意子集重新计算。
        vector = {"target": {"行向量": frame["FPD"].tolist()}}
        assert client.put(url, json={**request, "definition": vector}).status_code == 422
        current = catalog(client)
        assert current[root]["target_revision"] == request["expected_target_revision"]
        check(current[root], root, OVERDUE)

        tree = split({"type": "dataset", "name": "训练"}, {"type": "dataset", "name": "测试"})
        response = client.post(f"/api/datasets/{root}/split-tree/apply", json={"expected_revision": 1, "tree": tree})
        assert response.status_code == 200, response.text
        child = response.json()["datasets"][0]["id"]
        request["expected_target_revision"] = catalog(client)[root]["target_revision"]
        changed = save(client, child, DICTIONARY)
        assert client.put(url, json={**request, "apply_to_children": True}).status_code == 409
        current = catalog(client)
        assert current[root]["target_revision"] == changed[child]["target_revision"]
        check(current[child], child, DICTIONARY)
        check(current[root], root, OVERDUE)
