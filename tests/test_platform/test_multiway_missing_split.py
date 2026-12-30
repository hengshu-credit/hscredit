"""多叉树的节点缺失分裂、类别范围及自动续分。"""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hscredit.web import create_app
from hscredit.web.tree_preview import tree_preview
from hscredit.web.workflows import apply_tree_edits, fit_tree


def fit(frame, edits, minimum=None):
    return fit_tree(
        frame,
        [field for field in frame if field != "标签"],
        "标签",
        mode="multiway",
        depth=3,
        minimum=minimum or len(frame),
        seed=42,
        edits=edits,
        options={"criterion": "gini", "min_samples_split": 2},
    )


@pytest.mark.parametrize(
    "values,expected",
    [
        ([1.0, None, 3.0, 4.0, 5.0, 6.0], {"thresholds": []}),
        (["甲", None, "乙", "丙", "丁", "戊"], {"category_groups": [["甲", "乙"]]}),
        (pd.Series([True, None, True, False, True, True], dtype="boolean"), {"category_groups": [[True]]}),
    ],
)
def test_multiway_missing_only_uses_current_rows_and_routes_unseen_nonmissing(values, expected):
    frame = pd.DataFrame({"分群": [0, 0, 0, 1, 1, 1], "字段": values, "标签": [0, 1, 1, 1, 0, 0]})
    frame.index = range(20, 26)
    parent = {"node": 0, "feature": "分群", "thresholds": [0], "missing_branch": 0}
    edit = {"node": 1, "feature": "字段", "split_mode": "missing"}
    tree = fit(frame, [parent, edit])
    graph = tree_preview(tree, "multiway")
    node = next(card for card in graph["nodes"] if card["node_id"] == 1)
    assert node["missing_only"] is True
    assert node["split"] == {"feature": "字段", "missing_separate": True, **expected}
    assert node["missing_count"] == 1
    assert [edge["label"] for edge in graph["edges"] if edge["source"] == 1] == ["非缺失", "缺失"]
    # 将兄弟节点的非缺失类别也传入当前节点。新类别走非缺失支，缺失样本单列。
    probe = frame.assign(分群=0)
    for model in (tree, fit(frame, [parent, {"node": 1, **node["split"]}])):
        left, right = model.nodes_[1].children
        assert model.apply(frame).tolist() == [left, right, left, 2, 2, 2]
        assert model.apply(probe).tolist() == [left, right, left, left, left, left]
        for rule in model.get_rules():
            key = int(rule.name.rsplit("_N", 1)[1])
            assert rule.predict(probe).tolist() == (model.apply(probe) == key).tolist()
    with pytest.raises(ValueError, match="当前节点"):
        apply_tree_edits(tree, frame, "multiway", [{**edit, "node": 2}])
    with pytest.raises(ValueError, match="当前节点"):
        apply_tree_edits(tree, frame, "multiway", [{**edit, "node": right}])


@pytest.mark.parametrize(
    "edit",
    [
        {"feature": "分数", "thresholds": [1, None, 2]},
        {"feature": "渠道", "category_groups": [["甲", None], ["乙", "丙"]]},
        {"feature": "分数", "split_mode": "missing"},
        {"feature": "渠道", "split_mode": "missing"},
        {"feature": "渠道", "split_mode": "feature"},
    ],
)
def test_growth_after_missing_or_ordinary_split_is_optional(edit):
    labels = [0] * 4 + [1] * 4
    frame = pd.DataFrame({"分数": [1, 2, None, 3] * 20, "渠道": ["甲", "乙", None, "丙"] * 20, "细分": labels * 10, "标签": labels * 10})
    split = {"node": 0, **edit}
    stopped = fit(frame, [split], minimum=2)
    grown = fit(frame, [{**split, "grow": True}], minimum=2)
    assert all(not stopped.nodes_[child].children for child in stopped.nodes_[0].children)
    assert all(grown.nodes_[child].feature == "细分" for child in grown.nodes_[0].children)
    assert grown.predict(frame).tolist() == frame["标签"].tolist()
    if "thresholds" in edit:
        assert stopped.nodes_[0].missing_branch == 1
    if "category_groups" in edit:
        assert stopped.nodes_[0].missing_branch == 0


def test_missing_only_badge_respects_existing_empty_or_reversed_missing_branch():
    frame = pd.DataFrame({"分数": [1, 2, 3, 4], "渠道": ["甲", "乙", None, "甲"], "标签": [0, 1, 1, 0]})
    for settings in ({"feature": "分数", "thresholds": [], "missing_separate": True}, {"feature": "渠道", "category_groups": [[None], ["甲", "乙"]]}):
        graph = tree_preview(fit(frame, [{"node": 0, **settings}]), "multiway")
        root = graph["nodes"][0]
        assert not root.get("missing_only")
        assert graph["edges"][0 if "category_groups" in settings else 1]["label"] == "缺失"


@pytest.mark.parametrize("choice", ["auto", "thresholds"])
def test_automatic_and_revised_cuts_can_grow_on_both_sides(choice):
    frame = pd.DataFrame({"甲": [0, 0, 1, 1] * 20, "乙": [0, 1, 0, 1] * 20, "标签": [0, 1, 1, 0] * 20})
    edit = {"node": 0, "split_mode": choice, "grow": True}
    edits = []
    if choice == "thresholds":
        edits.append({"node": 0, "feature": "甲", "thresholds": [0]})
        edit["thresholds"] = [0.5]
    model = fit(frame, [*edits, edit], minimum=2)
    assert all(model.nodes_[child].children for child in model.nodes_[0].children)
    assert model.predict(frame).tolist() == frame["标签"].tolist()


def test_missing_only_validation_and_preview_without_a_job(tmp_path):
    frame = pd.DataFrame({"分数": [1, 2, 3, None] * 20, "标签": [0, 1, 0, 1] * 20})
    with TestClient(create_app(tmp_path)) as client:
        dataset = client.app.state.workspace.add_dataset(frame, "样本")
        edit = {"node": 0, "feature": "分数", "split_mode": "missing"}
        options = dict(kind="strategy", workflow=True, strategy_mode="multiway", dataset_id=dataset["id"], features=["分数"], target="标签", tree_edits=[edit])
        result = client.post("/api/strategy-preview", json=options)
        assert result.status_code == 200, result.text
        assert [row["样本总数"] for row in result.json()["rows"]] == [60, 20]
        for invalid in [{"feature": ""}, {"feature": "标签"}, {"thresholds": []}, {"category_groups": [["甲"]]}, {"missing_branch": 1}, {"missing_separate": True}, {"grow": 1}]:
            options["tree_edits"] = [{**edit, **invalid}]
            assert client.post("/api/strategy-preview", json=options).status_code == 400
        assert client.get("/api/jobs").json() == []
