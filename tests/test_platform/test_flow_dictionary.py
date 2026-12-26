"""核对画布字段字典的来源、投影、报告及回放。"""

import runpy
from contextlib import closing

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from hscredit.web import flow_operators as ops
from hscredit.web import flow_selectors
from hscredit.web.dictionary_labels import attach_dictionary, dictionary_entries, feature_map
from hscredit.web.flow import run_flow
from hscredit.web.storage import Workspace


def workbook_text(path):
    with closing(load_workbook(path, read_only=True, data_only=True)) as book:
        return "\n".join(str(value) for sheet in book for row in sheet.values for value in row if value is not None)


def sample():
    rng = np.random.RandomState(42)
    x = rng.normal(size=180)
    return pd.DataFrame({"x": x, "y": (x + rng.normal(size=len(x)) > 0).astype(int)})


def test_join_and_selection_keep_field_meanings_in_reports_only(tmp_path):
    left = attach_dictionary(pd.DataFrame({"id": [1, 2], "x": [2, 3]}), {"id": "编号", "x": "申请分"})
    right = attach_dictionary(
        pd.DataFrame({"id": [1, 2], "x": [0.1, 0.4], "z": [0, 0]}),
        {"id": "右键", "x": {"field": "x", "name": "贷后分", "description": "后验说明"}, "z": "常数"},
    )
    joined = ops.merge_frames(left, right, on="id", suffixes=("_1", "_2"))
    assert feature_map(joined) == {"id": "编号", "x_1": "申请分", "x_2": "贷后分", "z": "常数"}
    assert dictionary_entries(joined, ["x_2"])[0]["description"] == "后验说明"
    assert feature_map(ops.concat_frames(left, right, join="inner")) == {"id": "编号", "x": "申请分"}
    selected = flow_selectors.fit_selector(joined, method="VarianceSelector")
    _, details, files = flow_selectors.save_selection(selected, tmp_path, "f", terminal=True)
    assert "z" not in feature_map(selected.out)
    assert set(details.loc[details["特征"] == "z", "字段含义"]) == {"常数"}
    assert "贷后分" in pd.read_csv(tmp_path / files[0])["字段含义"].values
    assert "_hs_dictionary" not in pd.read_parquet(tmp_path / files[1]).attrs
    assert feature_map(selected.out)["x_1"] == "申请分"


def test_batch_report_replay_keeps_dictionary_after_source_refresh(tmp_path, monkeypatch):
    workspace = Workspace(tmp_path / "workspace")
    frame = sample()
    asset = workspace.add_dataset(frame, "样本")
    workspace.save_dictionary(asset["id"], [{"field": "x", "name": "信用分"}], expected_revision=1, expected_dictionary_revision=0)
    graph = {
        "nodes": [
            dict(id="src", op="pandas_frame", params={"dataset_id": asset["id"]}, x=0, y=0),
            dict(id="label", op="label_definition", params={"target": "y"}, x=1, y=0),
            dict(id="batch", op="feature_batch_report", params={"features": ["x"], "pictures": []}, x=2, y=0),
        ],
        "edges": [
            dict(source="src", target="label"),
            dict(source="label", source_port="data", target="batch", target_port="sample_1"),
        ],
    }
    config = dict(dataset_id=asset["id"], dataset_revision=1, flow_graph=graph)
    result = run_flow(workspace, config, tmp_path, lambda *_: None)
    report = result["node_outputs"]["batch"]["files"][0]
    assert "信用分" in workbook_text(tmp_path / report)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    monkeypatch.setenv("HSCREDIT_FLOW_REFRESH", "1")
    replay = runpy.run_path(str(tmp_path / "flow.py"), init_globals={"df": frame})["output"]
    assert "信用分" in workbook_text(replay / report)


def test_rule_reports_follow_each_sample_and_explicit_field_overrides(tmp_path):
    frame = sample()
    train = attach_dictionary(frame.iloc[:120].copy(), {"x": "训练分"})
    test = attach_dictionary(frame.iloc[120:].copy(), {"x": "验证分"})
    samples = ops.define_labels(train, test, target="y")
    rules = ops.mine_rules(samples, options={"feature_map": {"x": "手工含义"}}, top_n=1)
    strategy = ops.combine_rules(rules)
    report = ops.evaluate_report(strategy, tmp_path, "rule")
    assert "手工含义" in workbook_text(tmp_path / "report_rule.xlsx")
    assert any("手工含义" in row.values() for row in report["评估集 / 组合命中"])
    assert "x" in rules.items[0].expr and "手工含义" not in rules.items[0].expr
    tree = ops.mine_tree_rules(samples, max_depth=1, min_samples_leaf=5)["all"]
    tables = ops.comparison_report(tree, samples.train, samples.test, directory=tmp_path, name="tree", input_names=["树", "训练", "验证"])
    for table in ("逐规则评估", "树节点评估"):
        assert {(row["评估样本"], row["字段含义"]) for row in tables[table] if row["字段含义"]} == {
            ("训练", "训练分"),
            ("验证", "验证分"),
        }
    plain = ops.label_definition(frame.iloc[:120], target="y")
    tree = ops.mine_tree_rules(plain, max_depth=1, min_samples_leaf=5)["all"]
    mixed = ops.comparison_report(tree, plain, samples.test, directory=tmp_path, name="mixed")
    for table in ("逐规则评估", "树节点评估"):
        assert mixed[table][0]["字段含义"] == ""
        assert any(row["字段含义"] == "验证分" for row in mixed[table])


def test_model_export_uses_evaluation_dictionary_when_train_has_none(tmp_path):
    frame = sample()
    test = attach_dictionary(
        frame.iloc[120:].copy(),
        {"x": {"field": "x", "name": "信用评分", "description": "分值说明", "unit": "分"}},
    )
    samples = ops.pair_samples(frame.iloc[:120], test, target="y", features=["x"])
    artifact = ops.train_model(samples)
    ops.evaluate_report(artifact, tmp_path, "model")
    book = workbook_text(tmp_path / "report_model.xlsx")
    assert "信用评分" in book and "分值说明" in book
    assert artifact.samples.features == ["x"]
