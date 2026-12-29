"""核对树节点预览、正式规则表与手工分裂方式的对应关系。"""

import numpy as np
import pandas as pd
import pytest

from hscredit.report.mining import ManualTreeExtractor
from hscredit.web.server import JobRequest
from hscredit.web.storage import Workspace
from hscredit.web.workflows import apply_tree_edits, fit_tree, strategy_preview, strategy_workflow


def sample():
    x = np.arange(120)
    return pd.DataFrame({"评分": x, "额度": x % 7, "目标": (x >= 60).astype(int)})


@pytest.mark.parametrize("mode", ["binary", "multiway"])
@pytest.mark.parametrize("leaves", [False, True])
def test_tree_preview_report_and_candidates_follow_leaf_setting(tmp_path, mode, leaves):
    frame = sample()
    workspace = Workspace(tmp_path / "data")
    ds = workspace.add_dataset(frame, "原始训练样本")
    edits = [
        dict(node=0, feature="评分", **({"threshold": 70} if mode == "binary" else {"thresholds": [70]})),
        dict(node=1, feature="评分", **({"threshold": 40} if mode == "binary" else {"thresholds": [40]})),
    ]
    # 训练约束禁用初始树的自动分裂，让两类树第一次手工分裂的子编号均为 1、2。
    config = JobRequest(kind="strategy", workflow=True, dataset_id=ds["id"], dataset_revision=1, features=["评分"], target="目标", strategy_mode=mode, tree_edits=edits, tree_depth=3, tree_min_samples=65, max_n_bins=3).dict()
    if leaves:
        config["library_params"] = {"tree_report": {"leaf_only": True}}
    preview = strategy_preview(frame, config)
    assert sorted((row["样本总数"], row["坏样本数"]) for row in preview["rows"]) == [(30, 11), (41, 0), (49, 49)]
    assert len(preview["nodes"]) == (3 if leaves else 5)
    assert [(row["样本总数"], row["坏样本数"]) for row in preview["nodes"] if row["是否叶子"] == "否"] == ([] if leaves else [(120, 60), (71, 11)])
    output = tmp_path / "output"
    output.mkdir()
    result = strategy_workflow(workspace, config, output, lambda *_: None)
    assert len(result["candidates"]) == 3
    assert len(result["branches"]) == (0 if leaves else 2)
    assert any(row["expression"] == "True" for row in result["branches"]) is not leaves
    table = next(rows for name, rows in result["tables"].items() if name.startswith("树规则表"))
    assert {row["节点编号"] for row in table} == {row["节点编号"] for row in preview["nodes"]}


@pytest.mark.parametrize("mode", ["binary", "multiway"])
def test_tree_split_modes_and_growing(mode):
    frame = sample()
    edits = [{"node": 0, "split_mode": "auto"}]
    tree = fit_tree(frame, ["额度", "评分"], "目标", mode=mode, depth=3, minimum=3, seed=42, edits=edits)
    assert all("评分" in rule.feature_names_in_ for rule in tree.get_rules())
    apply_tree_edits(tree, frame, mode, [{"node": 0, "split_mode": "feature", "feature": "额度"}])
    assert all("额度" in rule.feature_names_in_ for rule in tree.get_rules())
    with pytest.raises(ValueError, match="第 1 行"):
        apply_tree_edits(tree, frame, mode, [{"node": 0, "split_mode": "feature"}])
    if mode == "multiway":
        apply_tree_edits(tree, frame, mode, [{"node": 0, "split_mode": "thresholds", "thresholds": [2, 3], "missing_separate": True}])
        assert len(tree.get_rules()) == 4
        apply_tree_edits(tree, frame, mode, [{"node": 0, "split_mode": "grow"}])
        assert len(tree.get_rules()) > 4


def test_binary_auto_split_does_not_create_fake_threshold_for_constant_node():
    frame = sample()
    frame["常量"] = 42
    tree = ManualTreeExtractor(features=["常量", "评分"], target="目标", n_jobs=1).fit(frame)
    initial = [rule.expr for rule in tree.get_rules()]
    with pytest.raises(ValueError, match="没有满足样本约束"):
        tree.manual_split(frame, feature="常量")
    assert initial == [rule.expr for rule in tree.get_rules()]
    tree.manual_split(frame, feature="评分", threshold=70)
    tree.manual_split(frame, node=1)
    assert [row["切分点"] for row in tree.edit_history_] == [[70], [59.5]]
