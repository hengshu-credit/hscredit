"""从实际画布和原始样本核对策略配置、候选命中与报告产物。"""

import json

import pandas as pd
import pytest

from hscredit.core.rules import Rule
from hscredit.web.flow import run_flow
from hscredit.web.server import JobRequest
from hscredit.web.storage import Workspace
from hscredit.web.task_flow import build_task_graph, save_task_graph


def _config(**options):
    request = JobRequest(**{"kind": "strategy", "workflow": True, "dataset_id": "sample", "dataset_revision": 1, "features": ["评分"], "target": "标签", **options})
    return request.model_dump(exclude={"flow_graph"}) if hasattr(request, "model_dump") else request.dict(exclude={"flow_graph"})


@pytest.mark.parametrize("mode", ["binary", "multiway"])
def test_tree_nodes_preserve_edits_and_report_options(mode):
    edits = [{"node": 0, "action": "prune"}, {"node": 0, "feature": "评分", "split_mode": "missing"}]
    options = {"tree_report": {"leaf_only": True}, "binning": {"n_jobs": 1}, "bin_table": {"margins": True}}
    graph = build_task_graph(_config(strategy_mode=mode, tree_node_order="level", tree_edits=edits, library_params=options))
    nodes = {node.op: node.params for node in graph.nodes}
    tree = nodes[f"strategy_{mode}"]
    assert tree["tree_edits"] == edits and tree["tree_node_order"] == "level"
    assert nodes["strategy_bins"]["library_params"] == {"binning": options["binning"]}
    assert nodes["strategy_tree_report"]["library_params"] == {"tree_report": options["tree_report"]}
    assert nodes["strategy_features"]["library_params"] == {"bin_table": options["bin_table"]}
    assert "strategy_pair" not in nodes and "strategy_single" not in nodes


def test_optional_mining_and_ruleset_have_separate_paths():
    for enabled in (True, False):
        graph = build_task_graph(_config(workflow=False, mining=enabled, top_n=2))
        nodes = {node.op: node.params for node in graph.nodes}
        assert ("strategy_mine" in nodes) == enabled
        assert "strategy_bin_report" in nodes
        if enabled:
            assert nodes["strategy_mine"]["top_n"] == 2
    rules = [{"name": "低分", "expression": "评分 < 60"}, {"name": "高分", "expression": "评分 >= 80"}]
    graph = build_task_graph(_config(kind="ruleset", selected_rules=rules, rule_logic="or"))
    nodes = {node.op: node.params for node in graph.nodes}
    assert nodes["ruleset_combine"] == {"selected_rules": rules, "rule_logic": "or"}
    assert "ruleset_report" in nodes and "ruleset_export" in nodes and "strategy_bins" not in nodes


def test_strategy_graph_reuses_training_bins_and_primary_label_on_each_sample(tmp_path):
    workspace = Workspace(tmp_path / "data")
    train = pd.DataFrame({"评分": range(80), "逾期": [0, 7, 8, 10] * 20})
    other = pd.DataFrame({"评分": [1, 5, 7, 9, 40, 55], "逾期": [0, 2, 7, 9, 10, 14]})
    source, evaluation = workspace.add_dataset(train, "拟合"), workspace.add_dataset(other, "验证")
    # 当前版本随后改变，画布仍应使用提交时所选的第 1 版。
    workspace.replace_dataset(source["id"], train.tail(20), expected_revision=1, processing={"description": "替换"})
    config = _config(
        dataset_id=source["id"],
        evaluation_datasets=[{"id": evaluation["id"], "revision": 1}],
        target=None,
        overdue=["逾期"],
        dpds=[0, 7],
        primary_index=1,
        library_params={"binning": {"user_splits": {"评分": [40]}, "user_splits_fixed": True}},
    )
    graph = save_task_graph(tmp_path, config)
    execution = {}
    result = run_flow(workspace, dict(config, flow_graph=graph), tmp_path, lambda *_: None, execution=execution)
    assert execution["completed"] == [node["id"] for node in graph["nodes"]]
    assert result["candidates"] == json.loads((tmp_path / "rules.json").read_text(encoding="utf-8"))
    assert "report.xlsx" in result["artifacts"] and (tmp_path / "report.xlsx").is_file()
    assert result["datasets"] == ["训练集 · 拟合", "评估集1 · 验证"]
    for name, frame, expected in zip(result["datasets"], (train, other), ([40, 40], [2, 4])):
        seen = []
        for candidate in result["candidates"]:
            mask = Rule(candidate["expression"]).predict(frame)
            if mask.any():
                seen.append(int(mask.sum()))
                metrics = candidate["metrics"][name]
                assert metrics["样本总数"] == mask.sum()
                assert metrics["坏样本率"] == pytest.approx((frame.loc[mask, "逾期"] > 7).mean())
        assert sorted(seen) == expected
