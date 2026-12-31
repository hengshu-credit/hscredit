"""验证自动画布的节点结果只记录实际完成的步骤，并受任务发布状态约束。"""

import json
from copy import deepcopy

import pandas as pd
import pytest

from hscredit.web import task_third_party
from hscredit.web.flow import run_flow
from hscredit.web.server import JobRequest
from hscredit.web.storage import Workspace, write_json
from hscredit.web.task_flow import save_task_graph
from hscredit.web.task_outputs import OUTPUTS_FILE, PREVIEW_ROWS, load_node_outputs


def _run(tmp_path, kind, **options):
    workspace = Workspace(tmp_path / "data")
    sample = pd.DataFrame({"评分": range(120), "标签": [0, 1, 0, 0, 1] * 24, "渠道": ["甲", "乙"] * 60})
    source = workspace.add_dataset(sample, "样本")
    request = JobRequest(kind=kind, workflow=True, dataset_id=source["id"], dataset_revision=1, features=["评分"], **options)
    config = request.model_dump() if hasattr(request, "model_dump") else request.dict()
    graph = save_task_graph(tmp_path, config)
    execution = {}
    result = run_flow(workspace, {**config, "flow_graph": graph}, tmp_path, lambda *_: None, execution=execution)
    return graph, execution, result


@pytest.mark.parametrize(
    "kind, options, operation, expected, table",
    [
        ("explore", {"targets": ["标签"], "group": "渠道"}, "explore_group_summary", {"分组数": 2}, "字段概况"),
        ("strategy", {"target": "标签", "max_n_bins": 3}, "strategy_bins", {"分箱字段数": 1, "合计分箱数": 3}, "训练集 · 样本 / 评分 / 单变量分箱表"),
        ("model", {"target": "标签", "models": ["logistic"], "library_params": {"model_excel": {"with_plots": False}}}, "model_samples", {"训练样本数": 90, "评估样本数": 30}, "逻辑回归 / 评估指标"),
        ("third_party", {"target": "标签", "pictures": []}, "third_party_target", {"标签数": 1, "样本数": 120}, "变量综合统计"),
    ],
)
def test_node_summaries_and_real_report_references(tmp_path, kind, options, operation, expected, table):
    graph, execution, result = _run(tmp_path, kind, **options)
    before = deepcopy(result)
    published = {"status": "成功", "artifacts": result["artifacts"]}
    outputs, tables = load_node_outputs(tmp_path, graph, published, result)
    assert list(outputs) == execution["completed"]
    assert all(entry["summary"] for entry in outputs.values())
    assert expected.items() <= outputs[operation]["summary"].items()
    assert any(table in entry["tables"] for key, entry in outputs.items() if key != "task_result")
    assert tables[table] is result["tables"][table]
    assert outputs["task_result"]["files"] == result["artifacts"]
    assert "node_outputs" not in result and result == before
    saved = json.loads((tmp_path / OUTPUTS_FILE).read_bytes())
    assert all(len(rows) <= PREVIEW_ROWS for rows in saved["tables"].values())
    assert saved["tables"].keys().isdisjoint(result["tables"])
    if kind == "model":
        assert outputs["model_candidates"]["files"] == ["predictions_logistic.csv"]
        assert "model.joblib" in outputs["model_result"]["files"]
    if kind == "third_party":
        assert outputs["third_party_report"]["files"] == ["report.xlsx"]
        assert tables["测试标签（预览）"] == [{"标签": "标签", "有效样本数": 120, "坏样本数": 48}]
        blocked, _ = load_node_outputs(tmp_path, graph, {"status": "成功", "artifacts": []}, result)
        assert all(not entry["files"] for entry in blocked.values())


def test_failed_job_keeps_completed_outputs_without_publish_or_raw_rows(tmp_path, monkeypatch):
    workspace = Workspace(tmp_path / "data")
    fields = [f"字段{i}" for i in range(120)]
    sentinel = "禁止写入节点预览的客户编号"
    source = workspace.add_dataset(pd.DataFrame({**{field: [sentinel] * 4 for field in fields}, "标签": [0, 1, 0, 1]}), "样本")
    config = dict(kind="third_party", dataset_id=source["id"], dataset_revision=1, features=fields, label_mode="target", target="标签", amount=None, date=None)
    graph = save_task_graph(tmp_path, config)

    def fail(ctx, value, params):
        running, tables = load_node_outputs(tmp_path, graph, {"status": "运行中"})
        assert set(running) == {"third_party_source", "third_party_target"}
        assert running["third_party_source"]["summary"]["字段数"] == len(fields) + 1
        assert len(tables["读取字段（预览）"]) == PREVIEW_ROWS
        raise ValueError("中途失败")

    monkeypatch.setitem(task_third_party.OPERATORS, "third_party_report", fail)
    with pytest.raises(ValueError, match="中途失败"):
        run_flow(workspace, dict(config, flow_graph=graph), tmp_path, lambda *_: None)
    assert sentinel not in (tmp_path / OUTPUTS_FILE).read_text(encoding="utf-8")
    unpublished = {"artifacts": ["report.xlsx"], "tables": {"待发布": [{"内容": sentinel}]}}
    for status in ("失败", "已停止"):
        outputs, tables = load_node_outputs(tmp_path, graph, {"status": status, **unpublished}, unpublished)
        assert set(outputs) == {"third_party_source", "third_party_target"}
        assert all(not entry["files"] for entry in outputs.values())
        assert "待发布" not in tables


@pytest.mark.parametrize("mode", ["binary", "multiway"])
def test_tree_summary_uses_the_fitted_structure_and_its_own_files(tmp_path, mode):
    edits = [{"node": 0, "feature": "评分", **({"threshold": 40} if mode == "binary" else {"thresholds": [40]})}]
    graph, _, result = _run(tmp_path, "strategy", strategy_mode=mode, target="标签", tree_min_samples=120, tree_edits=edits)
    outputs, _ = load_node_outputs(tmp_path, graph, {"status": "成功", "artifacts": result["artifacts"]}, result)
    assert outputs[f"strategy_{mode}"]["summary"] == {"候选规则数": 2, "树节点数": 3, "手工调整次数": 1}
    assert {"tree_report.xlsx", "tree.joblib"} <= set(outputs["strategy_tree_report"]["files"])
    assert "tree.joblib" not in outputs["strategy_features"]["files"]


def test_old_jobs_only_expose_evidence_from_published_result(tmp_path):
    graph = save_task_graph(tmp_path, {"kind": "model", "workflow": True, "models": ["logistic"], "features": ["换过的字段"]})
    published = {"tables": {"逻辑回归 / 评估指标": [{"AUC": 0.8}]}, "best_model": "logistic", "artifacts": ["model.joblib"]}
    write_json(tmp_path / "result.json", published)
    outputs, tables = load_node_outputs(tmp_path, graph, {"status": "成功", "artifacts": published["artifacts"]})
    assert set(outputs) == {"model_candidates", "model_evaluation", "task_result"}
    assert outputs["model_candidates"]["summary"] == {"最优模型": "logistic"}
    assert tables == published["tables"]
    assert outputs["task_result"]["files"] == ["model.joblib"]
    assert not (tmp_path / OUTPUTS_FILE).exists()
