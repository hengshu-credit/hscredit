"""逐行检查多叉树重分裂、剪枝及旧编号回放后的预览与正式导出。"""

import json
from contextlib import closing
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from openpyxl import load_workbook

from hscredit.core.rules import Rule
from hscredit.web.server import JobRequest
from hscredit.web.storage import Workspace
from hscredit.web.workflows import strategy_preview, strategy_workflow


def test_level_numbering_agrees_with_raw_rows_in_model_rules_and_excel(tmp_path):
    field = "衡枢鉴真分老客版"
    workbook = Path(__file__).resolve().parents[2] / "examples" / "hscredit_yyp.xlsx"
    if workbook.exists():
        frame = pd.read_excel(workbook, usecols=[field, "FPD"])
    else:
        # CI 不分发本地工作簿，保留等于三个切点的样本，执行相同的正式报告校验。
        values = np.arange(1, 201)
        frame = pd.DataFrame({field: values / 1000, "FPD": (values % 7 == 0).astype(int)})
    workspace = Workspace(tmp_path / "data")
    dataset = workspace.add_dataset(frame, "拟合样本")
    # 禁用初始自动生长。重分根节点后，右子节点的原生编号为 4，当时的层序编号为 2。
    edits = [
        {"node": 0, "feature": field, "thresholds": [0.07]},
        {"node": 0, "feature": field, "thresholds": [0.10]},
        {"node": 4, "node_order": "native", "feature": field, "thresholds": [0.15]},
        {"node": 1, "feature": field, "thresholds": [0.05]},
        {"node": 3, "feature": field, "thresholds": [0.03]},
        {"node": 1, "action": "prune"},
        {"node": 1, "feature": field, "thresholds": [0.05]},
    ]
    config = JobRequest(kind="strategy", workflow=True, dataset_id=dataset["id"], dataset_revision=1, target="FPD", strategy_mode="multiway", features=[field], tree_depth=3, tree_min_samples=len(frame), tree_node_order="level", tree_edits=edits).dict()
    preview = strategy_preview(frame, config)
    output = tmp_path / "result"
    output.mkdir()
    result = strategy_workflow(workspace, config, output, lambda *_: None)

    # 旧第 3 号节点已被剪掉，不能把它的操作归到新创建的同号节点。
    steps = [0, 0, 2, 1, 3, 1, 1]
    assert [(row["step"], row["current"]) for row in preview["edit_nodes"]] == list(zip(steps, [0, 0, 2, 1, None, 1, 1]))
    score = frame[field]
    masks = [score.notna(), score <= 0.10, score > 0.10, score <= 0.05, (score > 0.05) & (score <= 0.10), (score > 0.10) & (score <= 0.15), score > 0.15]
    counts = [(i, int(mask.sum()), int(frame.loc[mask, "FPD"].sum())) for i, mask in enumerate(masks)]
    assert [(node["node_id"], node["n_samples"], node["bad_count"]) for node in preview["tree"]["nodes"]] == counts
    assert [(edge["source"], edge["target"]) for edge in preview["tree"]["edges"]] == [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)]
    table = next(rows for title, rows in result["tables"].items() if title.startswith("树规则表"))
    for rows in (preview["nodes"], table):
        assert [(row["节点编号"], row["样本总数"], row["坏样本数"]) for row in rows] == counts

    model = joblib.load(output / "tree.joblib")
    assert [row["节点编号"] for row in model.edit_history_] == steps
    assert model.get_leaf_node_ids() == [3, 4, 5, 6]
    np.testing.assert_array_equal(model.apply(frame), np.select(masks[3:], [3, 4, 5, 6], default=-1))
    exported = json.loads((output / "rules.json").read_text(encoding="utf-8"))
    assert exported == result["candidates"]
    rules = [*result["branches"], *exported]
    assert [rule["name"] for rule in rules] == [f"MultiwayTree_N{i}" for i in range(7)]
    for rule, expected in zip(rules, masks):
        np.testing.assert_array_equal(Rule(rule["expression"]).predict(frame), expected)

    with closing(load_workbook(output / "tree_report.xlsx", read_only=True, data_only=True)) as book:
        rows = list(book["组合策略汇总"].values)
    headers = [i for i, row in enumerate(rows) if "节点编号" in row and "组合策略" in row]
    assert len(headers) == 2  # 训练集与评估集
    for index in headers:
        columns = [rows[index].index(key) for key in ("节点编号", "命中数", "坏样本数")]
        assert [tuple(row[col] for col in columns) for row in rows[index + 1 : index + 8]] == counts
