"""模型画布按训练、对比和解释需求分配配置，预筛仅改变实际训练输入。"""

import json

import joblib
import numpy as np
import pandas as pd

from hscredit.web.flow import run_flow
from hscredit.web.parameters import SCOPES
from hscredit.web.server import JobRequest
from hscredit.web.storage import Workspace
from hscredit.web.task_flow import build_task_graph, save_task_graph


def test_model_options_are_owned_by_their_operations():
    config = dict(kind="model", workflow=True, model_mode="compare", selector="iv", cv=3, models=["logistic", "random_forest"], library_params={name: {} for name in SCOPES["model"]})
    nodes = {node.op: node.params for node in build_task_graph(config).nodes}
    assert "model_screen" not in nodes
    assert nodes["model_candidates"]["selector"] == "iv"
    assert nodes["model_candidates"]["models"] == config["models"]
    assert nodes["model_candidates"]["cv"] == 3
    assert set(nodes["model_samples"]["library_params"]) == {"binning"}
    assert set(nodes["model_candidates"]["library_params"]) == {"selector", "tuner", "sampler"}
    assert set(nodes["model_comparison"]["library_params"]) == {"comparison"}
    assert set(nodes["model_evaluation"]["library_params"]) == {"model_report", "model_excel", "model_bins", "score_transform", "importance", "roc", "lift", "ks", "confusion"}
    assert "library_params" not in nodes["model_source"]

    request = dict(kind="explain", source_job="来源", model_file="model.joblib", sample_rows=[3, 1], library_params={"sample_shap": {"dpi": 95}})
    source, report, result = build_task_graph(request).nodes
    assert source.op == "explanation_source" and source.params["source_job"] == "来源"
    assert report.op == "explanation_report" and report.params == {"sample_rows": [3, 1], "library_params": request["library_params"]}
    assert result.op == "task_result"


def test_batch_iv_graph_projects_selected_fields_and_keeps_original_config(tmp_path):
    ws = Workspace(tmp_path)
    rng = np.random.default_rng(12)
    score = rng.standard_normal(200)
    data = pd.DataFrame({"评分": score, "副本": score, "标签": (score + rng.standard_normal(len(score)) > 0).astype(int)})
    dataset = ws.add_dataset(data, "样本")
    ws.save_dictionary(dataset["id"], [{"field": "评分", "name": "申请分"}], expected_revision=1, expected_dictionary_revision=0)
    request = JobRequest(
        kind="model",
        workflow=True,
        dataset_id=dataset["id"],
        dataset_revision=1,
        features=["评分", "副本"],
        target="标签",
        models=["logistic"],
        selector="iv_batch",
        selector_threshold=0.05,
        threshold=0.3,
        library_params={"model_excel": {"with_plots": False}, "selector": {"force_drop": ["副本"]}},
    )
    config = request.model_dump() if hasattr(request, "model_dump") else request.dict()
    graph = save_task_graph(tmp_path, config)
    execution = {}
    result = run_flow(ws, {**config, "flow_graph": graph}, tmp_path, lambda *_: None, execution=execution)
    assert execution["completed"] == ["model_screen", "model_source", "model_samples", "model_candidates", "model_evaluation", "model_result", "task_result"]
    assert config["features"] == ["评分", "副本"] and config["selector"] == "iv_batch"
    assert {"report_logistic.xlsx", "selection.xlsx", "model.joblib", "model_metadata.json"} <= set(result["artifacts"])
    assert "comparison.xlsx" not in result["artifacts"]
    screening = result["tables"]["训练集分批 IV 预筛"]
    assert [(row["特征名"], row["中文名称"], row["入选"]) for row in screening] == [("评分", "申请分", True), ("副本", "", False)]
    meta = json.loads((tmp_path / "model_metadata.json").read_text(encoding="utf-8"))
    assert meta["features"] == ["评分"] and meta["config"]["selector"] == "none"
    predictions = pd.read_csv(tmp_path / "predictions_logistic.csv")
    test = data.loc[predictions["原始行号"]]
    assert all(row["训练样本数"] == len(data) - len(test) for row in screening)
    probability = joblib.load(tmp_path / "model.joblib").predict_proba(test[["评分"]])[:, 1]
    np.testing.assert_allclose(predictions["坏样本概率"], probability)
    np.testing.assert_array_equal(predictions["预测标签"], probability >= config["threshold"])
    np.testing.assert_array_equal(predictions["真实标签"], test["标签"])
