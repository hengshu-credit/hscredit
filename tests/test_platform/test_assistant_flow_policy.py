"""助手画布的快照、代码、参数和重放边界。"""

import pytest

from hscredit.web.assistant_flow_policy import operator_access, parameter_access, parameter_limit, validate_canvas
from hscredit.web.flow import ALGORITHMS, OPERATORS, FlowEdge, FlowGraph, custom

META = {"id": "a" * 32, "revision": 2, "columns": [{"name": "评分", "kind": "numeric"}, {"name": "标签", "kind": "numeric"}]}
SNAPSHOT = {"dataset_id": META["id"], "revision": META["revision"]}


def graph(*steps, graph_data=False, source=None):
    nodes = [("graph_dataset" if graph_data else "pandas_frame", SNAPSHOT if source is None else source), *steps]
    return FlowGraph(version=2, nodes=[dict(id=f"n{i}", op=op, x=0, y=i * 100, params=params) for i, (op, params) in enumerate(nodes)])


def test_catalogue_matches_policy():
    assert all(operator_access(key) for key in custom.CONTRACTS)
    assert all(not operator_access(key) for key in ALGORITHMS if "tabpfn" not in key.lower())
    assert all(key in OPERATORS and not operator_access(key) for key in ["field_set", "label_definition", "QuantileBinning", "ScoreCard", "RandomForest", "LogisticRegression", "GraphSAGE"])
    assert all(operator_access(key) for key in ["load_pickle", "query_database", "download_table", "load_datasets", "unknown", "TabPFN", "RegexSelector"])
    assert parameter_limit("n_jobs") == 8
    assert not parameter_access("C")
    assert parameter_access("model_path")


def test_local_alternatives_allow_real_model_search_and_analysis_parameters():
    canvas = graph(
        ("label_definition", {"label_mode": "overdue", "overdue": ["MOB1"], "dpds": [7, 3, 0]}),
        ("derive_feature", {"field_name": "评分比", "expression": 'col("评分") / 100'}),
        ("define_rule", {"expression": "(评分 >= 10) & (评分 < 600)"}),
        ("split_random", {}),
        ("CompositeFeatureSelector", {"options": {"selectors": [{"method": "IVSelector", "options": {"threshold": 0.04}}]}}),
        ("TreeBinning", {"max_bins": 5, "options": {"min_bin_size": 0.05}}),
        ("WOEEncoder", {"options": {"regularization": 1}}),
        ("configure_search", {"sampler": "tpe", "n_trials": 8, "search_space": {"C": {"type": "float", "low": 0.01, "high": 10, "log": True}}}),
        ("configure_search", {"sampler": "grid", "search_space": {"max_depth": [3, 4], "n_estimators": [50, 100]}}),
        ("LogisticRegression", {"params": {"C": 0.1, "class_weight": {"0": 1.0, "1": 1.5}}, "fit_params": {"sample_weight": "金额"}}),
        ("ScoreCard", {"params": {"base_score": 600, "bin_params": {"method": "quantile", "max_n_bins": 5}}}),
        ("LightGBM", {"params": {"n_estimators": 50, "learning_rate": 0.03, "n_jobs": 1}}),
        ("CatBoost", {"params": {"depth": 6, "iterations": 100}}),
        ("evaluate_report", {}),
    )
    before = canvas.dict()
    validate_canvas(canvas, META)
    assert canvas.dict() == before


def test_graph_algorithms_and_optuna_use_only_graph_snapshot():
    canvas = graph(
        ("split_graph", {}),
        ("graph_search", {"search_method": "optuna", "candidates": {"hidden_dim": [16, 32]}, "n_trials": 8}),
        ("GraphSAGE", {"params": {"operator_kwargs": {"aggr": "mean"}, "hidden_dim": 64, "max_epochs": 80}}),
        ("graph_report", {}),
        graph_data=True,
    )
    validate_canvas(canvas, {**META, "kind": "graph"})
    with pytest.raises(ValueError):
        validate_canvas(canvas, META)


def test_derived_columns_follow_wiring_even_if_nodes_are_saved_out_of_order():
    canvas = graph(
        ("derive_feature", {"field_name": "结果", "expression": "评分比 + 1"}),
        ("derive_feature", {"field_name": "评分比", "expression": "评分 / 100"}),
    )
    canvas.edges = [FlowEdge(source="n0", target="n2"), FlowEdge(source="n2", target="n1")]
    validate_canvas(canvas, META)
    canvas.edges.append(FlowEdge(source="n1", target="n2"))
    with pytest.raises(ValueError, match="循环"):
        validate_canvas(canvas, META)


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"dataset_id": META["id"]},
        {**SNAPSHOT, "revision": True},
        {**SNAPSHOT, "revision": 1},
        {**SNAPSHOT, "dataset_id": "b" * 32},
        {**SNAPSHOT, "acquisition": {"url": "https://example.invalid"}},
        {**SNAPSHOT, "acquisition": {"sql": "SELECT 1"}},
        {**SNAPSHOT, "acquisition": {"filename": "data.csv"}},
    ],
)
def test_every_source_requires_bound_snapshot(params):
    with pytest.raises(ValueError):
        validate_canvas(graph(("pandas_frame", params)), META)


@pytest.mark.parametrize(
    ("op", "params"),
    [
        ("custom_feature", {"code": "return frame"}),
        ("query_database", SNAPSHOT),
        ("load_pickle", SNAPSHOT),
        ("download_table", SNAPSHOT),
        ("graph_dataset", SNAPSHOT),
        ("label_definition", {"label_mode": "python", "target_code": "return {}"}),
        ("label_definition", {"target": "标签", "target_code": "result = {}"}),
        ("derive_feature", {"expression": "open('test')"}),
        ("define_rule", {"expression": "评分.to_csv('test')"}),
        ("configure_search", {"sampler": "hub"}),
        ("configure_search", {"sampler": "simulated_annealing"}),
        ("configure_search", {"metric": "custom"}),
        ("configure_search", {"metric": "file:///metric.py"}),
        ("configure_search", {"metric": "auto", "metric_code": "def metric(y_true, y_pred): return 1"}),
        ("configure_search", {"search_space": {"train_dir": ["tmp"]}}),
        ("configure_search", {"search_space": {"C": {"type": "float", "low": 0.1, "high": 1.0, "code": "x"}}}),
        ("configure_search", {"search_space": {"C": [0.1, 1.0]}, "sampler_kwargs": {"storage": "sqlite:///tmp.db"}}),
        ("configure_search", {"sampler": "grid", "search_space": {"C": list(range(10)), "alpha": list(range(10))}}),
        ("configure_search", {"n_trials": 65}),
        ("graph_search", {"candidates": {"model_path": ["checkpoint.pth"]}}),
        ("train_graph", {"learner": "custom"}),
        ("GraphSAGE", {"params": {"operator_kwargs": {"checkpoint": "test"}}}),
        ("train_model", {"model": "tabpfn"}),
        ("TabPFNRegressor", {}),
        ("XGBoost", {"fit_params": {"xgb_model": "model.json"}}),
        ("LogisticRegression", {"fit_params": {"callbacks": []}}),
        ("LightGBM", {"params": {"boosting_type": "gbdt output_model=test"}}),
        ("LightGBM", {"params": {"n_jobs": -1}}),
        ("LightGBM", {"params": {"n_jobs": 0}}),
        ("LightGBM", {"params": {"num_leaves": float("inf")}}),
        ("CatBoost", {"params": {"allow_writing_files": True}}),
        ("CatBoostGBMEncoder", {"options": {"model_params": {"train_dir": "tmp"}}}),
        ("CatBoostGBMEncoder", {"options": {"model_params": {"name": "https://example.invalid"}}}),
        ("ScoreCard", {"params": {"bin_params": {"parallel_config": {"temp_folder": "tmp"}}}}),
        ("CompositeFeatureSelector", {"options": {"selectors": [{"method": "RegexSelector"}]}}),
        ("CompositeFeatureSelector", {"options": {"selectors": [{"method": "IVSelector", "options": {"bin_params": {"save": "x"}}}]}}),
        ("mine_tree_rules", {"tree_edits": [{"node": 1, "code": "x"}]}),
        ("split_random", {"parts": [{"id": "../train", "name": "训练集"}, {"id": "test", "name": "测试集"}]}),
        ("split_condition", {"parts": [{"id": "train", "name": "训练集", "condition": {"type": "python"}}, {"id": "test", "name": "测试集"}]}),
    ],
)
def test_disconnected_nodes_are_checked_before_execution(op, params):
    with pytest.raises(ValueError):
        validate_canvas(graph((op, params)), META)
