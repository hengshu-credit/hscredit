"""按原图目标位置独立核算回归报告，并回读时序图工作簿。"""

import json

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from hscredit import GraphData, TemporalGraphBuilder
from hscredit.report._graph_targets import temporal_chart
from hscredit.report import GraphModelReport, GraphRegressionReport, ModelReport, auto_model_report


class EchoGraphRegressor:
    is_graph_model = True
    graph_type_ = "homogeneous"
    _estimator_type = "regressor"
    objective_ = "regression"

    def __init__(self, task="node"):
        self.task = task
        self.calls = 0

    def _raw_target_labels(self, graph, y):
        return graph.y if y is None else y

    def _target_count(self, graph):
        return graph.num_targets

    def get_target_embeddings(self, graph):
        return np.array([graph.x[graph.batch == i].mean(axis=0) for i in range(graph.num_targets)])

    def predict(self, graph):
        self.calls += 1
        return (graph.x if self.task == "node" else self.get_target_embeddings(graph))[:, 0]


def sample_graph(task):
    values = np.array([1.0, -2.5, 3.5, 0.25, 2.75, 8.0])
    y = np.array([0.5, -1, 2.5, np.nan, 5.25, 6.0])
    batch = None
    if task == "graph":
        values = np.column_stack((values - 1, values + 1)).ravel()
        batch = np.repeat(np.arange(len(y)), 2)
    graph = GraphData(values[:, None], [[0, 1], [1, 2]], y=y, batch=batch)
    graph.target_frame = pd.DataFrame({"源行号": [8, 3, 5, 1, 4, 9], "目标时间": pd.date_range("2026-01-01", periods=6)})
    if task == "graph":
        graph.target_frame["用户标识"] = [f"客户{i}" for i in range(6)]
        graph.user_edge_index = np.array([[0, 2, 4], [2, 4, 5]])
        graph.user_edge_weight = np.array([0.5, 0.5, 1.0])
    graph.temporal_summary = {"时间单位": "D", "构图模式": "订单" if task == "node" else "用户"}
    graph.feature_names = ("额度",)
    return graph


@pytest.mark.parametrize("task", ["node", "graph"])
def test_regression_on_masked_targets_and_excel(task, tmp_path):
    graph = sample_graph(task)
    model = EchoGraphRegressor(task)
    train = np.arange(6) < 3
    masks = {"训练": train, "测试": ~train}
    weights = np.arange(1, 7)
    report = auto_model_report(
        model,
        datasets={k: graph for k in masks},
        target_masks=masks,
        target_frames={k: graph.target_frame.assign(金额=weights) for k in masks},
        sample_weight="金额",
        show_weighted_metrics=True,
        metrics=["mae"],
        verbose=False,
        n_jobs=1,
    )
    assert isinstance(report, GraphRegressionReport)
    assert model.calls == 1
    assert report.feature_names == (["额度"] if task == "node" else ["回归头输入特征_0"])
    assert report.get_temporal_summary()["时间单位"].tolist() == ["D", "D"]
    table = report.get_graph_metrics().set_index("数据集")
    assert table["有效标签数"].tolist() == [3, 2]
    assert table["节点数"].tolist() == [len(graph.x)] * 2
    assert table["边数"].tolist() == [5 if task == "graph" else 2] * 2
    assert not {"类别数", "KS", "AUC", "坏样本率"}.intersection(table.columns)
    errors = np.array([0.5, -1.5, 1.0])
    assert table.loc["训练", "均方根误差"] == pytest.approx(np.sqrt((errors**2).mean()))
    assert table.loc["训练", "平均绝对误差（加权）"] == pytest.approx(np.average(abs(errors), weights=weights[:3]))
    assert table.loc["测试", "均方误差"] == pytest.approx((2.5**2 + 2**2) / 2)
    details = report.get_prediction_details("测试")
    assert details["源行号"].tolist() == [1, 4, 9]
    if task == "graph":
        assert details["用户标识"].tolist() == ["客户3", "客户4", "客户5"]
    np.testing.assert_allclose(details["残差"], [np.nan, -2.5, 2.0])
    assert report.get_hard_samples("训练")["源行号"].tolist() == [3, 5, 8]
    assert report.get_prediction_summary().iloc[1]["平均残差"] == pytest.approx(-0.25)
    assert report.to_dict()["时序构图"][0]["时间单位"] == "D"
    filename = tmp_path / "图回归.xlsx"
    result = report.to_excel(filename, with_plots=False, return_result=True, amount="金额", date="目标时间", mode="strict", max_n_bins=2)
    assert result.complete
    book = load_workbook(filename)
    try:
        sheet = "8-图任务分析"
        assert sheet in book.sheetnames
        assert any(cell.hyperlink and cell.hyperlink.location == f"#'{sheet}'!B2" for row in book["目录"] for cell in row)
        text = str(list(book[sheet].values))
        assert all(s in text for s in ("时序构图", "时间单位", "均方根误差", "平均残差", "绝对误差", "源行号"))
        assert "分类" not in text and "坏样本率" not in text
        if task == "graph":
            assert "订单 / 时序 / 订单" in text and "用户 / 时序 / 用户" in text
            assert "user_edge_weight" in str(list(book["3-入模变量分析"].values))
    finally:
        book.close()
    assert model.calls == 1


def test_graph_regression_explicit_target_and_validation():
    graph = sample_graph("node")
    model = EchoGraphRegressor()
    report = ModelReport(model, datasets={"测试": (graph, np.arange(6) / 2)})
    np.testing.assert_allclose(report.get_prediction_details()["实际值"], np.arange(6) / 2)
    report.add_dataset("新", "新", graph, target_mask=np.arange(6) == 1)
    assert report.get_prediction_details("新")["实际值"].tolist() == [-1]
    with pytest.raises(ValueError, match="缺失"):
        ModelReport(model, X_train=graph, handle_missing_target="raise")
    with pytest.raises(ValueError, match="report_class"):
        ModelReport(model, X_train=graph, report_class=1)
    with pytest.raises(ValueError, match="等长"):
        ModelReport(model, datasets={"训练": graph}, target_masks={"训练": np.ones(4, dtype=bool)})


def test_classification_includes_temporal_identifiers_and_summary(tmp_path):
    graph = sample_graph("node")
    graph.y = np.arange(6) % 2
    model = EchoGraphRegressor()
    model._estimator_type, model.objective_, model.num_classes = "classifier", "binary", 2
    model.predict_proba = lambda data: np.tile([0.75, 0.25], (data.num_nodes, 1))
    report = ModelReport(model, datasets={"训练": graph}, n_jobs=1)
    assert isinstance(report, GraphModelReport)
    assert report.get_prediction_details()["源行号"].tolist() == graph.target_frame["源行号"].tolist()
    assert report.get_hard_samples()["源行号"].tolist() == [3, 1, 9]
    filename = tmp_path / "图分类.xlsx"
    report.to_excel(filename, with_plots=False, mode="strict", include_sample_records=False, max_n_bins=2)
    book = load_workbook(filename)
    try:
        assert "时序构图" in str(list(book["8-图任务分析"].values))
        assert not any("难样本" in name for name in book.sheetnames)
    finally:
        book.close()


def test_temporal_user_graph_chart_shows_weighted_history_and_anonymous_user_indices():
    orders = pd.DataFrame(
        {
            "放款时间": pd.date_range("2026-01-01", periods=6),
            "客户": ["演示甲", "演示乙", "演示丙"] * 2,
            "分数": np.arange(6),
            "金额": np.arange(6) + 0.5,
        }
    )
    graph = TemporalGraphBuilder(["分数"], target="金额", user_col="客户").fit_transform(orders)
    report = GraphRegressionReport(EchoGraphRegressor("graph"), datasets={"验证": graph})
    assert report.summary().index.tolist() == ["金额"]
    named = ModelReport(EchoGraphRegressor("graph"), target="金额", datasets={"验证": graph})
    np.testing.assert_allclose(named.get_prediction_details()["实际值"], [3.5, 4.5, 5.5])
    assert report.get_prediction_details()["源行号"].tolist() == [3, 4, 5]
    assert report.get_graph_metrics().iloc[0]["边数"] == 6
    target = report._graph_targets["验证"]
    for users, expected in ((False, "权重 0.333333"), (True, "权重 0.5")):
        series = json.loads(temporal_chart(target, users=users).dump_options())["series"][0]
        assert series["edgeSymbol"] == ["none", "arrow"]
        assert len(series["links"]) == 3
        assert expected in [link["value"] for link in series["links"]]
        assert all(int(link["source"]) < int(link["target"]) for link in series["links"])
        assert "演示" not in str(series)
