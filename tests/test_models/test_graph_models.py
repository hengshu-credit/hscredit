"""图模型的数据契约、任务头、模式和可选 PyG 依赖测试。"""

import subprocess
import sys
import numpy as np
import pytest
from sklearn.base import clone

from hscredit import (
    GAT,
    GATv2,
    GCN,
    GINE,
    GIN,
    GPS,
    GraphData,
    GraphModel,
    GraphSAGE,
    GraphTransformer,
    GravNet,
    HAN,
    HGT,
    HeteroGraphData,
    PNA,
    Polynormer,
    PyGGraphModel,
    SGC,
    SGFormer,
    from_pyg,
)
from hscredit.core.viz import plot_embeddings, plot_graph


@pytest.fixture
def homogeneous_graph():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(8, 3))
    edge_index = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7, 0]])
    return GraphData(x, edge_index, y=np.array([0, 1, 0, 1, 0, 1, 0, 1]), train_mask=[1, 1, 1, 1, 0, 0, 0, 0], val_mask=[0, 0, 0, 0, 1, 1, 1, 1])


def test_graph_import_does_not_require_torch_or_pyg():
    code = """
import sys
import numpy as np
from importlib.abc import MetaPathFinder
class Block(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'torch_geometric'}:
            raise ImportError(fullname)
sys.meta_path.insert(0, Block())
import hscredit
from hscredit import GCN, GraphData, from_pyg
assert "hscredit.core.viz.graph_plots" not in sys.modules
assert GCN().architecture == 'gcn'
assert GraphData is not None
try:
    GCN(max_epochs=1, validation_fraction=0, early_stopping_rounds=None).fit(GraphData(np.array([[1.0], [2.0]]), [[0, 1]], y=[0, 1]))
except Exception as exc:
    from hscredit.exceptions import DependencyError
    assert isinstance(exc, DependencyError)
else:
    raise AssertionError('missing PyG must fail at fit time')
assert not any(name in sys.modules for name in ['torch', 'torch_geometric'])
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True, env={**__import__("os").environ, "HSCREDIT_LIGHT_IMPORT": "1"})


def test_pyg_inspector_resolves_operator_forward_references():
    from typing import Annotated, Optional, Tuple

    pytest.importorskip("torch_geometric")
    from torch import Tensor
    from torch_geometric import inspector
    from hscredit.core.models.graph._layers import _require_pyg

    _require_pyg()
    namespace = {"Tensor": Tensor, "Optional": Optional}
    assert inspector.eval_type("Optional[Tensor]", namespace) == Optional[Tensor]
    hint = Annotated[Tuple["Tensor", int], "边"]
    assert inspector.eval_type(hint, namespace) == Annotated[Tuple[Tensor, int], "边"]


def test_pyg_data_shape_is_accepted_without_importing_pyg():
    class FakeData:
        x = np.ones((2, 1))
        edge_index = np.array([[0], [1]])
        y = np.array([0, 1])
        edge_label_index = np.array([[0], [1]])
        edge_label = np.array([1])

    graph = from_pyg(FakeData())
    assert isinstance(graph, GraphData)
    assert graph.num_nodes == 2 and graph.num_edges == 1
    assert graph.edge_y.tolist() == [1]


def test_graph_accepts_reversed_readonly_node_features():
    pytest.importorskip("torch_geometric")
    x = np.arange(12, dtype=np.float32).reshape(6, 2)[::-1]
    x.flags.writeable = False
    edges = np.array([[0, 1], [1, 2]])
    graph = GraphData(x, edges, y=[0, 1] * 3)
    model = GraphSAGE(hidden_dim=4, max_epochs=1, random_state=3, device="cpu").fit(graph)
    np.testing.assert_array_equal(model.predict_proba(graph), model.predict_proba(GraphData(x.copy(), edges)))


def test_native_hetero_roundtrip_preserves_tensors_query_order_and_masks():
    torch = pytest.importorskip("torch")
    data = pytest.importorskip("torch_geometric.data").HeteroData()
    from hscredit import to_pyg

    key = ("客户", "关联", "账户")
    data["客户"].x, data["账户"].x = torch.eye(3), torch.eye(2)
    data[key].edge_index = torch.tensor([[0, 1, 2], [0, 1, 0]])
    data[key].edge_label_index = torch.tensor([[2, 1], [1, 0]])
    data[key].edge_label = torch.tensor([0, 1])
    data[key].train_mask = torch.tensor([False, True])
    restored = to_pyg(from_pyg(data))
    for attr in ("edge_index", "edge_label_index", "edge_label", "train_mask"):
        assert torch.equal(data[key][attr], restored[key][attr])
    assert torch.is_tensor(to_pyg(GraphData(np.eye(4), [[0], [1]])).x)


def test_external_evaluation_and_explicit_validation_mask():
    pytest.importorskip("torch_geometric")
    x = np.eye(6)
    g = GraphData(x, [[0, 1, 2], [1, 2, 3]], y=[0, 1, 2, 0, 1, 2])
    valid = np.array([False, False, False, True, True, True])
    model = GraphSAGE(num_classes=3, max_epochs=2, device="cpu").fit(g, val_mask=valid, eval_set={"独立图": g})
    np.testing.assert_array_equal(model.train_mask_, ~valid)
    assert model.eval_results_.iloc[0]["数值"] == pytest.approx(model.score(g))
    assert len(model.evals_result_["validation_0"]["损失"]) == 2
    with pytest.raises(ValueError, match="互斥"):
        model.fit(g, train_mask=valid, val_mask=valid)


def test_supervision_isolated_from_test_and_unlabelled_nodes():
    pytest.importorskip("torch_geometric")
    from hscredit import auto_model_report

    x = np.arange(16, dtype=float).reshape(8, 2)
    test = np.array([False] * 6 + [True, True])

    def fitted(hidden_labels):
        graph = GraphData(x, [[0, 3, 4], [1, 2, 5]], y=[0, 1] * 3 + hidden_labels, test_mask=test)
        best = GCN(hidden_dim=4, max_epochs=2, random_state=7).tune(graph, search_space={"learning_rate": [0.005, 0.015]})
        return graph, best

    graph, model = fitted([np.nan, -1])
    _, changed = fitted([1, 0])
    assert not ((model.train_mask_ | model.val_mask_) & test).any()
    np.testing.assert_array_equal(model.predict_proba(graph), changed.predict_proba(graph))
    np.testing.assert_array_equal(model.search_results_["验证得分"], changed.search_results_["验证得分"])
    report = auto_model_report(model, datasets={"验证": graph}, target_masks={"验证": model.val_mask_}, metrics=["accuracy"], verbose=False)
    assert report.summary().loc["target", ("样本数", "验证")] == model.val_mask_.sum()
    with pytest.raises(ValueError, match="互斥"):
        GCN().fit(graph, train_mask=test)


def test_recent_encoders_respect_graph_boundaries_and_fit_real_heads():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from hscredit import DUALFormer, KAAGAT
    from hscredit.core.models.graph._attention import _DualAttention

    torch.manual_seed(7)
    block = _DualAttention(4, 2)
    z = torch.randn(5, 4)
    q, k, v = block.qkv(z).reshape(5, 3, 2, 4).unbind(1)
    expected = torch.stack([q[:, i] @ (k[:, i].T @ v[:, i] / np.sqrt(5)).softmax(dim=0) for i in range(2)]).mean(0)
    torch.testing.assert_close(block(z), expected)
    x = torch.randn(8, 4).numpy()
    edges = np.array([[0, 2, 1, 3, 4, 5], [2, 4, 3, 5, 0, 1]])
    batch = np.arange(8) % 2
    g = GraphData(x, edges, batch=batch, y=[0, 1] * 4)
    for cls in (DUALFormer, KAAGAT):
        model = cls(max_epochs=2, hidden_dim=4, num_layers=1, heads=2, random_state=8).fit(g)
        p = model.predict_proba(g)[batch == 0]
        other = x.copy()
        other[batch == 1] += 100
        np.testing.assert_allclose(p, model.predict_proba(GraphData(other, edges, batch=batch))[batch == 0], atol=1e-6)
        assert model.evals_result_["train"]["损失"][0] != model.evals_result_["train"]["损失"][1]


def test_wlks_kernel_uses_local_and_global_colors_for_shared_members():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from hscredit import WLKS, to_pyg
    from hscredit.core.models.graph._wlks import WLKernelEncoder

    # 两条成员边的局部形状相同，全图端点度数分别为 (1, 2) 和 (2, 2)。
    graph = GraphData(np.ones((4, 1)), [[0, 1, 2], [1, 2, 3]], y=[0, 1], subgraph_index=[[0, 1, 1, 2], [0, 0, 1, 1]])
    np.testing.assert_array_equal(from_pyg(to_pyg(graph)).subgraph_index, graph.subgraph_index)
    encoder = WLKernelEncoder(graph, "subgraph", 4, 1, 0, "none", mixing=0.5)
    features = encoder.features(graph).to_dense()
    # K_local = [[4, 4], [4, 4]], K_global = [[2, 2], [2, 4]]。
    torch.testing.assert_close(features @ features.T, torch.tensor([[3.0, 3.0], [3.0, 4.0]]))
    model = WLKS(max_epochs=2, random_state=5, hidden_dim=4).fit(graph)
    before = model.predict_proba(graph)
    new = GraphData(np.ones((4, 1)), [[0, 0, 0], [1, 2, 3]], subgraph_index=graph.subgraph_index)
    assert np.isfinite(model.predict_proba(new)).all()
    np.testing.assert_array_equal(before, model.predict_proba(graph))


def test_target_embeddings_are_the_exact_input_to_the_edge_classifier():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    graph = GraphData(np.eye(4), [[0, 1, 2], [1, 2, 3]], edge_y=[0, 1, 0], edge_attr=[0.2, 0.4, 0.8])
    model = GraphSAGE(task="edge", max_epochs=1, random_state=5).fit(graph)
    novel = GraphData(np.eye(4), graph.edge_index, edge_label_index=[[1, 3], [0, 1]])
    z = model.get_target_embeddings(novel)
    np.testing.assert_array_equal(z[:, -1], 0)
    with torch.no_grad():
        logits = model.get_task_head()(torch.as_tensor(z, device=model.device_))
        manual = logits.sigmoid().flatten().cpu().numpy()
    np.testing.assert_allclose(manual, model.predict_proba(novel)[:, 1], atol=1e-6)


def test_relgnn_composes_bridge_routes_and_predicts_unlabelled_entities():
    pytest.importorskip("torch_geometric")
    from hscredit import RelGNN
    from hscredit.core.models.graph._relgnn import _atomic_routes

    buyer = ("交易", "f2p_客户", "客户")
    shop = ("交易", "f2p_门店", "门店")
    rb = ("客户", "rev_f2p_客户", "交易")
    rs = ("门店", "rev_f2p_门店", "交易")
    index = np.array([[0, 1, 2, 3], [0, 1, 0, 1]])
    edges = {buyer: index, rb: index[::-1].copy(), shop: index, rs: index[::-1].copy()}
    assert set(_atomic_routes(edges, None)) == {(rb, shop), (rs, buyer)}
    xs = {"交易": np.ones((4, 2)), "客户": np.eye(2), "门店": np.eye(2)}
    graph = HeteroGraphData(xs, edges, y_dict={"客户": [0, 1]})
    model = RelGNN(num_layers=1, hidden_dim=8, max_epochs=2, random_state=14).fit(graph)
    p = model.predict_proba(HeteroGraphData(xs, edges))
    xs2 = {**xs, "门店": np.array([[20.0, -8.0], [0.0, 1.0]])}
    changed = model.predict_proba(HeteroGraphData(xs2, edges))
    assert not np.allclose(p[0], changed[0])
    np.testing.assert_allclose(p[1], changed[1], atol=1e-6)


@pytest.mark.parametrize("pooling,expected", [("sum", [4.0, 10.0]), ("mean", [2.0, 10.0]), ("max", [3.0, 10.0])])
def test_graph_readout_uses_selected_nodes(pooling, expected):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    model = GraphSAGE(pooling=pooling)
    model.device_ = torch.device("cpu")
    z = torch.tensor([[1.0], [10.0], [3.0]])
    np.testing.assert_allclose(model._pool(z, [0, 1, 0]).flatten().numpy(), expected)


def test_graph_loss_gradients_match_tree_and_torch():
    torch = pytest.importorskip("torch")
    from hscredit import BrierLoss, get_loss, TorchLossAdapter

    y = torch.tensor([0.0, 1.0, 0.0], dtype=torch.double)
    logits = torch.tensor([-0.3, 0.4, 0.25], dtype=torch.double, requires_grad=True)
    weights = torch.tensor([0.3, 1.4, 2.0], dtype=torch.double)
    loss = get_loss("brier_loss")
    assert isinstance(loss, BrierLoss) and loss([0, 1], [0.0, 1.0]) == 0
    actual = TorchLossAdapter(loss).loss_fn()(logits, y)
    ref = (logits.sigmoid() - y).square()
    torch.testing.assert_close(actual, ref)
    grad = torch.autograd.grad((actual * weights).sum(), logits)[0]
    torch.testing.assert_close(grad, torch.autograd.grad((ref * weights).sum(), logits)[0])
    tree_grad, _ = loss.to_lightgbm()(y.numpy(), logits.detach().numpy())
    np.testing.assert_allclose(tree_grad, (grad / weights).numpy())
    model = GCN(num_classes=3, loss="multiclass_focal", loss_params={"gamma": 0}, class_weight=[1, 2, 3])
    model._validate_options()
    model.device_ = torch.device("cpu")
    z = torch.tensor([[0.5, 1.0, 2.0], [1.0, 0.0, -1.0]], requires_grad=True)
    labels = torch.tensor([1, 2])
    expected = torch.nn.functional.cross_entropy(z, labels, reduction="none", weight=torch.tensor([1.0, 2.0, 3.0]))
    actual = model._make_loss()(z, labels)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), z)[0], torch.autograd.grad(expected.sum(), z)[0])


def test_graph_report_writer_transaction_and_masked_weighted_metrics(tmp_path):
    pytest.importorskip("torch_geometric")
    from hscredit import GraphSAGE, auto_model_report
    from hscredit.excel import ExcelWriter
    from sklearn.metrics import accuracy_score
    import pandas as pd

    graph = GraphData(np.eye(6), [[0, 1], [1, 2]], y=[0, 1, 0, 1, 1, -1])
    mask = np.array([True] * 5 + [False])
    weights = np.array([1.0, 10.0, 1.0, 3.0, 0.5, 0.0])
    model = GraphSAGE(max_epochs=1, random_state=8).fit(graph, train_mask=mask)
    writer = ExcelWriter()
    report = auto_model_report(model, datasets={"评估": graph}, target_masks={"评估": mask}, save=writer, sheet="图概览", metrics=["accuracy"], sample_weight=weights, show_weighted_metrics=True, include_sample_records=False, with_plots=False, verbose=False)
    assert {"目录", "图概览", "2-模型性能", "3-入模变量分析", "4-稳定性分析", "5-模型参数", "6-模型部署需求", "7-训练与调参过程", "8-图任务分析"} <= set(writer.workbook.sheetnames)
    assert "9-节点难样本" not in writer.workbook.sheetnames
    assert not any("节点难样本" in str(c.value) for row in writer.workbook["目录"] for c in row)
    assert any(c.value == "漏判数" for row in writer.workbook["8-图任务分析"] for c in row)
    table = pd.DataFrame(report.to_dict()["metrics"]).set_index("统计项")
    pred = model.predict(graph)[mask]
    assert table.loc["Accuracy", "评估"] == accuracy_score(np.array(graph.y)[mask], pred)
    assert table.loc["Accuracy", "评估（加权）"] == accuracy_score(np.array(graph.y)[mask], pred, sample_weight=weights[mask])
    result = report.to_excel(tmp_path / "图.xlsx", mode="strict", transactional=True, return_result=True, with_plots=False)
    path = next(a.get("path") or a.get("路径") for a in result.artifacts if (a.get("路径") or a.get("path", "")).endswith(".xlsx"))
    raw = pd.read_excel(path, sheet_name="9-节点难样本", header=None)
    mistakes = np.flatnonzero(np.asarray(graph.y)[mask] != pred)
    if len(mistakes):
        header = raw.index[raw.eq("实际类别").any(axis=1)][0]
        records = raw.iloc[header + 1 :].dropna(how="all").copy()
        records.columns = raw.loc[header]
        indices = records["节点索引"].astype(int).to_numpy()
        np.testing.assert_array_equal(np.sort(indices), mistakes)
        np.testing.assert_allclose(records["正类概率"].astype(float), model.predict_proba(graph)[indices, 1])
    else:
        assert raw.eq("所有分区均无符合条件的漏判或误报样本。").any(axis=None)
    report = auto_model_report(model, datasets={"评估": graph}, target_masks={"评估": mask}, prediction_method="predict", verbose=False)
    assert "准确率" in report.get_graph_metrics()
    details = report.get_prediction_details()
    np.testing.assert_array_equal(details["预测类别"], pred)
    assert {"模型分数", "类别1概率"}.isdisjoint(details)
    assert report.get_hard_samples().empty
    assert "最高正类概率" not in report.get_prediction_summary()
    model.fit(graph, train_mask=mask)
    with pytest.raises(ValueError, match="重新训练"):
        report.get_metrics()


def test_configurable_pyg_model_aliases_are_stable():
    assert PyGGraphModel is GraphModel
    assert GraphModel().architecture == "graphsage"


@pytest.mark.parametrize(
    "model_class,architecture",
    [
        (GATv2, "gatv2"),
        (GraphTransformer, "transformer"),
        (GPS, "gps"),
        (PNA, "pna"),
        (GINE, "gine"),
        (GravNet, "gravnet"),
        (SGC, "sgc"),
        (SGFormer, "sgformer"),
        (Polynormer, "polynormer"),
        (HAN, "han"),
    ],
)
def test_extended_pyg_model_registry(model_class, architecture):
    assert model_class().architecture == architecture


def test_graph_plot_imports_share_the_viz_implementation():
    import hscredit
    from hscredit import core
    from hscredit.core import models
    from hscredit.core.models import graph
    from hscredit.core.models.graph import visualization
    from hscredit.core.viz import graph_plots

    for namespace in (hscredit, core, models, graph, visualization, graph_plots):
        assert namespace.plot_graph is plot_graph
        assert namespace.plot_embeddings is plot_embeddings


def test_graph_visualization_returns_interactive_chart_and_static_figure(tmp_path):
    pytest.importorskip("pyecharts")
    graph = GraphData(np.ones((4, 2)), [[0, 1, 2], [1, 2, 3]], y=[0, 1, 0, 1])
    html = tmp_path / "图结构.html"
    chart = plot_graph(graph, save=html)
    assert html.exists() and html.stat().st_size > 0
    assert type(chart).__name__ == "Graph"
    pytest.importorskip("matplotlib.pyplot")
    figure = plot_graph(graph, backend="matplotlib")
    assert hasattr(figure, "savefig")


def test_pyecharts_html_and_notebook_embed_the_packaged_runtime(tmp_path):
    import base64
    import gzip
    import pickle
    import re
    from html import unescape

    graph = GraphData(np.eye(3), [[0, 1], [1, 2]])
    chart = plot_graph(graph, save=tmp_path / "离线.html")
    assert pickle.loads(b"chscredit.core.models.graph._charts\nGraph\n.") is type(chart)
    standalone = (tmp_path / "离线.html").read_text(encoding="utf-8")
    assert "echarts.init(" in standalone
    assert not re.search(r"<script\b[^>]+src=[\"']https?://", standalone, re.I)
    notebook_frame = chart.render_notebook()._repr_html_()
    packed = re.search(r"atob\('([^']+)'\)", unescape(notebook_frame))[1]
    assert gzip.decompress(base64.b64decode(packed)).decode() == standalone


def test_embedding_visualization_supports_pyecharts(tmp_path):
    pytest.importorskip("pyecharts")

    class FakeModel:
        def get_embeddings(self, graph):
            return np.arange(12, dtype=float).reshape(4, 3)

        def predict(self, graph):
            return np.array([0, 1, 0, 1])

    graph = GraphData(np.ones((4, 2)), [[0, 1], [1, 2]], y=[0, 1, 0, 1])
    html = tmp_path / "嵌入.html"
    chart = plot_embeddings(FakeModel(), graph, save=html)
    assert html.exists() and html.stat().st_size > 0
    assert type(chart).__name__ == "Scatter"


def test_auto_model_report_adapts_graph_model(tmp_path):
    from scipy.special import expit
    from hscredit.report import GraphModelReport, ReportResult, auto_model_report

    class FakeGraphModel:
        is_graph_model = True
        task = "node"
        graph_type_ = "homogeneous"
        num_classes = 2
        embedding_dim_ = 2
        evals_result_ = {"train": {"损失": [0.7, 0.5]}}

        def _labels(self, data, y):
            return np.asarray(data.y if y is None else y, dtype=int)

        def predict_proba(self, graph):
            p = expit(np.asarray(graph.x)[:, 0])
            return np.column_stack((1 - p, p))

        def predict(self, graph):
            return (self.predict_proba(graph)[:, 1] >= 0.5).astype(int)

        def get_embeddings(self, graph):
            return np.asarray(graph.x)

    graph = GraphData(np.array([[-1.0, 0.0], [1.0, 0.0], [0.5, 1.0], [-0.5, 1.0]]), [[0, 1], [1, 2]], y=[0, 1, 1, 0])
    report = auto_model_report(FakeGraphModel(), datasets={"测试": (graph, graph.y)}, verbose=False)
    assert isinstance(report, GraphModelReport)
    metrics = report.get_metrics()
    assert report.get_graph_metrics().loc[0, "任务"] == "node"
    assert metrics.set_index("统计项").loc["AUC", "测试"] == 1.0
    output = tmp_path / "图模型报告.xlsx"
    assert isinstance(auto_model_report(FakeGraphModel(), datasets={"测试": (graph, graph.y)}, save=output, with_plots=False, verbose=False), GraphModelReport)
    result = auto_model_report(FakeGraphModel(), datasets={"测试": (graph, graph.y)}, save=tmp_path / "结果.xlsx", with_plots=False, verbose=False, return_result=True)
    assert isinstance(result, ReportResult) and result.complete


@pytest.mark.parametrize("model_class", [GCN, GraphSAGE, GAT, GIN])
def test_homogeneous_node_task_and_loss_contract(model_class, homogeneous_graph):
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    model = model_class(hidden_dim=8, num_layers=2, max_epochs=2, early_stopping_rounds=None, validation_fraction=0, device="cpu", random_state=3)
    assert clone(model).get_params() == model.get_params()
    model.fit(homogeneous_graph)
    assert model.predict_proba(homogeneous_graph).shape == (8, 2)
    assert model.get_embeddings(homogeneous_graph).shape == (8, 8)
    assert set(model.evaluate(homogeneous_graph)) == {"准确率", "AUC"}


@pytest.mark.parametrize(
    "task,kwargs,expected",
    [
        ("edge", {"edge_label_index": [[0, 1, 2], [1, 2, 3]], "edge_y": [0, 1, 0]}, (3, 2)),
        ("subgraph", {"subgraph_batch": [0, 0, 1, 1, 2, 2, 2, 2], "y": [0, 1, 0]}, (3, 2)),
        ("graph", {"batch": [0, 0, 0, 0, 1, 1, 1, 1], "y": [0, 1]}, (2, 2)),
    ],
)
def test_task_heads(task, kwargs, expected, homogeneous_graph):
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    graph = GraphData(homogeneous_graph.x, homogeneous_graph.edge_index, **kwargs)
    model = GraphSAGE(task=task, hidden_dim=8, max_epochs=1, early_stopping_rounds=None, validation_fraction=0, device="cpu").fit(graph)
    assert model.predict_proba(graph).shape == expected


def test_heterogeneous_node_task_and_deductive_alias():
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    graph = HeteroGraphData(
        {"客户": np.ones((3, 2)), "设备": np.ones((2, 2))},
        {("客户", "使用", "设备"): [[0, 1], [0, 1]], ("设备", "关联", "客户"): [[0, 1], [1, 2]]},
        y_dict={"客户": [0, 1, 0]},
        train_mask_dict={"客户": [1, 1, 0]},
    )
    model = HGT(target_type="客户", mode="deductive", hidden_dim=8, max_epochs=1, early_stopping_rounds=None, validation_fraction=0, device="cpu").fit(graph)
    assert model.learning_mode_ == "transductive"
    assert model.predict_proba(graph).shape == (3, 2)
    assert model.get_embeddings(graph)["客户"].shape == (3, 8)
