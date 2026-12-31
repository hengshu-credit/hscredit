"""用原始行逐对校验快照、双层边权、预测对齐和消息的时间方向。"""

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from hscredit import GCN, GraphSAGE, TemporalGraphBuilder, TemporalGraphData, from_pyg, to_pyg


def orders():
    return pd.DataFrame(
        {
            "放款时间": [
                "2026-01-05 09:00",
                "2026-01-01 22:00",
                "2026-01-01 09:00",
                "2026-01-01 09:00",
                "2026-01-03 07:00",
                "2026-01-04 21:00",
                "2026-01-08 12:00",
            ],
            "客户": list("甲乙甲丙乙甲丁"),
            "分数": [0.5, 0.1, 0.7, 0.9, 0.4, 0.3, 0.8],
            "标签": [0, 1, 0, 1, 1, 1, 1],
        },
        index=[9, 9, 5, 4, 2, 1, 7],
    )


def _pairs(index, weights):
    assert len(weights) == index.shape[1]
    return {tuple(pair): weight for pair, weight in zip(index.T, weights)}


def test_strict_snapshot_stable_order_and_daily_reciprocals():
    data = orders()
    builder = clone(TemporalGraphBuilder(["分数"], target="标签", cutoff="2026-01-04 21:00"))
    graph = builder.fit_transform(data)
    assert isinstance(graph, TemporalGraphData) and graph.task == "node"
    assert graph.node_positions.tolist() == graph.target_frame["源行号"].tolist() == [2, 3, 1, 4]
    np.testing.assert_allclose(graph.x[:, 0], [0.7, 0.9, 0.1, 0.4])
    assert graph.y.tolist() == [0, 1, 1, 1]
    assert _pairs(graph.edge_index, graph.edge_weight) == {
        (0, 2): 1,
        (1, 2): 1,
        (0, 3): 0.5,
        (1, 3): 0.5,
        (2, 3): 0.5,
    }
    earlier = builder.transform(data.drop(columns="标签"), cutoff="2026-01-01 22:00")
    assert earlier.y is None and earlier.num_nodes == 2 and earlier.edge_index.shape == (2, 0)
    with pytest.raises(ValueError, match="之前没有"):
        builder.transform(data, cutoff="2026-01-01")


@pytest.mark.parametrize("freq,weight", [("2D", 0.5), ("12h", 1 / 8), ("H", 1 / 96), ("W", 1), ("30min", 1 / 192)])
def test_pandas_freq(freq, weight):
    graph = TemporalGraphBuilder(["分数"], freq=freq).fit_transform(orders().iloc[[2, 0]])
    assert graph.edge_weight[0] == pytest.approx(weight)


@pytest.mark.parametrize("freq", ["M", "MS"])
def test_months_are_calendar_periods(freq):
    data = orders().iloc[:2].assign(放款时间=["2024-01-31 23:00", "2024-03-01 00:00"])
    graph = TemporalGraphBuilder(["分数"], freq=freq).fit_transform(data)
    assert graph.edge_weight.tolist() == [0.5]


def test_per_order_history_and_user_pool_obey_cutoff():
    data = orders().assign(回溯=lambda d: d["放款时间"].copy())
    data.iloc[0, -1] = "2026-01-03 07:00"
    data.iloc[4, -1] = "2025-12-31 00:00"
    builder = TemporalGraphBuilder(["分数"], cutoff_col="回溯", target="标签")
    node = builder.fit_transform(data)
    times = pd.to_datetime(data.放款时间).tolist()
    bounds = pd.to_datetime(data.回溯).tolist()
    expected = {(i, j) for i, a in enumerate(times) for j, b in enumerate(times) if a < min(b, bounds[j])}
    assert set(map(tuple, node.node_positions[node.edge_index].T)) == expected

    builder.set_params(user_col="客户")
    graph = builder.fit_transform(data, y=np.arange(len(data)) + 0.75)
    # 甲的 1 月 4 日订单虽然早于末笔放款，却晚于末笔回溯时间，不能进入池化。
    assert graph.node_positions.tolist() == [2, 3, 4, 0, 6]
    assert graph.batch.tolist() == [2, 0, 1, 2, 3]
    assert graph.target_frame["用户标识"].tolist() == list("丙乙甲丁")
    assert graph.y.tolist() == [3.75, 4.75, 0.75, 6.75]
    assert _pairs(graph.edge_index, graph.edge_weight) == {(0, 3): 0.25}
    assert _pairs(graph.user_edge_index, graph.user_edge_weight) == pytest.approx(
        {
            (0, 2): 1 / 4,
            (0, 3): 1 / 7,
            (1, 3): 1 / 5,
            (2, 3): 1 / 3,
        }
    )


def test_time_masks_keep_simultaneous_orders_together_and_limit_recent_neighbors():
    graph = TemporalGraphBuilder(["分数"], max_neighbors=1).fit_transform(orders())
    masks = graph.time_masks(0.3, 0.3)
    np.testing.assert_array_equal(np.sum(masks, axis=0), np.ones(7))
    times = graph.target_frame["目标时间"]
    assert times[masks[0]].max() < times[masks[1]].min() <= times[masks[1]].max() < times[masks[2]].min()
    assert np.bincount(graph.edge_index[1]).max() == 1
    assert graph.edge_index[0, -1] == 5
    with pytest.raises(ValueError, match="比例"):
        graph.time_masks(0.6, 0.4)


def test_check_size_before_expansion_and_preserve_all_nodes_with_limit():
    data = pd.DataFrame({"放款时间": pd.date_range("2025-01-01", periods=4000, freq="h"), "分数": 1})
    builder = TemporalGraphBuilder(["分数"])
    with pytest.raises(ValueError, match="max_neighbors"):
        builder.fit_transform(data)
    graph = builder.set_params(max_neighbors=2).fit_transform(data)
    assert graph.num_nodes == 4000 and graph.num_edges == 7997


@pytest.mark.parametrize("options", [{"freq": "0D"}, {"freq": "未知"}, {"max_neighbors": -1}, {"target": "分数"}])
def test_reject_invalid_config(options):
    with pytest.raises(ValueError):
        TemporalGraphBuilder(["分数"], **options).fit_transform(orders())


def test_external_label_and_missing_values_are_handled_at_snapshot_boundary():
    frame = orders()
    frame["放款时间"] = pd.to_datetime(frame["放款时间"]).dt.tz_localize("Asia/Shanghai")
    frame.iloc[1, 2] = np.nan
    frame.iloc[6, 2] = np.inf
    builder = TemporalGraphBuilder(["分数"], cutoff="2026-01-08 00:00+08:00")
    graph = builder.fit_transform(frame, y=frame["标签"])
    assert graph.x[2, 0] == 0 and graph.num_nodes == 6
    assert graph.edge_weight[0] == 1
    with pytest.raises(ValueError, match="无穷"):
        builder.transform(frame, cutoff="2026-01-09 00:00+08:00")
    with pytest.raises(ValueError, match="外部标签列"):
        builder.transform(frame, y=frame["分数"])
    with pytest.raises(ValueError, match="时区"):
        builder.transform(frame, cutoff="2026-01-06")


@pytest.mark.parametrize("user", [None, "客户"])
@pytest.mark.parametrize("objective", ["binary", "regression"])
def test_temporal_predictions_use_weights_and_ignore_future_features(user, objective):
    pytest.importorskip("torch_geometric")
    data = orders()
    builder = TemporalGraphBuilder(["分数"], target="标签", user_col=user)
    graph = builder.fit_transform(data)
    model = GCN(
        task=graph.task,
        objective=objective,
        max_epochs=2,
        num_layers=1,
        hidden_dim=4,
        validation_fraction=0,
        device="cpu",
        random_state=29,
    ).fit(graph)
    predict = model.predict_proba if objective == "binary" else model.predict
    expected = predict(graph)
    assert len(expected) == graph.num_targets and np.isfinite(expected).all()
    # 仅改变末笔放款特征，较早目标的结果不变。
    data.iloc[-1, 2] = 1000
    changed = predict(builder.transform(data.drop(columns="标签")))
    np.testing.assert_allclose(changed[:-1], expected[:-1], atol=1e-6)
    assert not np.allclose(changed[-1], expected[-1])
    restored = from_pyg(to_pyg(graph))
    np.testing.assert_allclose(predict(restored), expected, atol=1e-6)
    np.testing.assert_allclose(pickle.loads(pickle.dumps(model)).predict(graph), model.predict(graph))
    for weights in ([graph.edge_weight] if not user else [graph.edge_weight, graph.user_edge_weight]):
        original = weights.copy()
        weights[:] *= 0.05
        assert not np.allclose(predict(graph), expected)
        weights[:] = original


def test_disallow_ignoring_weights_and_backwards_propagation():
    pytest.importorskip("torch_geometric")
    graph = TemporalGraphBuilder(["分数"], target="标签").fit_transform(orders())
    with pytest.raises(ValueError, match="时序图"):
        GraphSAGE().fit(graph)
    for options in ({"normalization": "batch"}, {"operator_kwargs": {"flow": "target_to_source"}}):
        with pytest.raises(ValueError, match="时序图"):
            GCN(**options).fit(graph)
