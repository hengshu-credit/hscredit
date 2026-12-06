"""验证数据集端口、划分归属及多快照按行合并的运行和重放语义。"""

import runpy

import pandas as pd
import pytest

from hscredit.web.flow import FlowGraph, plan_graph, run_flow
from hscredit.web.flow_operators import concat_frames, merge_frames, save_frames, split_dataset
from hscredit.web.storage import Workspace

PARTS = [{"id": "early", "name": "较早", "ratio": 0.5}, {"id": "late", "name": "较晚", "ratio": 0.5}]


@pytest.mark.parametrize("how", ["left", "right", "inner", "outer"])
def test_merge_composite_keys_multiplicity_and_suffixes(how):
    left = pd.DataFrame({"客户": [1, 1, 2, None], "月份": [2, 2, 3, 1], "额度": [30, 60, 80, 10]})
    right = pd.DataFrame({"IIN": [1, 1, 3, None], "月份": [2, 2, 4, 1], "额度": [7, 9, 8, 5]})
    args = dict(how=how, left_on=["客户", "月份"], right_on=["IIN", "月份"], suffixes=("_旧", "_新"))
    pd.testing.assert_frame_equal(merge_frames(left, right, **args), left.merge(right, **args))
    pd.testing.assert_frame_equal(merge_frames(left, left, on="客户", how=how), left.merge(left, on="客户", how=how))


def test_merge_rejects_missing_conflicting_and_oversized_keys(monkeypatch):
    from hscredit.web import storage

    data = pd.DataFrame({"键": [1] * 4, "值": [0] * 4})
    with pytest.raises(ValueError, match="右表缺少关联键"):
        merge_frames(data, data, left_on="键", right_on="标识")
    with pytest.raises(ValueError, match="只能选择一种"):
        merge_frames(data, data, on="键", left_on="键")
    with pytest.raises(ValueError, match="字段重名"):
        merge_frames(data.assign(值_x=1), data, on="键")
    monkeypatch.setattr(storage, "MAX_DATASET_ROWS", 12)
    with pytest.raises(ValueError, match="结果超过"):
        merge_frames(data, data, on="键")


def test_concrete_split_and_keyed_merge_replay(tmp_path, monkeypatch):
    ws = Workspace(tmp_path / "ws")
    left = pd.DataFrame({"客户": range(24), "类别": ["甲", "乙"] * 12})
    right = pd.DataFrame({"编码": range(24), "金额": [v * 3 for v in range(24)]})
    a, b = [ws.add_dataset(frame, name)["id"] for frame, name in [(left, "左表"), (right, "右表")]]

    def node(id, op, **params):
        return dict(id=id, op=op, x=0, y=0, params=params)

    graph = FlowGraph(nodes=[node("a", "pandas_frame", dataset_id=a), node("b", "pandas_frame", dataset_id=b), node("s", "split_stratified", parts=PARTS, stratify="类别"), node("m", "merge_frames", how="left", left_on="客户", right_on="编码")], edges=[dict(source="a", target="s"), dict(source="b", target="m", target_port="right"), dict(source="s", source_port="late", target="m", target_port="left")])
    out = tmp_path / "out"
    out.mkdir()
    result = run_flow(ws, dict(dataset_id=a, dataset_revision=1, flow_graph=graph.dict()), out, lambda *_: None)
    [file] = [n for n in result["artifacts"] if n.endswith(".parquet")]
    frame = pd.read_parquet(out / file)
    assert frame["类别"].value_counts().to_dict() == {"甲": 6, "乙": 6}
    assert (frame["金额"] == frame["客户"] * 3).all()
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    replay = runpy.run_path(str(out / "flow.py"))["output"]
    pd.testing.assert_frame_equal(frame, pd.read_parquet(replay / file))


@pytest.mark.parametrize("mode,columns", [("inner", ["共"]), ("left", ["甲", "共"]), ("right", ["共", "乙"]), ("outer", ["甲", "共", "乙"])])
def test_concat_schema_and_rows(mode, columns):
    left = pd.DataFrame({"甲": [2, 2], "共": ["A", "A"]})
    right = pd.DataFrame({"共": ["B"], "乙": [3]})
    result = concat_frames(left, right, join=mode)
    assert list(result) == columns
    assert result["共"].tolist() == ["A", "A", "B"] and list(result.index) == [0, 1, 2]
    if "乙" in result:
        assert result["乙"].isna().tolist() == [True, True, False]
    if "甲" in result:
        assert result["甲"].isna().tolist() == [False, False, True]


def test_inner_without_shared_columns_preserves_all_rows_on_export(tmp_path):
    result = concat_frames(pd.DataFrame({"甲": [1, 1]}), pd.DataFrame({"乙": [2]}), join="inner")
    assert result.shape == (3, 0)
    [file] = save_frames(result, tmp_path, "n3")
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / file), result, check_index_type=False)


def test_splits_use_original_rows_and_named_outputs():
    data = pd.DataFrame({"客户": list("aabbccdd"), "日期": pd.date_range("2025-01-01", periods=8), "标签": [0, 1] * 4})
    for method, config in [("random", {"stratify": "标签"}), ("group", {"group_col": "客户"}), ("time", {"time_col": "日期"}), ("time", {"time_col": "日期", "time_mode": "cutoff", "cutoffs": ["2025-01-05"]}), ("oot", {"time_col": "日期", "oot_start": "2025-01-05"}), ("condition", {})]:
        parts = [{**PARTS[0], "condition": {"type": "leaf", "field": "客户", "operator": "in", "value": ["a", "b"]}}, PARTS[1]]
        out = split_dataset(data, parts=parts, method=method, **config)
        a, b = out["early"], out["late"]
        assert not set(a.index) & set(b.index)
        pd.testing.assert_frame_equal(pd.concat([a, b]).sort_index(), data)
        if method == "group":
            assert not set(a["客户"]) & set(b["客户"])
        if method in {"time", "oot", "condition"}:
            assert list(b.index) == [4, 5, 6, 7]


def test_multi_source_flow_port_order_codegen_and_replay(tmp_path, monkeypatch):
    ws = Workspace(tmp_path / "ws")
    a = ws.add_dataset(pd.DataFrame({"共": list(range(8)), "日期": pd.date_range("2025-01-01", periods=8)}), "甲")
    b = ws.add_dataset(pd.DataFrame({"乙": ["b", "b"], "共": [0, 0]}), "乙")

    def node(key, op, p):
        return {"id": key, "op": op, "params": p, "x": 0, "y": 0}

    def source(key, ds):
        return node(key, "pandas_frame", {"dataset_id": ds["id"], "revision": 1})

    nodes = [source("a", a), source("b", b), node("parts", "split_dataset", {"parts": PARTS, "method": "time", "time_col": "日期"}), node("merged", "concat_frames", {"join": "right"})]
    edges = [{"source": "a", "target": "parts"}, {"source": "parts", "source_port": "late", "target": "merged", "target_port": "right"}, {"source": "b", "target": "merged", "target_port": "left"}]
    graph = FlowGraph(nodes=nodes, edges=edges)
    conf = {"dataset_id": a["id"], "dataset_revision": 1, "flow_graph": graph.dict()}
    dest = tmp_path / "run"
    dest.mkdir()
    result = run_flow(ws, conf, dest, lambda *_: None)
    parquet = next(f for f in result["artifacts"] if f.endswith(".parquet"))
    output = pd.read_parquet(dest / parquet)
    assert list(output) == ["共", "日期"] and output["共"].tolist() == [0, 0, 4, 5, 6, 7]
    assert output["日期"].isna().tolist() == [True, True, False, False, False, False]
    code = (dest / "flow.py").read_text(encoding="utf-8")
    assert "['late']" in code
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    replay = runpy.run_path(str(dest / "flow.py"))["output"]
    pd.testing.assert_frame_equal(output, pd.read_parquet(replay / parquet))
    graph.edges[1].source_port = "removed"
    with pytest.raises(ValueError, match="输出端口"):
        plan_graph(graph, set(), (a["id"], 1), ws)


def test_forked_flow_releases_sources_before_running_join(tmp_path, monkeypatch):
    import gc
    import weakref
    from hscredit.web import flow

    ws = Workspace(tmp_path / "ws")
    a, b = [ws.add_dataset(pd.DataFrame({"值": [v]}), str(v)) for v in (1, 2)]
    nodes = [dict(id=key, op="pandas_frame", params={"dataset_id": item["id"], "revision": 1}, x=0, y=0) for key, item in (("a", a), ("b", b))]
    nodes += [dict(id=key, op="concat_frames", params={}, x=0, y=0) for key in ("left", "right", "join")]
    edges = [dict(source=src, target=dst, target_port=port) for dst, srcs in (("left", ("a", "b")), ("right", ("b", "a")), ("join", ("left", "right"))) for port, src in zip(("left", "right"), srcs)]
    execute = flow.execute_step
    sources = {}

    def observe(node, *args, **kwargs):
        if node.id == "join":
            gc.collect()
            assert set(sources) == {"a", "b"} and all(ref() is None for ref in sources.values())
        result = execute(node, *args, **kwargs)
        if node.id in {"a", "b"}:
            sources[node.id] = weakref.ref(result)
        return result

    monkeypatch.setattr(flow, "execute_step", observe)
    result = run_flow(ws, {"dataset_id": a["id"], "dataset_revision": 1, "flow_graph": {"nodes": nodes, "edges": edges}}, tmp_path, lambda *_: None)
    (filename,) = [f for f in result["artifacts"] if f.endswith(".parquet")]
    assert pd.read_parquet(tmp_path / filename)["值"].tolist() == [1, 2, 2, 1]
