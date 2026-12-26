"""全量检查画布工具目录、参数可见范围与真实规划器的连线约定。"""

import json
from collections import Counter

import pandas as pd
import pytest
from jsonschema import Draft202012Validator

from hscredit.web import flow
from hscredit.web.assistant_flow_catalog import CANVAS_GUIDE, FlowCatalog
from hscredit.web.assistant_flow_policy import operator_access, parameter_access, parameter_limit, validate_canvas
from hscredit.web.models import model_catalog
from hscredit.web.storage import Workspace


def invoke(name, **args):
    result = FlowCatalog().call("hscredit_flow_" + name, args)
    raw = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    assert len(raw) <= 19000
    assert not any(fragment in raw for fragment in ["def run(", "def metric(", "import ", "implementation", "metric_code", "target_code", "hub_package", "acquisition", "https://", "http://"])
    return result


def all_pages(name, **args):
    first = invoke(name, **args)
    yield first
    for index in range(2, first["总页数"] + 1):
        yield invoke(name, page=index, **args)


def test_mcp_discovery_covers_live_registry_with_group_and_access_counts():
    tools = FlowCatalog.definitions()
    assert [item["name"] for item in tools] == ["hscredit_flow_catalog", "hscredit_flow_operator"]
    for item in tools:
        Draft202012Validator.check_schema(item["inputSchema"])
        assert not item["inputSchema"]["additionalProperties"]
    tools[0]["inputSchema"]["properties"].clear()
    assert "group" in FlowCatalog.definitions()[0]["inputSchema"]["properties"]
    pages = list(all_pages("catalog", page_size=32))
    first = pages[0]
    items = [item for page in pages for item in page["算子"]]
    assert len(items) == first["算子总数"] == first["匹配数"] == len(flow.OPERATORS)
    assert {item["op"] for item in items} == set(flow.OPERATORS)
    assert {group["分组"]: group["总数"] for group in first["分组"]} == Counter(entry[1] for entry in flow.OPERATORS.values())
    assert first["权限允许数"] == sum(not operator_access(op) for op in flow.OPERATORS)
    assert first["可用算子数"] == sum(item["可用"] for item in items) == sum(group["可用数"] for group in first["分组"])
    enabled = [row["op"] for page in all_pages("catalog", available_only=True) for row in page["算子"]]
    assert enabled == [item["op"] for item in items if item["可用"]]
    assert all(item["可用"] != bool(item["限制"]) for item in items)


def test_every_allowed_node_example_passes_parameter_schema_and_policy():
    # 此处只校验各个节点，完整接线与字段传播在下方独立验证。
    columns = [{"name": field, "kind": "numeric"} for field in ("评分", "年龄", "金额", "FPD", "客户编号")]
    for op in flow.OPERATORS:
        entry = invoke("operator", op=op, page_size=32)
        assert entry["op"] == op and entry["名称"] == flow.OPERATORS[op][0]
        assert entry["权限允许"] == (not operator_access(op))
        if not entry["可用"]:
            assert entry["限制"] and "示例节点" not in entry and "参数" not in entry
            continue
        params = dict(entry["参数"])
        for n in range(2, entry["总页数"] + 1):
            params.update(invoke("operator", op=op, page=n, page_size=32)["参数"])
        assert len(params) == entry["参数总数"]
        for path in params:
            if "." in path:
                assert not parameter_access(path.split(".", 1)[1])
        example = entry["示例节点"]
        assert example["op"] == op
        graph = op in {"graph_dataset", "graph_search", "split_graph", "graph_report"} or flow.operator_family(op) == "train_graph"
        metadata = {"id": "a" * 32, "revision": 2, "kind": "graph" if graph else "frame", "columns": columns}
        source = flow.FlowNode(id="s", op="graph_dataset" if graph else "pandas_frame", params={"dataset_id": metadata["id"], "revision": 2}, x=0, y=0)
        nodes = [source]
        if op == source.op:
            assert params == example["params"] == {}
        else:
            nodes.append(flow.FlowNode(**example, x=200, y=0))
        validate_canvas(flow.FlowGraph(version=2, nodes=nodes), metadata)


def test_search_by_group_name_and_dynamic_port_types():
    assert invoke("catalog", group="分类模型", query="logisticregression", available_only=True)["算子"][0]["op"] == "LogisticRegression"
    assert "ScoreCard" in {entry["op"] for entry in invoke("catalog", group="评分卡")["算子"]}
    assert invoke("catalog", query="不存在的算子名")["匹配数"] == 0
    assert invoke("catalog", page=999)["算子"] == []
    assert "split_random" in {entry["op"] for entry in invoke("catalog", input_type="frame", output_type="samples")["算子"]}
    assert "IVSelector" in {entry["op"] for entry in invoke("catalog", input_type="pipeline", output_type="fitted", page_size=32)["算子"]}
    assert invoke("catalog", input_type="graph_model", output_type="report")["算子"][0]["op"] == "graph_report"
    assert all(row["类型"] == ["frame"] for row in invoke("operator", op="merge_frames")["输入端口"])
    choices = invoke("operator", op="comparison_report")["输入端口"]
    assert {row["id"] for row in choices if row["可多接"]} == {"model", "sample"}
    assert {p["id"]: p["类型"] for p in invoke("operator", op="label_definition")["输出端口"]} == {"out": ["label_config"], "data": ["frame"]}
    assert {"train", "test", "@samples"} == {port["id"] for port in invoke("operator", op="split_stratified")["输出端口"]}
    assert "@samples" in CANVAS_GUIDE and "label_definition" in CANVAS_GUIDE


def test_nested_fields_and_installed_estimator_parameters_match_platform():
    split = invoke("operator", op="split_random")["参数"]["parts"]
    assert {"name", "ratio", "id", "condition"} == set(split["元素"]["字段"])
    assert [row["id"] for row in split["默认值"]] == ["train", "test"]
    label = invoke("operator", op="label_definition")["参数"]
    assert "python" not in label["label_mode"]["可选值"]
    assert "field" in str(label["target"]) and "operator" in str(label["target"])
    pages = list(all_pages("operator", op="LogisticRegression", page_size=4))
    params = {k: v for page in pages for k, v in page["参数"].items()}
    assert len(params) == pages[0]["参数总数"]
    assert params["params.C"]["默认值"] == model_catalog()["logistic"]["params"]["C"]
    assert params["params.max_iter"]["最大值"] == parameter_limit("max_iter")
    assert "fit_params.sample_weight" in params
    fitted = invoke("operator", op="LogisticRegression", query="fit_params.sample_weight")
    assert list(fitted["参数"]) == ["fit_params.sample_weight"]
    assert "options.threshold" in invoke("operator", op="IVSelector")["参数"]
    assert "params.alpha" in invoke("operator", op="Ridge")["参数"]
    search = invoke("operator", op="configure_search")["参数"]
    assert "custom" not in str(search["metric"]["可选值"])
    assert "hub" not in search["sampler"]["可选值"] and "grid" in search["sampler"]["可选值"]
    assert search["cv"]["最大值"] == 10 and search["n_trials"]["最大值"] == 64


def test_build_valid_binary_graph_from_operator_examples(tmp_path):
    workspace = Workspace(tmp_path)
    frame = pd.DataFrame({"评分": range(100), "年龄": range(18, 118), "FPD": [0, 1] * 50})
    ds = workspace.add_dataset(frame, "助手目录测试")
    ops = ["pandas_frame", "label_definition", "field_set", "split_stratified", "IVSelector", "QuantileBinning", "WOEEncoder", "LogisticRegression", "evaluate_report"]
    nodes, edges = [], []
    for index, op in enumerate(ops):
        info = invoke("operator", op=op)
        params = info["示例节点"]["params"]
        if index == 0:
            params.update(dataset_id=ds["id"], revision=ds["revision"])
        else:
            port = {"label_definition": "data", "split_stratified": "@samples"}.get(ops[index - 1], "out")
            edges.append(flow.FlowEdge(source=ops[index - 1], target=op, source_port=port))
        nodes.append(flow.FlowNode(id=op, op=op, params=params, x=index * 240, y=0))
    graph = flow.FlowGraph(version=2, nodes=nodes, edges=edges)
    validate_canvas(graph, ds)
    steps = flow.plan_graph(graph, set(frame.columns), (ds["id"], ds["revision"]), workspace)
    assert steps[-1][0].op == "evaluate_report"
    assert all(op in {step[0].op for step in steps} for op in ops)


@pytest.mark.parametrize(
    "tool,params",
    [
        ("catalog", {"page": True}),
        ("catalog", {"page_size": 33}),
        ("catalog", {"group": ["分类模型"]}),
        ("catalog", {"implementation": True}),
        ("operator", {}),
        ("operator", {"op": "../file"}),
        ("operator", {"op": "pandas_frame", "dataset_id": "a" * 32}),
        ("invalid", {}),
    ],
)
def test_invalid_arguments_are_rejected(tool, params):
    with pytest.raises(ValueError):
        invoke(tool, **params)
