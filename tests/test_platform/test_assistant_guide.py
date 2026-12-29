"""使用指南检索、公开签名、演示结果和无数据会话的权限边界。"""

import json
import math
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

import hscredit
from hscredit._public_api import EXPORTS
from hscredit.web import assistant, create_app
from hscredit.web.assistant_guide import PAGES, AssistantGuide, guide_items


def lookup(**arguments):
    return AssistantGuide.call("hscredit_guide", arguments)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("HSCredit 和 Web 平台分别能做什么", "overview"),
        ("使用指南", "assistant"),
        ("如何在 Web 里做等频分箱？", "binning"),
        ("IV 筛选", "selection"),
        ("为什么要做 WOE 编码", "woe"),
        ("ＡＵＣ和ks怎么看", "metrics"),
        ("什么是 DPD7+", "dpd"),
        ("怎么对比模型", "compare"),
        ("hscredit.OptimalBinning.fit", "binning"),
        ("feature_bin_stats", "binning"),
        ("Rule.report", "rules"),
        ("如何发布服务", "services"),
        ("查看报告", "tasks"),
        ("怎么查看画布算子", "flow"),
    ],
)
def test_module_hint_does_not_override_an_explicit_question(question, expected):
    assert guide_items(question, "datasets")[0]["id"] == expected


def test_topics_are_searchable_and_consistent_with_the_installed_package():
    items = guide_items()
    assert len(items) == len({item["id"] for item in items})
    assert {item["page"] for item in items} == set(PAGES)
    for page in PAGES:
        assert guide_items(page=page)[0]["page"] == page
    for item in items:
        assert 2 <= len(item["steps"]) <= 4 and all(item["steps"])
        assert all(item[key] for key in ("title", "what", "why", "demo"))
        assert set(item["api"]) <= set(EXPORTS["hscredit"])
        assert guide_items(item["title"])[0] == item
        receipt = lookup(query=item["title"])
        assert receipt["主题"][0]["怎么做"] == item["steps"]
        assert receipt["主题"][0]["演示"] == item["demo"]
        assert len(receipt["主题"]) <= 2
        assert len(json.dumps(receipt, ensure_ascii=False)) < 4000
    for word in ["active", "tasks", "unknown_api", ".*"]:
        assert guide_items(word) == []
        assert lookup(query=word)["提示"]


def test_api_reference_uses_registered_symbols_and_never_runs_code(monkeypatch):
    schema = AssistantGuide.definitions()[0]["inputSchema"]
    Draft202012Validator.check_schema(schema)
    assert not schema["additionalProperties"]
    assert lookup()["版本"] == hscredit.__version__
    assert "max_n_bins=5" in lookup(api="OptimalBinning")["接口"]["签名"]
    assert "overdue_operator='>'" in lookup(query="hscredit.Rule.report")["接口"]["签名"]
    assert "fit(" in lookup(api="OptimalBinning.fit")["接口"]["签名"]
    assert lookup(api="ks_plot")["接口"]["名称"] == "hscredit.ks_plot"
    assert "figsize=(16, 8)" in lookup(api="ks_plot")["接口"]["签名"]
    monkeypatch.setattr(hscredit.Rule, "do_not_invoke", property(lambda self: pytest.fail("不能触发描述符")), raising=False)
    assert "接口" not in lookup(api="Rule.do_not_invoke")
    assert "接口" not in lookup(api="NoSuchClass.fit")
    for args in [{"api": "__dict__"}, {"api": "Rule.__init__"}, {"api": "os.chdir('x')"}, {"page": "#tasks"}, {"path": "/"}, {"query": "a" * 101}]:
        with pytest.raises(ValueError):
            lookup(**args)


def test_mixed_questions_keep_a_relevant_example_without_duplicating_code():
    for question in ("请用 Python 演示分箱，目标变量是 FPD", "分箱和 WOE 怎么做"):
        examples = [item["Python示例"] for item in lookup(query=question)["主题"] if "Python示例" in item]
        assert len(examples) == 1 and "feature_bin_stats" in examples[0]


def test_builtin_examples_match_the_synthetic_rows(capsys):
    examples = {item["id"]: item["python"] for item in guide_items() if "python" in item}
    assert {"binning", "woe", "metrics", "psi", "rules", "dpd"} <= examples.keys()
    for topic, source in examples.items():
        # 只运行随库发布的固定示例，不接受外部输入。
        env = {}
        exec(source, env)
        output = capsys.readouterr().out
        assert output
        if topic in {"binning", "woe"}:
            table = env["table"]
            assert list(table["样本总数"]) == [3, 3]
            assert list(table["坏样本数"]) == [2, 1]
            assert list(table["分档WOE值"]) == pytest.approx([math.log(2), -math.log(2)], abs=0.0001)
        elif topic == "rules":
            assert list(env["table"]["坏样本率"]) == pytest.approx([2 / 3, 1 / 3], abs=0.0001)
        elif topic == "dpd":
            assert list(env["table"][("MOB1 7+", "坏样本数")]) == [1, 0]
        elif topic == "metrics":
            # 三个坏样本分别排在 3、2、0 个好样本之前。
            assert [float(row.split()[-1]) for row in output.splitlines()] == pytest.approx([1 / 3, 5 / 9])
        elif topic == "psi":
            same, shifted = [float(row.split()[-1]) for row in output.splitlines()]
            assert same == 0 and shifted > 0


def test_unbound_guide_needs_neither_node_nor_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(assistant.shutil, "which", lambda _: None)
    with TestClient(create_app(tmp_path, token="a" * 24)) as client:
        url = "/api/assistant/guide"
        assert client.get(url).status_code == 401
        client.headers["Authorization"] = "Bearer " + "a" * 24
        monkeypatch.setattr(client.app.state.workspace, "dataset_version", Mock(side_effect=AssertionError))
        assert client.get(url, params={"page": "#tasks/abc"}).status_code == 400
        assert client.get(url, params={"query": "a" * 101}).status_code == 422
        data = client.get(url, params={"page": "model", "query": "分箱"}).json()
        assert data["items"][0]["id"] == "binning"
        assert data["pages"] == PAGES
        assert "keywords" not in data["items"][0]
        tool = {"name": "hscredit_guide", "arguments": {"query": "分箱"}}
        chat = "/api/assistant/chat"
        response = client.post(chat, json={"tool": tool})
        events = [json.loads(line) for line in response.iter_lines()]
        assert [e["type"] for e in events] == ["tool_start", "tool_result", "done"]
        assert events[1]["result"]["主题"][0]["是什么"] == data["items"][0]["what"]
        for binding in [{"dataset_id": "a" * 32}, {"revision": 1}]:
            assert client.post(chat, json={"tool": tool, **binding}).status_code == 400
        for name in ["hscredit_fields", "hscredit_run_skill", "hscredit_flow_list", "hscredit_flow_save", "hscredit_flow_run", "hscredit_submit_job"]:
            assert client.post(chat, json={"tool": {"name": name, "arguments": {}}}).status_code == 400
        assert not client.app.state.assistant_web.processes


@pytest.mark.parametrize("bound,graph", [(False, False), (True, False), (True, True)])
def test_native_and_sdk_advertise_only_their_actual_handlers(bound, graph):
    binding = assistant._WebBinding(dataset_id="a" * 32, revision=1) if bound else assistant._WebBinding()
    tools = assistant._TurnTools(None, binding, None, graph=graph)
    names = {spec["name"] for spec in assistant._definitions(graph, bound)}
    assert set(tools.handlers) == names
    assert "hscredit_guide" in names
    assert ("hscredit_flow_run" in names) == bound
    assert ("hscredit_target" in names) == (bound and not graph)
    assert not tools.execute("hscredit_guide", {"query": "图模型"})["error"]
    if not bound:
        assert names == {"hscredit_datasets", "hscredit_recent_jobs", "hscredit_skills", "hscredit_guide", "hscredit_flow_catalog", "hscredit_flow_operator"}
        assert tools.execute("hscredit_flow_run", {})["error"]


@pytest.mark.parametrize("kind", ["general", "table", "graph"])
def test_native_modes_limit_tools_and_context_by_snapshot(kind):
    snapshot = {}
    if kind == "table":
        snapshot = {"revision": 3, "rows": 150, "columns": ["样本字段名"]}
    if kind == "graph":
        snapshot = {"kind": "graph", "revision": 3, "graph": {"graph_type": "homogeneous", "task": "node"}}
    definitions = assistant._definitions(kind == "graph", bool(snapshot))
    available = {tool["name"] for tool in definitions}
    modes = assistant._presets(snapshot, definitions)
    by_id = {mode["id"]: mode for mode in modes}
    assert len(by_id) == len(modes) == (6 if kind == "table" else 5)
    assert modes[0]["id"] == "standard" and set(modes[0]["tools"]) == available
    for mode in modes:
        assert mode["name"] and mode["description"]
        assert set(mode["tools"]) <= available
        assert "样本字段名" not in mode["instruction"]
        if mode["id"] != "standard":
            assert mode["name"] in mode["instruction"]
            assert ("hscredit_submit_job" in mode["tools"]) == (kind == "table" and mode["id"] == "hs-web")
    guide = {"hscredit_guide"}
    catalog = guide | {"hscredit_flow_catalog", "hscredit_flow_operator"} | ({"hscredit_datasets", "hscredit_recent_jobs"} if kind == "general" else set())
    for key in ("hs-explain", "hs-python"):
        assert set(by_id[key]["tools"]) == guide
        assert "版本 3" not in by_id[key]["instruction"]
    assert ("hs-analysis" in by_id) == (kind == "table")
    if kind == "table":
        read = guide | {"hscredit_fields", "hscredit_target", "hscredit_binning", "hscredit_skills", "hscredit_run_skill", "hscredit_jobs", "hscredit_job", "hscredit_profile", "hscredit_trend", "hscredit_rule_compare"}
        assert set(by_id["hs-analysis"]["tools"]) == read
        assert set(by_id["hs-web"]["tools"]) == read | {"hscredit_plan_job", "hscredit_submit_job"}
    else:
        assert set(by_id["hs-web"]["tools"]) == catalog
    flow = set(by_id["hs-flow"]["tools"])
    assert catalog <= flow
    assert ("hscredit_flow_save" in flow) == bool(snapshot)
    assert ("hscredit_flow_run" in flow) == bool(snapshot)
    assert ("hscredit_fields" in flow) == (kind == "table")
    if kind == "graph":
        assert "图数据版本 3" in by_id["hs-flow"]["instruction"]
