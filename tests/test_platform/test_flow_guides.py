"""核对文档是否覆盖实际算子，以及多分支生成代码的可读性与回放语义。"""

import ast
from collections import Counter
import importlib
import inspect
from pathlib import Path
import re
import runpy

import pandas as pd

from hscredit.web.flow import OPERATORS, operator_catalog, run_flow
from hscredit.web.storage import Workspace


def test_registered_guides_have_current_examples():
    directory = Path(__file__).resolve().parents[2] / "docs" / "flow-operators"
    chapters = "\n".join(p.read_text(encoding="utf8") for p in directory.glob("*.md"))
    headings = re.findall(r"^## [^\n]+ `([A-Za-z_][A-Za-z0-9_]*)`$", chapters, re.M)
    assert Counter(headings) == Counter(OPERATORS.keys())
    modules = {
        alias: importlib.import_module("hscredit.web." + module)
        for alias, module in {
            "flow": "flow_operators",
            "sources": "flow_sources",
            "custom": "custom_operators",
            "selection": "flow_selectors",
        }.items()
    }
    for key, entry in operator_catalog().items():
        guide = entry["guide"]
        assert guide["purpose"] and guide["usage"]
        section = chapters.split(" `" + key + "`\n", 1)[1].split("\n## ", 1)[0]
        assert "```python\n" + guide["example"] + "\n```" in section
        tree = ast.parse(guide["example"])
        calls = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and isinstance(n.func.value, ast.Name)
            and n.func.value.id in modules
        ]
        assert calls, key
        for call in calls:
            fn = getattr(modules[call.func.value.id], call.func.attr)
            inspect.signature(fn).bind(
                *[None for _ in call.args], **{kw.arg: None for kw in call.keywords if kw.arg}
            )


def test_multibranch_code_shares_only_the_immutable_python_source(tmp_path, monkeypatch):
    ws = Workspace(tmp_path / "ws")
    ids = [
        ws.add_dataset(pd.DataFrame({"天数": v}), str(i))["id"] for i, v in enumerate([[0, 31], [5, 30, 45]])
    ]
    code = 'target = {\n    "坏样本": lambda df: df["天数"].gt(30),\n}'

    def node(id, op, **params):
        return dict(id=id, op=op, x=0, y=0, params=params)

    graph = dict(
        version=2,
        nodes=[
            node("a", "pandas_frame", dataset_id=ids[0]),
            node("b", "pandas_frame", dataset_id=ids[1]),
            node("y", "label_definition", label_mode="python", target_code=code),
        ],
        edges=[dict(source="a", target="y"), dict(source="b", target="y", target_port="in_2")],
    )
    result = run_flow(
        ws, dict(flow_graph=graph, dataset_id=ids[0], dataset_revision=1), tmp_path, lambda *_: None
    )
    script = tmp_path / "flow.py"
    text = script.read_text(encoding="utf8")
    assert text.count(code) == 1 and text.count("target_code=labeled_data_target_code") == 2
    assert "flow.label_definition(source_data" in text or "    source_data," in text
    assert "positive_label=" not in text and "evaluation_targets=" not in text
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    replay = runpy.run_path(str(script))["output"]
    files = [f for f in result["artifacts"] if f.endswith(".parquet")]
    assert len(files) == 2
    manifest = result["node_outputs"]["y"]
    assert set(manifest["files"]) == set(files)
    assert set(manifest["ports"]) == {"data", "data_2"}
    for file in files:
        actual = pd.read_parquet(tmp_path / file)
        pd.testing.assert_frame_equal(actual, pd.read_parquet(replay / file))
        assert actual["坏样本"].tolist() == actual["天数"].gt(30).astype(int).tolist()


def test_default_split_stays_short_and_modified_ports_are_explicit(tmp_path):
    from hscredit.web.flow import FlowNode, flow_code
    from hscredit.web.flow_operators import default_flow_parts, split_dataset

    n = FlowNode(id="p", op="split_random", x=0, y=0)
    parts = default_flow_parts()
    script = flow_code(
        [(n, {"parts": parts, "method": "random", "seed": 42}, [], "n1")], tmp_path, "sample", 1
    )
    assert "parts=" not in script
    parts[0]["id"] = "development"
    script = flow_code(
        [(n, {"parts": parts, "method": "random", "seed": 42}, [], "n1")], tmp_path, "sample", 1
    )
    assert "'development'" in script and "parts=" in script
    data = pd.DataFrame({"x": range(100)})
    defaults = split_dataset(data)
    explicit = split_dataset(data, parts=default_flow_parts())
    for key in defaults:
        pd.testing.assert_frame_equal(defaults[key], explicit[key])


def test_native_operator_references_and_editor_signatures():
    from hscredit.web.flow_python_api import completion_catalog

    catalog = operator_catalog()
    assert catalog["QuantileBinning"]["implementation_api"] == (
        "hscredit.core.binning.OptimalBinning", "hscredit.core.binning.QuantileBinning",
    )
    assert catalog["Ridge"]["implementation_api"] == ("sklearn.linear_model.Ridge",)
    assert catalog["custom_split"]["implementation_api"] == ()
    api = completion_catalog()
    assert "max_n_bins" in api["hscredit.core.binning"]["OptimalBinning"]["params"]
    assert "regularization" in api["hscredit.core.encoders"]["WOEEncoder"]["params"]


def test_flow_source_help_documents_inputs_results_and_examples():
    from textwrap import dedent

    directory = Path(__file__).resolve().parents[2] / "hscredit" / "web"
    for path in [*directory.glob("flow*.py"), directory / "custom_operators.py"]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
            if not isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            label = f"{path.name}::{node.name}"
            doc = ast.get_docstring(node) or ""
            assert all(section in doc for section in ("**参数**", "**输出结果**", "**演示样例**")), label
            if hasattr(node, "args"):
                args = node.args
                for item in [*args.posonlyargs, *args.args, args.vararg, *args.kwonlyargs, args.kwarg]:
                    if item and item.arg not in {"cls", "self"}:
                        assert f":param {item.arg}:" in doc, label
            example = dedent(doc.split(".. code-block:: python", 1)[1]).strip()
            assert ast.parse(example).body, label
