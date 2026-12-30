"""独立建模、特征筛选、规则、绘图技能的公开协议和制品回读。"""

import json
import re
from contextlib import closing
from pathlib import Path

import pandas as pd
import pytest
from jsonschema import Draft202012Validator
from openpyxl import load_workbook
from sklearn.tree import DecisionTreeClassifier

from hscredit.core import viz
from hscredit.skills_runtime import SkillExecutionError, execute_skill
from hscredit.skills_runtime.contracts import ExecutionContext, validate_request
from hscredit.skills_runtime.io import InputResolver
from hscredit.skills_runtime.objects import ObjectRegistry
from hscredit.skills_runtime.operations.components import MODELS, SELECTORS
from hscredit.skills_runtime.operations.extended import _VIZ_NAMES
from hscredit.skills_runtime.registry import ensure_default_operations

SKILLS = Path(__file__).resolve().parents[2] / "skills"


def _schema(name):
    return json.loads((SKILLS / name / "schemas/request.schema.json").read_text(encoding="utf-8"))


def _run(path, skill, operation, params, objects, **output):
    request = {
        "version": "1",
        "operation": operation,
        "inputs": {name: {"kind": "object_ref", "ref": name} for name in objects},
        "parameters": params,
        "environment": {"mode": "current", "install_missing": False},
        "output": {"directory": str(path), "name": operation, **output},
    }
    Draft202012Validator(_schema(skill)).validate(request)
    return execute_skill(skill, request, objects=objects)


@pytest.mark.parametrize("skill", ["hsmodel", "hsrule", "hsselect", "hsviz"])
def test_distributed_schema_and_examples_cover_registered_operations(skill):
    schema = _schema(skill)
    Draft202012Validator.check_schema(schema)
    operation = schema["properties"]["operation"]
    assert tuple(operation.get("enum", [operation.get("const")])) == ensure_default_operations().list_operations(skill)
    manual = (SKILLS / skill / "references/operations.md").read_text(encoding="utf-8")
    examples = re.findall(r"```json\n(.*?)\n```", manual, re.S)
    assert examples
    for example in examples:
        Draft202012Validator(schema).validate(json.loads(example))


def test_skill_options_match_available_components():
    for skill, field, names in [("hsmodel", "model", MODELS), ("hsselect", "selector", SELECTORS), ("hsviz", "plot", _VIZ_NAMES)]:
        assert set(_schema(skill)["properties"]["parameters"]["properties"][field]["enum"]) == set(names)
    assert all(callable(getattr(viz, name)) for name in _VIZ_NAMES)


def test_model_predictions_without_label_and_component_artifacts(tmp_path, credit_frame):
    data = credit_frame[["score", "age"]]
    model = DecisionTreeClassifier(max_depth=2, random_state=7).fit(data, credit_frame.target)
    result = _run(tmp_path, "hsmodel", "model_predict", {}, {"data": data, "model": model})
    assert result["summary"]["rows"] == len(data)
    assert result["summary"]["preview"][0]["坏样本概率"] == pytest.approx(model.predict_proba(data)[0, 1])
    loss = _run(tmp_path, "hsmodel", "loss_info", {"loss": "FocalLoss"}, {})
    assert {item["type"] for item in loss["artifacts"]} == {"hscredit-artifact", "json"}
    assert loss["summary"]["name"] == "FocalLoss"


def test_selector_summary_works_with_no_target_or_artifacts():
    objects = {"x": pd.DataFrame({"f0": [1, 2, 3, 4], "f1": [None] * 4})}
    payload = {
        "version": "1",
        "operation": "selector_fit",
        "inputs": {"data": {"kind": "object_ref", "ref": "x"}},
        "parameters": {"selector": "NullSelector", "selector_params": {"target": "label", "n_jobs": 1}},
    }
    registry = ensure_default_operations()
    request = validate_request("hsselect", payload, registry)
    context = ExecutionContext(request, objects, InputResolver(ObjectRegistry(objects)), summary_only=True)
    result = registry.get("hsselect", "selector_fit").handler(context)["summary"]
    assert result["selected"] == ["f0"]
    assert [(row["特征"], row["指标值"]) for row in result["decisions"]] == [("f0", 0), ("f1", 1)]


@pytest.mark.parametrize(
    ("options", "labels"),
    [
        ({}, [0, 0, 0, 1, 1]),
        ({"overdue_operator": ">=", "del_grey": True, "handle_missing_target": "positive"}, [0, 1, 1, 1, 1]),
    ],
)
def test_selector_overdue_drops_outcomes_and_respects_threshold(tmp_path, options, labels):
    frame = pd.DataFrame({"评分": [5, 4, 1, 0, 2, 3], "MOB6": [0, 10, 30, 31, 60, None], "FPD": [0, 0, 0, 1, 1, 1]})
    params = {
        "selector": "IVSelector",
        "selector_params": {"n_jobs": 1, "threshold": 0, "target_rm": False},
        "overdue": ["MOB6"],
        "dpds": [30],
        **options,
    }
    result = _run(tmp_path, "hsselect", "selector_fit", params, {"data": frame})
    summary = result["summary"]
    assert summary["selected"] == ["评分"]
    assert summary["rows"] == len(labels)
    assert summary["label_combinations"] == [{"overdue": "MOB6", "dpd": 30}]
    assert summary["overdue_operator"] == options.get("overdue_operator", ">")
    with closing(load_workbook(result["artifacts"][0]["path"], read_only=True)) as workbook:
        rows = list(workbook.active.values)
        assert rows[1][-2:] == ("评分", summary["target_names"][0])
        assert [row[-1] for row in rows[2:]] == labels


@pytest.mark.parametrize("extra", [{"target": "FPD"}, {"features": ["MOB6"]}, {"features": ["FPD"]}, {"dpds": [0, 30]}])
def test_selector_rejects_ambiguous_labels_and_leakage(tmp_path, extra):
    request = {
        "version": "1",
        "operation": "selector_fit",
        "inputs": {"data": {"kind": "object_ref", "ref": "data"}},
        "parameters": {"overdue": "MOB6", "dpds": 30, **extra},
        "output": {"directory": str(tmp_path)},
    }
    frame = pd.DataFrame({"MOB6": [0, 30, 31], "FPD": [0, 0, 1], "评分": [1, 2, 3]})
    with pytest.raises(SkillExecutionError) as invalid:
        execute_skill("hsselect", request, objects={"data": frame})
    assert invalid.value.code == "SCHEMA_INVALID"
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("target_rm", [False, True])
def test_selector_composition_and_target_retention(tmp_path, target_rm):
    data = pd.DataFrame({"有效": [1, 2, 3, 4], "常量": [1] * 4, "空值": [None] * 4, "标签": [1, 0, 1, 0]})
    params = {
        "selector": "CompositeFeatureSelector",
        "selector_params": {
            "selectors": [{"component": "NullSelector"}, ["低方差", {"component": "VarianceSelector"}]],
            "target_rm": target_rm,
            "n_jobs": 1,
        },
        "features": ["空值", "有效", "常量"],
        "target": "标签",
    }
    result = _run(tmp_path, "hsselect", "selector_fit", params, {"data": data})
    assert result["summary"]["selected"] == ["有效"]
    assert result["summary"]["report"]["筛选明细"]
    with closing(load_workbook(result["artifacts"][0]["path"], read_only=True)) as workbook:
        headers = [cell.value for cell in workbook.active[2] if cell.value is not None]
        assert headers == (["有效"] if target_rm else ["有效", "标签"])


def test_rule_report_preserves_duplicates_and_missing_target_policy(tmp_path):
    frame = pd.DataFrame({"值": [1, 2, 3, 4], "逾期": [7, 6, None, 0]})
    params = {
        "rules": [{"name": "门槛", "expr": "值 < 4"}, {"name": "门槛", "expr": "值 > 2"}],
        "overdue": ["逾期"],
        "dpds": [7],
        "overdue_operator": ">=",
        "handle_missing_target": "positive",
    }
    result = _run(tmp_path, "hsrule", "rule_report", params, {"data": frame})
    assert result["summary"]["overdue_operator"] == ">="
    assert result["summary"]["label_combinations"] == [{"overdue": "逾期", "dpd": 7}]
    with closing(load_workbook(result["artifacts"][0]["path"], read_only=True)) as workbook:
        assert workbook.sheetnames == ["门槛", "门槛-2"]
        for sheet, (total, bad) in zip(workbook, [(3, 2), (2, 1)]):
            rows = list(sheet.values)
            header = next(row for row in rows if "坏样本数" in row)
            hit = next(row for row in rows if "命中" in row)
            assert hit[header.index("样本总数")] == total
            assert hit[header.index("坏样本数")] == bad


def test_rule_flow_grouping_is_independent_of_targets(tmp_path, credit_frame):
    params = {"rules": ["age < 30", "score < 560"], "mode": "parallel", "group": "segment", "n_jobs": 1}
    frame = credit_frame[["age", "score", "segment"]]
    result = _run(tmp_path, "hsrule", "rule_flow_report", params, {"data": frame})
    assert result["summary"]["rows"] > 1
    assert "segment" in result["summary"]["columns"]


def test_plot_single_column_files_and_shared_input(tmp_path, credit_frame):
    source = tmp_path / "评分.csv"
    credit_frame.to_csv(source, index=False)
    payload = {
        "version": "1",
        "operation": "plot",
        "inputs": {key: {"kind": "file", "path": str(source), "columns": [field]} for key, field in (("y_true", "target"), ("y_score", "score"))},
        "parameters": {"plot": "roc_plot", "kwargs": {"dpi": 60}},
        "output": {"directory": str(tmp_path), "format": "svg"},
    }
    result = execute_skill("hsviz", payload)
    assert "<svg" in Path(result["artifacts"][0]["path"]).read_text("utf-8")
    params = {"plot": "roc_plot", "kwargs": {"y_true": "target", "y_score": "score", "dpi": 60}}
    result = _run(tmp_path, "hsviz", "plot", params, {"data": credit_frame}, name="共享输入")
    assert Path(result["artifacts"][0]["path"]).read_bytes().startswith(b"\x89PNG")


def test_batch_plot_one_artifact_per_feature(tmp_path, credit_frame):
    params = {"plot": "batch_bin_trend_plot", "kwargs": {"features": ["score", "age"], "target": "target", "group": "segment", "n_jobs": 1, "dpi": 45}}
    result = _run(tmp_path, "hsviz", "plot", params, {"data": credit_frame})
    assert result["summary"]["figures"] == len(result["artifacts"]) == 2
    assert {Path(item["path"]).name for item in result["artifacts"]} == {"plot-score.png", "plot-age.png"}


def test_interactive_tree_has_html_extension_and_rejects_fake_png(tmp_path, credit_frame):
    model = DecisionTreeClassifier(max_depth=2, random_state=2).fit(credit_frame[["score", "age"]], credit_frame.target)
    params = {"plot": "plot_tree_pyecharts", "kwargs": {"feature_names": ["score", "age"]}}
    with pytest.raises(SkillExecutionError, match="HTML"):
        _run(tmp_path, "hsviz", "plot", params, {"tree_obj": model}, format="png")
    result = _run(tmp_path, "hsviz", "plot", params, {"tree_obj": model})
    (item,) = result["artifacts"]
    assert item["type"] == "html" and item["path"].endswith(".html")
    assert "<html" in Path(item["path"]).read_text("utf-8").lower()
