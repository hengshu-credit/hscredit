"""核对分箱和完整报告的附加返回值、输入引用及其实际制品。"""

import json
from contextlib import closing
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from openpyxl import load_workbook
from sklearn.linear_model import LogisticRegression

from hscredit.core.binning import OptimalBinning, OptimalBinning2D
from hscredit.core.rules import Rule
from hscredit.report import feature_bin_stats
from hscredit.skills_runtime import SkillExecutionError, execute_skill
from hscredit.skills_runtime.contracts import ExecutionContext, validate_request
from hscredit.skills_runtime.io import InputResolver
from hscredit.skills_runtime.objects import ObjectRegistry
from hscredit.skills_runtime.registry import ensure_default_operations


def _request(tmp_path, operation, parameters, objects, **files):
    inputs = {name: {"kind": "object_ref", "ref": name} for name in objects}
    return {
        "version": "1",
        "operation": operation,
        "inputs": {**inputs, **files},
        "parameters": parameters,
        "output": {"directory": str(tmp_path), "name": operation},
        "environment": {"mode": "current", "install_missing": False},
    }


def _execute(skill, tmp_path, operation, parameters, objects, **files):
    request = _request(tmp_path, operation, parameters, objects, **files)
    schema = Path(__file__).parents[2] / "skills" / skill / "schemas" / "request.schema.json"
    Draft202012Validator(json.loads(schema.read_text(encoding="utf-8"))).validate(request)
    return execute_skill(skill, request, objects=objects)


def _file(result, kind):
    (path,) = [Path(item["path"]) for item in result["artifacts"] if item["type"] == kind]
    assert path.is_file()
    return path


def test_stats_exports_rules_and_binners_for_each_feature(tmp_path, credit_frame):
    params = {"features": ["score", "age"], "target": "target", "method": "quantile", "max_n_bins": 4, "return_rules": True, "return_binner": True, "n_jobs": 1}
    objects = {"data": credit_frame}
    result = _execute("hsbin", tmp_path, "feature_bin_stats", params, objects)
    rules = json.loads(_file(result, "json").read_text(encoding="utf-8"))
    files = {Path(item["path"]).name: item["path"] for item in result["artifacts"] if item["type"] == "hscredit-artifact"}
    assert list(result["summary"]["binners"]) == list(rules) == ["score", "age"]
    for name, filename in result["summary"]["binners"].items():
        fitted = OptimalBinning.load_artifact(files[filename])
        assert list(fitted.export_rules()[name]) == rules[name]
    reused = _execute(
        "hsbin",
        tmp_path / "复用",
        "feature_bin_stats",
        {"feature": "score", "target": "target", "method": "custom", "return_rules": True, "n_jobs": 1},
        objects,
        binner={"kind": "file", "path": files[result["summary"]["binners"]["score"]], "trusted": True},
    )
    assert json.loads(_file(reused, "json").read_text(encoding="utf-8")) == {"score": rules["score"]}


def test_two_dimensional_bin_stats_saves_reusable_binner(tmp_path, credit_frame):
    params = {"features": ["score", "age"], "target": "target", "return_binner": True, "method": "quantile", "n_jobs": 1}
    result = _execute("hsbin", tmp_path, "feature_bin_stats_2d", params, {"data": credit_frame})
    fitted = OptimalBinning2D.load_artifact(_file(result, "hscredit-artifact"))
    assert (fitted.feature_x_, fitted.feature_y_) == ("score", "age")
    plot = _execute("hsbin", tmp_path, "bin_2d_plot", {"dpi": 80}, {"binner": fitted})
    assert _file(plot, "image").read_bytes().startswith(b"\x89PNG")


@pytest.mark.parametrize("operation", ["optimal_binning_fit", "feature_binning_summary", "feature_group_binning_summary"])
def test_binner_and_summaries_forward_method_options(tmp_path, credit_frame, operation):
    params = {"target": "target", "features": ["score"], "n_jobs": 1, "quantiles": [0, 0.2, 0.8, 1], "lift_refine": False}
    if operation == "optimal_binning_fit":
        params["method"] = "quantile"
    else:
        params["methods"] = ["quantile"]
    if operation == "feature_group_binning_summary":
        params["group"] = "segment"
    result = _execute("hsbin", tmp_path, operation, params, {"data": credit_frame})
    if operation == "optimal_binning_fit":
        expected = credit_frame["score"].quantile([0.2, 0.8]).tolist()
        assert OptimalBinning.load_artifact(_file(result, "hscredit-artifact")).splits_["score"] == pytest.approx(expected, abs=1e-4)
    else:
        with closing(load_workbook(_file(result, "excel"), read_only=True)) as book:
            assert len(book.sheetnames) == result["summary"]["rows"] + 1
            for sheet in book.worksheets[1:]:
                assert sum("score" in row for row in sheet.values) == 3


def test_single_column_file_input_and_summary_only_do_not_truncate_actual_bins(tmp_path, credit_frame):
    frame = credit_frame.copy()
    frame.loc[0, "score"] = float("nan")
    path = tmp_path / "样本.csv"
    frame.to_csv(path, index=False)
    label = {"kind": "file", "path": str(path), "columns": ["target"], "max_rows": len(frame), "max_frame_bytes": 10000}
    params = {"feature": "score", "method": "quantile", "max_n_bins": 20, "n_jobs": 1}
    objects = {"data": frame[["score"]]}
    result = _execute("hsbin", tmp_path, "feature_bin_stats", params, objects, target=label)
    assert result["summary"]["rows"] == 21 and len(result["summary"]["preview"]) == 10
    registry = ensure_default_operations()
    request = validate_request("hsbin", _request(tmp_path, "feature_bin_stats", params, objects, target=label), registry)
    context = ExecutionContext(request, objects, resolver=InputResolver(ObjectRegistry(objects)), summary_only=True)
    summary = registry.get("hsbin", request.operation).handler(context)["summary"]
    assert summary["rows"] == len(summary["preview"]) == 21
    assert sum(row["样本总数"] for row in summary["preview"]) == len(frame)
    assert sum(row["坏样本数"] for row in summary["preview"]) == frame["target"].sum()
    fit = _execute("hsbin", tmp_path, "optimal_binning_fit", {"features": ["score"], "method": "quantile", "n_jobs": 1}, objects, y=label)
    assert fit["summary"]["rows"] == len(frame)
    with pytest.raises(SkillExecutionError, match="一列"):
        _execute("hsbin", tmp_path / "错误标签", "feature_bin_stats", params, objects, target={**label, "columns": ["score", "target"]})


def test_bin_plot_accepts_precomputed_table_and_delivers_requested_result(tmp_path, credit_frame):
    table = feature_bin_stats(credit_frame, feature="score", target="target", method="quantile", n_jobs=1)
    result = _execute("hsbin", tmp_path, "bin_plot", {"result": True, "dpi": 80}, {"bin_table": table})
    assert _file(result, "image").read_bytes().startswith(b"\x89PNG")
    assert result["summary"]["table"]["rows"] == len(table)
    with closing(load_workbook(_file(result, "excel"), read_only=True)) as book:
        assert book.sheetnames == ["分箱统计"]
        assert "分箱标签" in next(row for row in book.active.values if "样本总数" in row)


@pytest.mark.parametrize("operation", ["auto_feature_analysis", "auto_model_report"])
def test_report_structured_result_preserves_workbook_and_status(tmp_path, credit_frame, operation):
    params = {"features": ["score", "age"], "overdue": ["MOB1"], "dpds": [7, 3, 0], "return_result": True, "n_jobs": 1}
    if operation == "auto_feature_analysis":
        params.update(pictures=[], show_progress=False, sheet="特征统计", bin_params={"method": "quantile"})
        objects = {"data": credit_frame}
    else:
        params.update(datasets={"训练集": "train"}, with_plots=False, verbose=False, transactional=True, explain_config={"enabled": False})
        model = LogisticRegression(max_iter=200).fit(credit_frame[params["features"]], credit_frame["target"])
        objects = {"train": credit_frame, "model": model}
    result = _execute("hsreport", tmp_path, operation, params, objects)
    summary = result["summary"]
    assert summary["complete"] and summary["sections"]["rows"] > 0
    assert summary["label_combinations"] == [{"overdue": "MOB1", "dpd": n} for n in [7, 3, 0]]
    with closing(load_workbook(_file(result, "excel"), read_only=True)) as book:
        assert book.sheetnames == summary["sheets"]
    if operation == "auto_feature_analysis":
        assert summary["sheets"] == ["特征统计"] and summary["feature_summary"]["rows"] == 2
        assert summary["end_row"] > 2 and summary["end_col"] > 2
    else:
        assert "2-模型性能" in summary["sheets"] and summary["label_datasets"] == ["训练集"]
        assert json.loads(_file(result, "json").read_text(encoding="utf-8"))["报告完整"] is True


def test_swap_out_report_accepts_rule_object_reference(tmp_path, credit_frame):
    params = {"rules": {"input": "r"}, "target": "target", "features": ["score"], "methods": "quantile", "n_jobs": 1}
    result = _execute("hsreport", tmp_path, "swap_out_report", params, {"data": credit_frame, "r": Rule("score < 560")})
    assert result["summary"]["rules"] == 1
    assert result["summary"]["sheets"] == ["策略迭代", "变量分箱"]
