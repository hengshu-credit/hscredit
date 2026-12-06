"""ModelReport 模型解释集成测试。"""

import pandas as pd
import pytest
from openpyxl import load_workbook
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

from hscredit.report import ModelReport


def _report(enabled=False):
    values, y = make_classification(n_samples=45, n_features=4, random_state=23)
    X = pd.DataFrame(values, columns=["甲", "乙", "丙", "丁"])
    model = RandomForestClassifier(n_estimators=8, max_depth=3, random_state=23).fit(X, y)
    config = {"enabled": enabled, "data": X.head(12), "background_data": X.head(20), "n_bootstrap": 4}
    return ModelReport(model, X_train=X, y_train=y, n_jobs=1, explain_config=config)


def test_model_report_explanation_is_opt_in_and_structured():
    disabled = _report(False)
    assert disabled.explain_config["enabled"] is False
    disabled._report_warning("前次导出图形失败")
    payload = disabled.to_dict()
    assert "模型解释" not in payload and payload["报告状态"]["完整"]
    assert next(item for item in payload["报告状态"]["章节"] if item["章节"] == "模型解释")["状态"] == "不适用"
    enabled = _report(True)
    explanation = enabled.get_model_explanation()
    assert {"元信息", "全局解释", "稳定性", "代表样本", "样本解释", "原因码"} <= set(explanation)
    payload = enabled.to_dict()
    assert "模型解释" in payload and payload["报告状态"]["完整"]


@pytest.mark.parametrize("policy", ["ignore", "warn", "raise"])
def test_explanation_failure_in_json_keeps_reason_and_metrics(monkeypatch, policy):
    report = _report(True)
    report.explain_config["on_explain_error"] = policy

    def fail(*args, **kwargs):
        raise ValueError("解释器无法对齐背景样本")

    monkeypatch.setattr("hscredit.report.model_explanation.ModelExplainer.explain", fail)
    if policy == "raise":
        with pytest.raises(RuntimeError, match="无法对齐背景样本"):
            report.to_dict()
        return
    if policy == "warn":
        with pytest.warns(UserWarning, match="无法对齐背景样本"):
            payload = report.to_dict()
    else:
        payload = report.to_dict()
    assert payload["metrics"] and not payload["报告状态"]["完整"]
    section = next(item for item in payload["报告状态"]["章节"] if item["章节"] == "模型解释")
    assert section["状态"] == "失败" and "无法对齐背景样本" in section["说明"]
    assert payload["模型解释"]["失败原因"] == section["说明"]


def test_model_report_appends_seventh_sheet(tmp_path):
    report = _report(True)
    output = report.to_excel(tmp_path / "解释报告.xlsx", with_plots=False)
    workbook = load_workbook(output, read_only=True)
    assert workbook.sheetnames == [
        "目录",
        "1-基本信息",
        "2-模型性能",
        "3-入模变量分析",
        "4-稳定性分析",
        "5-模型参数",
        "6-模型部署需求",
        "7-模型解释",
        "8-训练与调参过程",
    ]
    assert workbook["8-训练与调参过程"]["B2"].value == "八、训练与调参过程"
    workbook.close()
