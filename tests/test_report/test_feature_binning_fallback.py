"""三方特征报告逐字段放宽分箱约束的回归测试。"""

import numpy as np
import pandas as pd
import pytest

from hscredit.exceptions import ParallelExecutionError
from hscredit.report import auto_feature_analysis, feature_bin_stats
from hscredit.report.result import ReportGenerationError


@pytest.fixture
def data():
    x = np.arange(100)
    return pd.DataFrame({"正常": x, "稀疏": np.where(x < 4, x, np.nan), "全空": np.nan, "金额": x + 1, "标签": x % 2})


def report(data, tmp_path, **options):
    params = dict(target="标签", features=["稀疏", "正常"], pictures=[], n_jobs=1, show_progress=False, mode="strict", return_result=True, save=str(tmp_path / "报告.xlsx"), output_dir=str(tmp_path / "图表"))
    return auto_feature_analysis(data, **{**params, **options})


def test_fallback_is_opt_in_and_does_not_change_other_features(data, tmp_path):
    params = dict(method="quantile", min_n_bins=2, min_bin_size=0.1, max_n_bins=4)
    with pytest.raises(ReportGenerationError, match="稀疏"):
        report(data, tmp_path, bin_params=params)
    assert not (tmp_path / "报告.xlsx").exists()

    result = report(data, tmp_path, bin_params=params, binning_fallback=True, n_jobs=2, parallel_backend="threading", amount="金额")
    assert result.complete
    assert result["分箱降级明细"]["特征名"].tolist() == ["稀疏"]
    assert result.sections["特征分箱：稀疏"].reason == result.sections["金额分箱：稀疏"].reason == "每箱最少 1 条"
    assert result.sections["特征分箱：正常"].reason == ""
    assert params["min_bin_size"] == 0.1
    for feature, minimum in [("正常", 0.1), ("稀疏", 1)]:
        for label, amount in [("特征分箱", None), ("金额分箱", "金额")]:
            expected = feature_bin_stats(data, feature, target="标签", amount=amount, n_jobs=1, **{**params, "min_bin_size": minimum})
            pd.testing.assert_frame_equal(result[f"{label}：{feature}"], expected)


def test_report_progress_preserves_summary_and_binning_results(data, tmp_path):
    features = [f"评分{i}" for i in range(19)]
    frame = data.assign(**{name: data["正常"].shift(i) for i, name in enumerate(features)})
    params = dict(features=features, bin_params={"method": "quantile", "min_bin_size": 1}, binning_fallback=True, n_jobs=2, parallel_backend="threading")
    original = report(frame, tmp_path, **params)
    updates = []
    result = report(frame, tmp_path, **params, progress_callback=lambda *args: updates.append(args))
    percentages = [percent for percent, _, _ in updates]
    assert percentages == sorted(percentages) and percentages[-1] == 98
    batches = [summary for _, _, summary in updates if summary is not None]
    assert len(batches) > 1
    pd.testing.assert_frame_equal(pd.concat(batches, ignore_index=True), original["变量综合统计"])
    assert any("分箱（19/19）" in message for _, message, _ in updates)
    assert any("分箱明细（19/19）" in message for _, message, _ in updates)
    for section in original:
        pd.testing.assert_frame_equal(result[section], original[section])


def test_fallback_single_bin_keeps_reserved_bins_and_multiple_labels(data, tmp_path):
    # 两个不同取值无法覆盖三个必填坏率区间，逐级放宽后仍需单箱。
    data["稀疏"] = [0, 1, -999] + [np.nan] * 97
    params = dict(method="target_bad_rate", strict_mode=True, merge_empty_bins=False, target_bad_rates=[0.2, 0.8], special_codes=[-999], min_n_bins=2, min_bin_size=1)
    result = report(data, tmp_path, features=["稀疏"], bin_params=params, binning_fallback=True, target={"目标甲": data["标签"], "目标乙": 1 - data["标签"]}, long_format=True, amount="金额")
    assert result["分箱降级明细"].iloc[0]["降级处理"] == "改用单个普通箱"
    orders = result["特征分箱：稀疏"]
    amounts = result["金额分箱：稀疏"]
    assert orders["分箱标签"].tolist() == amounts["分箱标签"].tolist()
    for label in ("目标甲", "目标乙"):
        assert sorted(orders.loc[orders["逾期标签"] == label, "样本总数"]) == [1, 2, 97]
        assert amounts.loc[amounts["逾期标签"] == label, "样本总数"].sum() == data["金额"].sum()


def test_fallback_no_observations_after_dropping_missing(data, tmp_path):
    result = report(data, tmp_path, binning_fallback=True, features=["全空", "正常"], amount="金额", dropna=True, pictures=["bin"])
    assert result.complete and "特征分箱：正常" in result
    assert result["特征分箱：全空"]["样本总数"].tolist() == [0]
    assert result["金额分箱：全空"]["分箱标签"].tolist() == ["无有效样本"]
    assert result["分箱降级明细"]["普通箱数"].tolist() == [0]


def test_fallback_relaxes_rate_only_after_sample_constraints(data, tmp_path):
    params = dict(method="target_bad_rate", min_n_bins=2, min_bin_size=1, min_bad_rate=0.9, monotonic="ascending")
    result = report(data, tmp_path, features=["正常"], bin_params=params, binning_fallback=True)
    detail = result["分箱降级明细"].iloc[0]
    assert detail["降级处理"] == "允许单箱，取消单调限制，取消最低坏率限制"
    assert result["特征分箱：正常"]["样本总数"].sum() == len(data)


def test_fallback_does_not_swallow_unrelated_parallel_errors(data, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise ParallelExecutionError("无关并行错误") from ValueError("配置无效")

    monkeypatch.setattr("hscredit.report.feature_analyzer.feature_bin_stats", fail)
    with pytest.raises(ReportGenerationError, match="无关并行错误"):
        report(data, tmp_path, binning_fallback=True)
    assert not (tmp_path / "报告.xlsx").exists()


def test_feature_plots_keep_field_text_and_use_unique_flat_paths(data, tmp_path):
    from openpyxl import load_workbook

    fields = ["Principal / Loan Amount", "Principal \\ Loan Amount", "SEON." + "长字段" * 65 + ':?"*<>|']
    frame = data.assign(**{name: data["正常"] * (i + 1) for i, name in enumerate(fields)})
    result = report(frame, tmp_path, features=fields, amount="金额", pictures=["bin", "ks", "hist"], bin_params={"method": "quantile", "min_n_bins": 1, "min_bin_size": 1})
    assert result.complete and result["变量综合统计"]["特征名"].tolist() == fields
    assert len(list((tmp_path / "图表").glob("*.png"))) == 9
    book = load_workbook(tmp_path / "报告.xlsx")
    sheet = book.active
    assert len(sheet._images) == 9
    assert {cell.value for row in sheet for cell in row if cell.hyperlink and cell.value in fields} == set(fields)
    assert any(rule.type == "colorScale" for cf in sheet.conditional_formatting for rule in cf.rules)
    book.close()
