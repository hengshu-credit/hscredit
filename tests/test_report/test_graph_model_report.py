"""以相同预测数值对照标准报告，核对图报告的分箱、类别、定位和工作簿契约。"""

import json
import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook
from sklearn.metrics import accuracy_score, f1_score, log_loss

from hscredit import GraphData, GraphModelReport, ModelReport, auto_model_report


class GraphScores:
    is_graph_model = True
    task = "node"
    graph_type_ = "homogeneous"
    _supports_native_feature_importance = False

    def __init__(self, probability, classes):
        self.probability = probability
        self.classes_ = np.asarray(classes)
        self.num_classes = len(classes)
        self.calls = 0

    def _labels(self, graph, y):
        return graph.y if y is None else y

    def predict_proba(self, graph):
        self.calls += 1
        return self.probability[np.asarray(graph.x)[:, 0].astype(int)][:, self.classes_]

    def get_embeddings(self, graph):
        return np.asarray(graph.x)


class TableScores:
    classes_ = np.array([0, 1])

    def __init__(self, probability):
        self.probability = probability

    def predict_proba(self, x):
        return self.probability[x["业务编号"].astype(int)]


@pytest.mark.parametrize("legacy", [False, True], ids=["optuna", "0.1.7-grid"])
def test_graph_search_process_preserves_winner_epochs_and_parameter_columns(tmp_path, legacy):
    ids = np.arange(6)
    graph = GraphData(ids[:, None], [[0], [1]], y=ids % 2)
    p = (ids + 1) / 8
    model = GraphScores(np.column_stack((1 - p, p)), [0, 1])
    # 同分时新版保存的获选位置优先，旧版网格按候选顺序选第一个最优解。
    model.search_results_ = pd.DataFrame(
        {
            "hidden_dim": [16, 4, 8],
            "指标": "macro_f1" if legacy else "brier",
            "验证得分": [0.2, 0.7, 0.7] if legacy else [0.5, 0.1, 0.1],
        },
        index=[10, 20, 30],
    )
    winner = 1 if legacy else 2
    model.best_params_ = {"hidden_dim": [16, 4, 8][winner]}
    model.search_score_ = model.search_results_["验证得分"].iloc[winner]
    model.search_fit_revision_ = model.fit_revision_ = 1
    if not legacy:
        model.search_method_ = "optuna"
        model.best_trial_index_ = winner
        model.search_results_["最佳轮次"] = [2, 5, 3]
        model.search_results_["训练轮数"] = [4, 7, 5]
    report = ModelReport(model, datasets={"测试": graph}, n_jobs=1)
    tables = report.get_training_process()
    direction = "最大化" if legacy else "最小化"
    assert tables["搜索指标"].iloc[0]["方向"] == direction
    settings = tables["搜索设置"].set_index("配置项")["配置值"].to_dict()
    assert settings["搜索方式"] == ("网格搜索" if legacy else "Optuna")
    assert settings["优化方向"] == direction
    assert settings["候选数"] == 3 and settings["搜索选中试验"] == winner + 1
    assert settings["最优验证得分"] == pytest.approx(0.7 if legacy else 0.1)
    records = tables["调参记录"]
    assert records.loc[records["搜索选中"], "试验编号"].tolist() == [winner + 1]
    assert records["采样参数"].tolist() == [{"hidden_dim": n} for n in [16, 4, 8]]
    if legacy:
        assert "训练轮数" not in records and "最佳轮次" not in records
    else:
        assert records["最佳轮次"].tolist() == [2, 5, 3]
        assert records["训练轮数"].tolist() == [4, 7, 5]
    path = tmp_path / "搜索.xlsx"
    report.to_excel(path, with_plots=False, mode="strict")
    with path.open("rb") as stream:
        book = load_workbook(stream, read_only=True)
        rows = list(book["7-训练与调参过程"].values)
        overview = {row[1]: row[2] for row in rows if row[1] in settings}
        assert overview == settings
        header = next(i for i, row in enumerate(rows) if "试验编号" in row)
        fields = rows[header]
        assert [v for v in fields if isinstance(v, str) and v.startswith("参数：")] == ["参数：hidden_dim"]
        for i, row in enumerate(rows[header + 1 : header + 4]):
            assert row[fields.index("参数：hidden_dim")] == [16, 4, 8][i]
            assert row[fields.index("搜索选中")] == (i == winner)
            if not legacy:
                assert row[fields.index("最佳轮次")] == [2, 5, 3][i]
                assert row[fields.index("训练轮数")] == [4, 7, 5][i]
        book.close()


def test_binary_report_matches_standard_scores_bins_and_resources(tmp_path):
    ids = np.arange(24)
    x = pd.DataFrame({"业务编号": ids, "活跃度": (ids * 7) % 13})
    y = (ids % 4 == 1).astype(int)
    p = (ids + 0.5) / 24
    probability = np.column_stack((1 - p, p))
    meta = pd.DataFrame({"敞口": ids + 10.0, "样本权": ids + 1.0, "客群": np.where(ids % 2, "甲", "乙"), "观察日": pd.date_range("2025-01-01", periods=24, freq="14D")})
    graph = GraphData(x, [ids[:-1], ids[1:]], y=y)
    masks = {"训练": ids < 16, "OOT": ids >= 16}
    model = GraphScores(probability, [0, 1])
    from types import SimpleNamespace

    model._model = SimpleNamespace(steps=2)  # DUALFormer 的 steps 是传播次数。
    args = dict(features=["业务编号", "活跃度"], metrics=["accuracy", "f1", "brier"], sample_weight="样本权", show_weighted_metrics=True, n_jobs=1)
    actual = ModelReport(model, datasets={k: graph for k in masks}, target_masks=masks, target_frames={k: meta for k in masks}, **args)
    frames = pd.concat([x, meta], axis=1)
    reference = ModelReport(TableScores(probability), datasets={k: (frames[m].reset_index(drop=True), y[m]) for k, m in masks.items()}, **args)
    assert isinstance(actual, GraphModelReport) and model.calls == 1
    assert type(actual).to_excel is ModelReport.to_excel
    assert type(actual).get_metrics is ModelReport.get_metrics
    pd.testing.assert_frame_equal(actual.get_metrics(), reference.get_metrics())
    pd.testing.assert_frame_equal(actual.summary(), reference.summary())
    for key in masks:
        for amount in (None, "敞口"):
            opts = dict(max_n_bins=4, amount=amount)
            pd.testing.assert_frame_equal(actual.get_bin_table(key, **opts), reference.get_bin_table(key, **opts))
            pd.testing.assert_frame_equal(actual.get_feature_bin_table("活跃度", key, **opts), reference.get_feature_bin_table("活跃度", key, **opts))
    assert model.calls == 1
    result = actual.to_excel(tmp_path / "图.xlsx", model_name="持卡人模型", project_desc="评估持卡人风险", date="观察日", group="客群", amount="敞口", loc_cols="目标位置", max_n_bins=4, training_sheet_index=10, return_result=True, with_plots=False, mode="strict")
    assert result.complete
    with (tmp_path / "图.xlsx").open("rb") as fh:
        book = load_workbook(fh)
        assert book.sheetnames == ["目录", "1-基本信息", "2-模型性能", "3-入模变量分析", "4-稳定性分析", "5-模型参数", "6-模型部署需求", "10-训练与调参过程", "11-图任务分析", "12-节点难样本"]
        assert all(book[k]["B2"].hyperlink for k in book.sheetnames[1:])
        assert any(c.value == "11-图任务分析" and c.hyperlink for row in book["目录"] for c in row)
        assert any(c.value == "评估持卡人风险" for row in book["1-基本信息"] for c in row)
        book.close()
    json.dumps(actual.to_dict(), allow_nan=False)
    expected = actual.get_metrics()
    actual.release_data()
    pd.testing.assert_frame_equal(actual.get_metrics(), expected)
    assert not actual._graph_targets and actual.resource_usage()["保留行数"] == 0


def test_native_graph_metrics_against_masked_weighted_counts():
    ids = np.arange(7)
    graph = GraphData(ids[:, None], [[0], [1]], y=[0, 1, 1, 0, 0, 1, -1])
    p = np.array([0.2, 0.4, 0.8, 0.8, 0.1, 0.2, 0.6])
    report = ModelReport(
        GraphScores(np.column_stack((1 - p, p)), [0, 1]),
        datasets={"验证": graph},
        target_masks={"验证": ids != 4},
        metrics=["macro_f1"],
        sample_weight=[1, 2, 3, 4, 7, 0, 5],
        show_weighted_metrics=True,
        n_jobs=1,
    )
    # 有效加权 TP、FP、TN、FN 分别为 3、4、1、2；同为 0.8 的正负样本两两计半胜。
    expected = {
        "准确率": 4 / 10,
        "F1": 6 / 12,
        "宏平均F1（出现类别）": (6 / 12 + 2 / 8) / 2,
        "AUC": (2 + 3 + 3 * 4 * 0.5) / 25,
        "KS": 1 / 5,
        "Brier": (0.2**2 + 2 * 0.6**2 + 3 * 0.2**2 + 4 * 0.8**2) / 10,
        "LogLoss": -(4 * np.log(0.8) + 2 * np.log(0.4) + 4 * np.log(0.2)) / 10,
    }
    row = report.get_graph_metrics().iloc[0]
    for metric, value in expected.items():
        assert row[f"{metric}（加权）"] == pytest.approx(value)
    assert report.get_metrics().set_index("统计项").loc["宏平均F1（出现类别）", "验证（加权）"] == pytest.approx(0.375)


def test_multiclass_report_distinguishes_configured_and_observed_macro_f1():
    graph = GraphData(np.arange(4)[:, None], [[0], [1]], y=[0, 1, 0, 1])
    p = np.array([[0.8, 0.15, 0.05], [0.2, 0.7, 0.1]] * 2)
    report = ModelReport(GraphScores(p, [0, 1, 2]), datasets={"验证": graph}, metrics=["f1", "macro_f1"], n_jobs=1)
    metrics = report.get_metrics().set_index("统计项")
    assert metrics.loc["宏平均F1", "验证"] == pytest.approx(2 / 3)
    assert metrics.loc["宏平均F1（出现类别）", "验证"] == 1
    assert pd.isna(report.get_graph_metrics().iloc[0]["宏平均AUC"])


def test_multiclass_keeps_native_decisions_and_uses_named_class_probability():
    truth = np.array([0, 1, 2, 0, 1, 2, -1])
    graph = GraphData(np.arange(7)[:, None], [[0, 1], [1, 2]], y=truth)
    p = np.array([[0.45, 0.35, 0.20], [0.4, 0.45, 0.15], [0.4, 0.15, 0.45], [0.2, 0.45, 0.35], [0.4, 0.2, 0.4], [0.2, 0.31, 0.49], [0.8, 0.1, 0.1]])
    model = GraphScores(p, [2, 0, 1])
    keep = np.arange(7) < 6
    report = auto_model_report(model, datasets={"测试": graph}, target_masks={"测试": keep}, report_class=2, metrics=["accuracy", "f1", "log_loss"], verbose=False, n_jobs=1)
    expected_decisions = model.classes_[p[keep][:, model.classes_].argmax(1)]
    std = report.get_metrics().set_index("统计项")
    assert std.loc["多分类准确率", "测试"] == accuracy_score(truth[keep], expected_decisions)
    assert std.loc["宏平均F1", "测试"] == f1_score(truth[keep], expected_decisions, average="macro")
    assert std.loc["多分类LogLoss", "测试"] == pytest.approx(log_loss(truth[keep], p[keep]))
    assert std.loc["坏样本率", "测试"] == pytest.approx(2 / 6)
    reference = ModelReport(TableScores(np.column_stack((1 - p[:, 2], p[:, 2]))), datasets={"测试": (pd.DataFrame({"业务编号": np.arange(6)}), (truth[keep] == 2).astype(int))}, n_jobs=1)
    pd.testing.assert_frame_equal(report.get_bin_table("测试", max_n_bins=3), reference.get_bin_table("测试", max_n_bins=3))
    class_metrics = report.get_class_metrics().set_index("类别")
    assert class_metrics["命中数"].sum() == (truth[keep] == expected_decisions).sum()
    assert class_metrics.loc[2, "AUC"] == pytest.approx(std.loc["AUC", "测试"])
    outcomes = report.get_prediction_summary().set_index(["实际类别", "预测类别"])
    for (actual, predicted), row in outcomes.iterrows():
        count = ((truth[keep] == actual) & (expected_decisions == predicted)).sum()
        assert row["样本数"] == count
        assert row["占该实际类别比例"] == pytest.approx(count / (truth[keep] == actual).sum())
    assert outcomes["样本数"].sum() == keep.sum()
    details = report.get_prediction_details("测试")
    np.testing.assert_array_equal(details["预测类别"], expected_decisions)
    np.testing.assert_array_equal(details["判定结果"], np.where(truth[keep] == expected_decisions, "正确", "误判"))
    np.testing.assert_allclose(details[["类别0概率", "类别1概率", "类别2概率"]], p[keep])
    assert "模型分数" not in details
    assert model.calls == 1


def test_all_negative_predictions_reconcile_with_filtered_detail_sheet(tmp_path):
    ids = np.arange(7)
    p = np.array([0.06, 0.10, 0.145, 0.08, 0.12, 0.17, 0.18])
    g = GraphData(ids[:, None], [[0, 1], [1, 2]], y=[0, 1, 0, 1, 0, 1, -1])
    model = GraphScores(np.column_stack((1 - p, p)), [0, 1])
    mask = ids >= 2
    identifiers = [f"000123456789012345{i}" for i in ids]
    report = ModelReport(model, datasets={"测试": g}, target_masks={"测试": mask}, target_frames={"测试": pd.DataFrame({"订单号": identifiers})}, sample_weight=ids + 1, show_weighted_metrics=True, n_jobs=1)
    row = report.get_prediction_summary().iloc[0]
    assert row[["有效样本数", "实际正类数", "预测正类数", "正确判正数", "漏判数", "误报数", "正确判负数"]].tolist() == [4, 2, 0, 0, 2, 0, 2]
    assert row["最高正类概率"] == pytest.approx(0.17)
    details = report.get_prediction_details("测试", loc_cols="订单号")
    assert details.columns.tolist() == ["数据集", "订单号", "实际类别", "预测类别", "判定结果", "类别0概率", "类别1概率"]
    assert details["订单号"].tolist() == identifiers[2:]
    assert details["判定结果"].tolist() == ["正确判负", "漏判", "正确判负", "漏判", "无有效标签"]
    np.testing.assert_array_equal(report.get_prediction_details("测试", loc_cols=["订单号", "目标位置"])["节点索引"], ids[mask])

    output = tmp_path / "节点.xlsx"
    report.to_excel(output, loc_cols="订单号", with_plots=False, mode="strict", max_n_bins=3)
    wb = load_workbook(output)
    assert "9-节点预测明细" not in wb.sheetnames
    sheet = wb["9-节点难样本"]
    assert sheet.freeze_panes == "F7" and sheet.auto_filter.ref == "B6:I8"
    assert "所有分区均无误报样本" in sheet["B4"].value
    assert [sheet.cell(6, col).value for col in range(2, 10)] == report.get_hard_samples("测试", loc_cols="订单号").columns.tolist()
    assert sheet["E7"].data_type == "s" and [sheet["E7"].value, sheet["E8"].value] == [identifiers[3], identifiers[5]]
    assert sheet["H7"].value == 1 - p[3] and sheet["I7"].value == p[3] and sheet["I7"].number_format == "0.00%"
    assert any(c.hyperlink and "9-节点难样本" in str(c.hyperlink.location or c.hyperlink.target) for row in wb["8-图任务分析"] for c in row)
    wb.close()
    assert model.calls == 1


def test_hard_examples_cap_each_partition_and_direction_before_writing(tmp_path, monkeypatch):
    p1 = np.array([0.40, 0.02, 0.21, 0.04, 0.10, 0.10, 0.10, 0.10, 0.70, 0.99, 0.83, 0.98, 0.88, 0.88, 0.88, 0.88, 0.999, 0.001, 0.999])
    labels = np.tile([1] * 8 + [0] * 8 + [1, 0, -1], 2)
    ids = np.arange(len(labels))
    p = np.tile(p1, 2)
    graph = GraphData(ids[:, None], [[0], [1]], y=labels)
    model = GraphScores(np.column_stack([1 - p, p]), [1, 0])
    masks = {"训练": ids < len(p1), "测试": ids >= len(p1)}
    report = ModelReport(model, datasets={k: graph for k in masks}, target_masks=masks, sample_weight={k: ids + 1 for k in masks})
    monkeypatch.setattr(report, "get_prediction_details", lambda **kwargs: pytest.fail("导出不应构造全量预测明细"))
    hard = report.get_hard_samples()
    for i, (key, part) in enumerate(hard.groupby("数据集", sort=False)):
        expected = np.array([1, 3, 4, 5, 6, 9, 11, 12, 13, 14]) + i * len(p1)
        np.testing.assert_array_equal(part["节点索引"], expected)
        np.testing.assert_allclose(part["正类概率"], p[expected])
        np.testing.assert_allclose(part["负类概率"], 1 - p[expected])
        assert part["判定结果"].tolist() == ["漏判"] * 5 + ["误报"] * 5
        assert part["组内排名"].tolist() == list(range(1, 6)) * 2
        pd.testing.assert_frame_equal(part.reset_index(drop=True), report.get_hard_samples(key))
    output = tmp_path / "难样本.xlsx"
    report.to_excel(output, with_plots=False, mode="strict")
    with output.open("rb") as stream:
        book = load_workbook(stream)
        sheet = book["9-节点难样本"]
        assert sheet.auto_filter.ref == "B6:I26" and sheet.max_row == 26
        np.testing.assert_array_equal([sheet.cell(r, 5).value for r in range(7, 27)], hard["节点索引"])
        book.close()
    assert model.calls == 1


def test_multiclass_hard_examples_use_rest_probability_and_original_argmax():
    p = np.array([[0.45, 0.27, 0.28], [0.55, 0.05, 0.40], [0.38, 0.37, 0.25], [0.32, 0.30, 0.38], [0.08, 0.02, 0.90], [0.60, 0.25, 0.15], [0.6, 0.1, 0.3], [0.1, 0.15, 0.75], [0.01, 0.01, 0.98]])
    graph = GraphData(np.arange(len(p))[:, None], [[0], [1]], y=[2, 2, 2, 0, 1, 1, 0, 2, -1])
    report = ModelReport(GraphScores(p, [2, 0, 1]), datasets={"验证": graph}, report_class=2)
    hard = report.get_hard_samples()
    assert hard["节点索引"].tolist() == [2, 0, 1, 4, 3]
    assert hard["判定结果"].tolist() == ["漏判"] * 3 + ["误报"] * 2
    np.testing.assert_allclose(hard["负类概率"], [0.75, 0.72, 0.60, 0.10, 0.62])
    np.testing.assert_allclose(hard["正类概率"], [0.25, 0.28, 0.40, 0.90, 0.38])


def test_empty_and_probability_free_hard_examples_are_not_filled_with_other_records(tmp_path):
    p = np.array([0.25, 0.8, 0.1, 0.97])
    graph = GraphData(np.arange(4)[:, None], [[0], [1]], y=[0, 1, 0, 1])
    model = GraphScores(np.column_stack((1 - p, p)), [0, 1])
    model.predict = lambda graph: np.array([1, 0, 1, 0])
    for method in ("predict_proba", "predict"):
        report = ModelReport(model, datasets={"测试": graph}, prediction_method=method)
        assert report.get_hard_samples().empty
        output = tmp_path / f"{method}.xlsx"
        report.to_excel(output, with_plots=False, mode="strict")
        with output.open("rb") as stream:
            book = load_workbook(stream)
            if method == "predict_proba":
                sheet = book["9-节点难样本"]
                assert "无符合条件" in sheet["B6"].value and sheet.auto_filter.ref is None
            else:
                assert "9-节点难样本" not in book.sheetnames
                assert any("未提供类别概率" in str(c.value) for row in book["8-图任务分析"] for c in row)
            book.close()


def test_reusing_graph_workbook_removes_previous_generated_records(tmp_path):
    from hscredit.excel import ExcelWriter

    ids = np.arange(20)
    graph = GraphData(ids[:, None], [[0], [1]], y=ids % 2)
    p = np.where(ids % 2, 0.1, 0.9)
    report = ModelReport(GraphScores(np.column_stack((1 - p, p)), [0, 1]), datasets={"验证": graph})
    writer = ExcelWriter()
    basic = writer.get_sheet_by_name("图概览")
    report.to_excel(writer, sheet=basic, with_plots=False, mode="strict")
    stale = writer.workbook.create_sheet("9-节点预测明细")
    stale["B2"], stale["B50"] = "九、节点预测明细", "旧版逐笔预测"
    writer.workbook["8-图任务分析"]["B80"] = "旧版逐笔预测"
    writer.workbook.create_sheet("人工备注")["B2"] = "保留备注"
    report.to_excel(writer, sheet=basic, with_plots=False, include_sample_records=False, mode="strict", training_sheet_index=10)
    assert writer.workbook["图概览"] is basic and writer.workbook["人工备注"]["B2"].value == "保留备注"
    assert "11-图任务分析" in writer.workbook.sheetnames
    assert not any(name.endswith(("预测明细", "难样本")) for name in writer.workbook.sheetnames)
    assert not any(c.value == "模型分数" for row in writer.workbook["6-模型部署需求"] for c in row)
    assert not any("节点预测明细" in str(c.value) or "节点难样本" in str(c.value) for row in writer.workbook["目录"] for c in row)
    writer.save(tmp_path / "复用工作簿.xlsx")


def test_report_class_zero_and_ties_use_model_probability_order():
    p = np.array([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.1, 0.9]])
    g = GraphData(np.arange(4)[:, None], [[0], [1]], y=[0, 1, 0, 1])
    model = GraphScores(p, [1, 0])
    report = ModelReport(model, datasets={"样本": g}, report_class=0, n_jobs=1)
    details = report.get_prediction_details()
    assert details["预测类别"].tolist() == [0, 0, 1, 1]
    assert details["判定结果"].tolist() == ["正确判正", "误报", "漏判", "正确判负"]
    row = report.get_prediction_summary().iloc[0]
    assert row["报告正类"] == 0 and row["预测正类数"] == 2
    assert row[["正确判正数", "误报数", "漏判数", "正确判负数"]].tolist() == [1, 1, 1, 1]
    assert row["最低正类概率"] == pytest.approx(0.1) and row["最高正类概率"] == pytest.approx(0.7)
    hard = report.get_hard_samples()
    assert hard["节点索引"].tolist() == [2, 1] and hard["判定结果"].tolist() == ["漏判", "误报"]
    np.testing.assert_allclose(hard[["负类概率", "正类概率"]], p[[2, 1]][:, [1, 0]])
    assert model.calls == 1


def test_ambiguous_business_identifiers_keep_the_original_target_indices():
    ids = np.arange(5)
    g = GraphData(ids[:, None], [[0], [1]], y=ids % 2)
    p = (ids + 1) / 10
    report = ModelReport(GraphScores(np.column_stack((1 - p, p)), [0, 1]), datasets={"A": g, "B": g}, target_masks={"A": ids < 2, "B": ids >= 2}, target_frames={k: pd.DataFrame({"流水号": ["01", "02", "03", "03", None]}) for k in ("A", "B")})
    records = report.get_prediction_details(loc_cols="流水号")
    assert records["节点索引"].tolist() == [0, 1, 2, 3, 4]
    assert "节点索引" not in report.get_prediction_details("A", loc_cols="流水号")


def test_graph_report_business_targets_and_incremental_dataset():
    ids = np.arange(8)
    p = np.column_stack((1 - ids / 8, ids / 8))
    g = GraphData(ids[:, None], [[0, 1], [1, 2]])
    model = GraphScores(p, [0, 1])
    metadata = pd.DataFrame({"M1": [0, 12, 3, 14, 0, 5, 9, np.nan]}, index=ids[::-1])
    mask = ids < 7
    report = ModelReport(model, datasets={"train": g}, target_frames={"train": metadata}, target_masks={"train": mask}, overdue="M1", dpds=[0, 7], handle_missing_target="raise", n_jobs=1)
    assert report.get_metrics("M1@7").set_index("统计项").loc["坏样本率", "train"] == pytest.approx(3 / 7)
    report.add_dataset("new", "新样本", g, target_frame=metadata, target_mask=ids < 4)
    assert report.get_metrics("M1@7").set_index("统计项").loc["样本数", "新样本"] == 4
    with pytest.raises(ValueError, match="等长"):
        report.add_dataset("bad", "错位样本", g, target_frame=metadata.iloc[:3])
    assert "bad" not in report._datasets


def test_mask_aligns_row_bound_loss_metric_with_original_graph_targets():
    from hscredit import AmountWeightedLoss

    ids = np.arange(8)
    p = (ids + 1) / 10
    y = (ids % 3 == 0).astype(int)
    g = GraphData(ids[:, None], [[0], [1]], y=y)
    m = GraphScores(np.column_stack((1 - p, p)), [0, 1])
    mask = ids % 2 == 1
    amounts = 20 + ids**2
    metric = AmountWeightedLoss(amounts=amounts).metric()
    report = auto_model_report(m, datasets={"测试": g}, target_masks={"测试": mask}, metrics=[metric], verbose=False, n_jobs=1)
    expected = AmountWeightedLoss(amounts=amounts[mask]).metric().evaluate(y[mask], p[mask])
    assert report.get_metrics().set_index("统计项").loc[metric.name, "测试"] == pytest.approx(expected)
    np.testing.assert_array_equal(metric.loss.amounts_, amounts)


def test_missing_graph_labels_use_the_report_policy_after_masking():
    ids = np.arange(6)
    g = GraphData(ids[:, None], [[0], [1]], y=[0, 1, -1, np.nan, 2, 0])
    m = GraphScores(np.column_stack((1 - ids / 6, ids / 6)), [0, 1])
    drop = ModelReport(m, datasets={"目标": g}, del_grey=True, n_jobs=1)
    assert drop.get_metrics().set_index("统计项").loc["样本数", "目标"] == 3
    positive = ModelReport(m, datasets={"目标": g}, del_grey=True, handle_missing_target="positive", n_jobs=1)
    assert positive.get_metrics().set_index("统计项").loc["坏样本率", "目标"] == pytest.approx(3 / 5)
    clean = ModelReport(m, datasets={"目标": g}, target_masks={"目标": ids < 2}, handle_missing_target="raise", n_jobs=1)
    assert clean.get_graph_metrics().iloc[0]["有效标签数"] == 2


def test_multi_target_excel_uses_weighted_metrics_from_each_business_definition(tmp_path):
    ids = np.arange(12)
    p = (ids + 1) / 14
    g = GraphData(ids[:, None], [[0], [1]])
    m = GraphScores(np.column_stack((1 - p, p)), [0, 1])
    metadata = pd.DataFrame({"M1": (ids * 3) % 11, "金额": 1 + ids**2})
    report = auto_model_report(m, datasets={"验证": g}, target_frames={"验证": metadata}, overdue="M1", dpds=[0, 7], metrics=["f1"], sample_weight="金额", show_weighted_metrics=True, verbose=False, n_jobs=1)
    out = tmp_path / "多口径.xlsx"
    report.to_excel(out, max_n_bins=3, with_plots=False, mode="strict")
    wb = load_workbook(out)
    rows = list(wb["2-模型性能"].values)
    row = next(row for row in rows if "F1" in row)
    expected = [report.get_metrics(label).set_index("统计项").loc["F1", key] for label in ("M1@0", "M1@7") for key in ("验证", "验证（加权）")]
    cells = next(cells for cells in wb["2-模型性能"] if any(cell.value == "F1" for cell in cells))
    numeric = [cell for cell in cells if isinstance(cell.value, (float, int))]
    # 单元格保留原始精度，显示仍为四位小数。两项分别校验。
    assert all(cell.number_format == "0.0000" for cell in numeric)
    np.testing.assert_allclose([x for x in row if isinstance(x, (float, int))], expected, rtol=1e-13, atol=1e-15)
    np.testing.assert_array_equal([float(f"{cell.value:.4f}") for cell in numeric], np.round(expected, 4))
    wb.close()


def test_callable_gets_original_graph_and_standard_prediction_context():
    ids = np.arange(6)
    graph = GraphData(ids[:, None], [ids[:-1], ids[1:]], y=ids % 2)
    p = np.column_stack((1 - ids / 6, ids / 6))
    model = GraphScores(p, [0, 1])
    calls = []

    def custom(model, X, graph, factor):
        assert X is graph
        calls.append(graph)
        return model.predict_proba(graph)[:, 1] * factor

    report = ModelReport(model, datasets={"A": graph, "B": graph}, target_masks={"A": ids < 3, "B": ids >= 3}, prediction_method=custom, prediction_kwargs={"factor": 100}, n_jobs=1)
    np.testing.assert_allclose(report._datasets["B"].score, p[3:, 1] * 100)
    details = report.get_prediction_details("B")
    assert "预测类别" not in details and "判定结果" not in details and "类别1概率" not in details
    np.testing.assert_allclose(details["模型分数"], p[3:, 1] * 100)
    assert report.get_prediction_summary().set_index("数据集").loc["B", "最低模型分数"] == pytest.approx(min(p[3:, 1]) * 100)
    assert calls == [graph]
    assert report.get_hard_samples().empty and calls == [graph]


def test_heterogeneous_edge_report_follows_query_order_and_omits_unaligned_message_attributes():
    pytest.importorskip("torch_geometric")
    from hscredit import HGT, HeteroGraphData

    customers = np.array([[10.0, 1.0], [20.0, 2.0], [30.0, 3.0]])
    devices = np.array([[40.0], [50.0]])
    key, reverse = ("客户", "使用", "设备"), ("设备", "关联", "客户")
    edges = np.array([[0, 1, 2], [0, 1, 0]])
    queries = np.array([[2, 0, 1, 0], [1, 0, 1, 1]])
    graph = HeteroGraphData({"客户": customers, "设备": devices}, {key: edges, reverse: edges[::-1].copy()}, {key: np.array([[9.0], [8.0], [7.0]])}, edge_y_dict={key: [0, 1, 0, 1]}, edge_label_index_dict={key: queries})
    m = HGT(task="edge", target_edge_type=key, max_epochs=1, hidden_dim=4, random_state=4).fit(graph)
    mask = np.array([True, False, True, True])
    report = m.model_report(datasets={"候选关系": graph}, target_masks={"候选关系": mask}, n_jobs=1, verbose=False)
    table = report._datasets["候选关系"].X
    assert report.feature_names == ["源节点特征_0", "源节点特征_1", "目的节点特征_0"]
    np.testing.assert_array_equal(table[["源节点编号", "目的节点编号"]].values.T, queries[:, mask])
    details = report.get_prediction_details("候选关系")
    assert details["候选边索引"].tolist() == [0, 2, 3]
    assert details["候选关系"].unique().tolist() == ["客户 / 使用 / 设备"]
    np.testing.assert_array_equal(details[["源节点编号", "目的节点编号"]].values.T, queries[:, mask])
    np.testing.assert_array_equal(table[report.feature_names].values, np.column_stack((customers[queries[0, mask]], devices[queries[1, mask]])))
    np.testing.assert_allclose(report._datasets["候选关系"].score, m.predict_proba(graph)[mask, 1])
    assert isinstance(m.generate_report(graph, [0, 1, 0, 1]), GraphModelReport)


@pytest.mark.parametrize(
    "task,groups",
    [
        ("graph", {"batch": [0, 0, 1, 1, 2, 2]}),
        ("subgraph", {"subgraph_index": [[0, 1, 1, 2, 4, 5], [0, 0, 1, 1, 2, 2]]}),
    ],
)
def test_graph_or_overlapping_subgraph_report_uses_classification_head_inputs(task, groups):
    pytest.importorskip("torch_geometric")
    from hscredit import GraphSAGE

    g = GraphData(np.eye(6), [[0, 2, 4], [1, 3, 5]], y=[0, 1, 0], **groups)
    model = GraphSAGE(task=task, hidden_dim=4, max_epochs=1, random_state=7).fit(g)
    mask = np.array([True, True, False])
    report = model.report(datasets={"目标": g}, target_masks={"目标": mask}, n_jobs=1, verbose=False)
    np.testing.assert_allclose(report._datasets["目标"].X[report.feature_names], model.get_target_embeddings(g)[mask])
    np.testing.assert_array_equal(report._datasets["目标"].X["目标位置"], np.flatnonzero(mask))
    index_name = "子图索引" if task == "subgraph" else "整图索引"
    np.testing.assert_array_equal(report.get_prediction_details("目标")[index_name], np.flatnonzero(mask))
    assert report.get_feature_importance().empty and not report.report_warnings_
