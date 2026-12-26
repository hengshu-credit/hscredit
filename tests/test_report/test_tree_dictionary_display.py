"""树报告中的业务名称仅用于展示，不能改变规则和预测使用的字段。"""

from contextlib import closing

import pandas as pd
import pytest
from openpyxl import load_workbook
from openpyxl.utils.cell import range_boundaries

from hscredit.core import viz
from hscredit.core.viz.tree_plots import _extract_tree_data
from hscredit.report.mining import DecisionTreeAnalyzer, ManualTreeExtractor, MultiwayTreeExtractor


@pytest.mark.parametrize(
    "extractor,override",
    [
        (ManualTreeExtractor, {"score": "本次评分"}),
        (DecisionTreeAnalyzer, None),
        (MultiwayTreeExtractor, {"score": "本次评分"}),
    ],
)
def test_tree_dictionary_in_charts_rules_and_feature_bins(extractor, override, tmp_path, monkeypatch):
    data = pd.DataFrame({"score": range(48), "FPD": [0] * 24 + [1] * 24, "金额": range(10, 58)})
    tree = extractor(target="FPD", features=["score"], feature_map={"score": "默认评分"}, n_jobs=1).fit(data)
    expressions = [rule.expr for rule in tree.get_rules()]
    assert expressions and all("score" in expression for expression in expressions)
    assert _extract_tree_data(tree)["nodes"][0]["split_feature"] == "默认评分"
    expected = (override or tree.feature_map)["score"]
    roots = []
    plot_tree = viz.plot_tree

    def capture_plot(view, **kwargs):
        roots.append(view["nodes"][0]["split_feature"])
        return plot_tree(view, **kwargs)

    monkeypatch.setattr(viz, "plot_tree", capture_plot)
    path = tmp_path / "树报告.xlsx"
    result = tree.report(data, target="FPD", amount="金额", methods=["quantile"], feature_map=override, save=path)
    assert roots == [expected] * 4  # 训练和评估的订单与金额树图
    assert set(result.loc[result["入参字段"] == "score", "字段含义"]) == {expected}
    assert tree.feature_map == {"score": "默认评分"}
    assert [rule.expr for rule in tree.get_rules()] == expressions
    assert _extract_tree_data(tree)["nodes"][0]["split_feature"] == "默认评分"

    with closing(load_workbook(path)) as book:
        rules, bins = book.worksheets
        texts = [cell.value for row in rules for cell in row]
        assert expected in texts
        if override:
            assert "默认评分" not in texts
        for region in (bins.auto_filter.ref, next(iter(bins.tables.values())).ref):
            left, top, right, bottom = range_boundaries(region)
            rows = list(bins.iter_rows(min_row=top, max_row=bottom, min_col=left, max_col=right, values_only=True))
            table = pd.DataFrame(rows[1:], columns=rows[0])
            assert set(table["指标名称"].dropna()) == {"score"}
            assert set(table["指标含义"].dropna()) == {expected}
            assert set(table["统计口径"].dropna()) == {"订单", "金额"}
