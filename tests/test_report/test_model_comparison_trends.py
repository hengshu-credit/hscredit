"""核对模型报告的分组、分期曲线和全量明细，包含空值、高基数及外部主题。"""

from contextlib import closing
from io import BytesIO
from zipfile import ZipFile

import matplotlib as mpl
import numpy as np
import pytest
from matplotlib.figure import Figure
from openpyxl import load_workbook
from PIL import Image

from hscredit.report._comparison_curves import comparison_curves
from hscredit.report._comparison_plots import _panel, _RANKING
from hscredit.report._comparison_trends import _chart, _timeline
from hscredit.report.model_comparison import write_model_comparison
from .test_model_comparison_workbook import _check_panel_spacing, _comparison


def _trends(labels, dimensions, count=14):
    data = _comparison(labels)
    data["trends"] = []
    for ds in data["datasets"]:
        ds.update(时间字段="放款时间", 时间频率="M", 分组字段="渠道")
    periods = ["2026-03", "2026-01", "2026-02", "（缺失）"]
    groups = [f"渠道{i:02d}" for i in range(count)]
    for record in data["performance"]:
        for axis in dimensions:
            for g, group in enumerate(groups if axis != "时间" else [None]):
                for period in periods if axis != "分组" else [None]:
                    empty = period == "2026-02"
                    data["trends"].append(
                        {
                            **record,
                            "维度": axis,
                            "分组": group,
                            "期间": period,
                            "样本数": g + 10,
                            "有效样本数": 0 if empty else g + 10,
                            "坏样本数": 0 if empty else 1,
                            "坏样本率": None if empty else 1 / (g + 10),
                            "AUC": None if empty else 0.6,
                            "KS": None if empty else 0.0,
                            "PSI": None if empty else 0.0411,
                            "Brier": None if empty else 0.1234567,
                        }
                    )
    return data


@pytest.mark.parametrize(
    "labels,dimensions,sections",
    [
        (["首逾"], ["时间"], ["9-时间趋势", "10-趋势明细"]),
        (["首逾"], ["分组"], ["9-分组对比", "10-趋势明细"]),
        (["首逾", "次逾"], ["时间", "分组", "分组时间"], ["9-时间趋势", "10-分组对比", "11-趋势明细"]),
    ],
)
def test_trend_chapters_keep_every_row_and_gap(tmp_path, labels, dimensions, sections, monkeypatch):
    data = _trends(labels, dimensions)
    path = tmp_path / "不同样本、标签和风险客群.xlsx"
    save = Figure.savefig
    seen = []

    def inspect(figure, *args, **kwargs):
        axes = figure.axes
        if axes[2].get_title() == "PSI":
            if axes[0].get_ylabel() == "总体":
                seen.append("时间")
                # 两个数据集分别绘图，每图只显示本数据集的两个模型。二月没有有效样本。
                assert not axes[0].lines
                assert [bars.get_label() for bars in axes[0].containers] == ["逻辑回归", "随机森林"]
                for bars in axes[0].containers:
                    assert [round(bar.get_x() + bar.get_width() / 2) for bar in bars] == [0, 2]
                    assert [bar.get_height() for bar in bars] == [0.6, 0.6]
                assert [s.get_text() for s in axes[0].get_xticklabels()] == ["2026-01", "2026-02", "2026-03"]
                if "分组时间" in dimensions:
                    assert [ax.get_ylabel() for ax in axes[::3]] == ["总体", "渠道13", "渠道12", "渠道11"]
            else:
                seen.append("分组")
                assert len(axes[0].patches) == 12 * 2
                assert axes[0].get_yticklabels()[0].get_text() == "渠道13"
                assert {s.get_text() for s in axes[1].texts} == {"0.00%"}
        save(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", inspect)
    write_model_comparison(path, data)
    with closing(load_workbook(path)) as book:
        assert book.sheetnames[-len(sections) :] == sections
        for i, name in enumerate(sections):
            page = book[name]
            assert book["目录"].cell(13 + i, 3).hyperlink.location == f"#'{name}'!B2"
            assert book["2-模型性能"].cell(4, 2 + 3 * i).hyperlink.location == f"#'{name}'!B2"
            assert page["B2"].hyperlink.location == "#'目录'!B2"
            if i < len(sections) - 1:
                assert page["B3"].hyperlink.location == f"#'{sections[-1]}'!B2"
                assert len(page._images) == len(labels) * len(data["datasets"])
                _check_panel_spacing(page)
        detail = book[sections[-1]]
        rows = detail[detail.auto_filter.ref]
        assert [cell.value for cell in rows[0]] == list(data["trends"][0])
        assert len(rows) - 1 == len(data["trends"])
        for row, expected in zip(rows[1:], data["trends"]):
            for cell, value in zip(row, expected.values()):
                if isinstance(value, float):
                    assert cell.value == pytest.approx(value)
                else:
                    assert cell.value == value
        assert detail.freeze_panes == "E8"
        assert "全部有效训练样本" in detail["B6"].value
        assert seen.count("时间") == (2 * len(labels) if "时间" in dimensions else 0)
        assert seen.count("分组") == (2 * len(labels) if "分组" in dimensions else 0)


def test_disjoint_periods_are_drawn_per_dataset_and_label(tmp_path, monkeypatch):
    """即使期间连续且客群同名，训练两个月、测试和跨期各一个月也要分别作图。"""
    data = _trends(["首逾", "次逾"], ["时间", "分组时间"], count=1)
    periods = [("训练集", "2025-11"), ("训练集", "2025-12"), ("测试集", "2026-01"), ("跨期样本", "2026-02")]
    # 测试集排在训练集前面，确保报告按登记顺序组织，不从日期推断数据集关系。
    data["datasets"].insert(0, {**data["datasets"][0], "数据集": "测试集"})
    data["trends"] = []
    for label in ("首逾", "次逾"):
        for i, (dataset, month) in reversed(list(enumerate(periods))):
            for j, model in enumerate(["逻辑回归", "随机森林"]):
                for group in (None, "甲"):
                    score = 0.5 + 0.02 * i + j * 0.1 + 0.04 * (group is not None) + 0.2 * (label == "次逾")
                    data["trends"].append({"模型": model, "标签": label, "数据集": dataset, "期间": month, "分组": group, "维度": "分组时间" if group else "时间", "样本数": 50, "AUC": score, "KS": score / 2, "PSI": score / 10})
    seen = []
    save = Figure.savefig

    def inspect(figure, *args, **kwargs):
        axes = figure.axes
        if len(axes) >= 3 and axes[2].get_title() == "PSI" and axes[0].get_title() == "AUC":
            sample, label_index = divmod(len(seen), 2)
            dataset = data["datasets"][sample]["数据集"]
            base = 0.5 + label_index * 0.2
            if dataset == "训练集":
                assert len(axes) == 6
                assert [ax.get_ylabel() for ax in axes[::3]] == ["总体", "甲"]
                for k, ax in enumerate(axes):
                    assert [t.get_text() for t in ax.get_xticklabels()] == ["2025-11", "2025-12"]
                    assert len(ax.lines) == 2
                    for j, line in enumerate(ax.lines):
                        start = base + (k // 3) * 0.04 + j * 0.1
                        np.testing.assert_allclose(line.get_ydata(), (start + np.arange(2) * 0.02) / (1, 2, 10)[k % 3])
            else:
                assert len(axes) == 3
                assert [t.get_text() for t in axes[0].get_yticklabels()] == ["总体", "甲"]
                for k, ax in enumerate(axes):
                    assert not ax.lines and len(ax.containers) == 2
                    for j, bars in enumerate(ax.containers):
                        start = base + (0.04 if dataset == "测试集" else 0.06) + j * 0.1
                        np.testing.assert_allclose([bar.get_width() for bar in bars], (start + np.arange(2) * 0.04) / (1, 2, 10)[k])
                    assert len(ax.texts) == 4
            seen.append(dataset)
        save(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", inspect)
    path = tmp_path / "同组按月.xlsx"
    write_model_comparison(path, data)
    assert seen == ["测试集", "测试集", "训练集", "训练集", "跨期样本", "跨期样本"]
    with closing(load_workbook(path)) as book:
        page = book["9-时间趋势"]
        assert len(page._images) == 6
        for i, image in enumerate(page._images):
            heading = page.cell(image.anchor._from.row - 1, 2).value
            assert seen[i] in heading and ["首逾", "次逾"][i % 2] in heading
            assert ["2026-01", "2025-11 至 2025-12", "2026-02"][i // 2] in heading
        _check_panel_spacing(page)


def test_monthly_holes_overlap_and_one_month_bars(monkeypatch):
    rows = [{"模型": "甲", "数据集": "训练集", "标签": "首逾", "分组": None, "维度": "时间", "期间": period, "AUC": value, "KS": 0, "PSI": 0.1} for period, value in [("2026-04", 0.7), ("2026-01", 0.6), ("2026-02", 0.8)]]
    figures = []
    monkeypatch.setattr("hscredit.report._comparison_trends._save_panel", lambda fig, **kw: figures.append(fig))
    _chart(rows, ["甲"], timeline=_timeline(rows, "M"))
    np.testing.assert_allclose(figures[-1].axes[0].lines[0].get_ydata(), [0.6, 0.8, np.nan, 0.7], equal_nan=True)
    _chart(rows[:1], ["甲"], timeline=_timeline(rows[:1], "M"))
    first = figures[-1].axes[0]
    assert not first.lines and [bar.get_width() for bar in first.patches] == [0.7]
    assert [t.get_text() for t in first.texts] == ["70.00%"]
    rows.append({**rows[-1], "数据集": "测试集", "AUC": 0.35})
    with pytest.raises(ValueError, match="按数据集和评估标签分别"):
        _chart(rows, ["甲"], timeline=_timeline(rows, "M"))
    _chart(rows[-1:], ["甲"], timeline=_timeline(rows[-1:], "M"))
    assert [bar.get_width() for bar in figures[-1].axes[0].patches] == [0.35]


def test_all_comparison_figures_ignore_external_grid_and_transparency(tmp_path, monkeypatch):
    data = _trends(["首逾"], ["时间", "分组"], count=1)
    points = comparison_curves([0, 1, 1, 0], [0.4, 0.9, 0.72, 0.3], data["threshold"])
    data["curves"] = [{**item, **points} for item in data["performance"]]
    original = Figure.savefig
    seen = []

    def inspect(figure, *args, **kwargs):
        seen.append(len(figure.axes))
        for axis in figure.axes:
            assert axis.get_facecolor() == (1, 1, 1, 1)
            for coord in (axis.xaxis, axis.yaxis):
                assert not any(tick.gridline.get_visible() for tick in [*coord.get_major_ticks(), *coord.get_minor_ticks()])
        original(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", inspect)
    path = tmp_path / "主题隔离.xlsx"
    theme = {"axes.grid": True, "axes.grid.which": "both", "axes.facecolor": "pink", "figure.facecolor": "black", "savefig.transparent": True}
    with mpl.rc_context(theme):
        write_model_comparison(path, data)
        assert all(mpl.rcParams[key] == value for key, value in theme.items())
    with ZipFile(path) as archive:
        images = [name for name in archive.namelist() if name.endswith(".png")]
        # 1 张指标、4 张曲线、两份数据集各 1 张时间图及 1 张分组图。
        assert len(images) == len(seen) == 9
        for image in images:
            with Image.open(BytesIO(archive.read(image))) as picture:
                assert picture.getpixel((0, 0)) == (255, 255, 255, 255)


def test_single_model_label_and_multi_model_curves_use_distinct_series(monkeypatch):
    points = comparison_curves([0, 1, 1, 0], [0.2, 0.83, 0.72, 0.42], 0.25)
    original = Figure.savefig
    seen = []

    def inspect(figure, *args, **kwargs):
        axis = figure.axes[0]
        lines = axis.lines[1:]
        assert len(set(line.get_color() for line in lines)) == len(lines) == 6
        assert len(set(line.get_marker() for line in lines)) == 6
        assert len(set(line.get_linestyle() for line in lines)) >= 3
        assert axis.lines[0].get_linestyle() == "--"
        seen.append(1)
        original(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", inspect)
    for axis in ("标签", "模型"):
        lines = [({axis: f"{axis}{i}", **points}, {}) for i in range(6)]
        _panel(lines, axis, _RANKING, 0.25)
    assert len(seen) == 2
