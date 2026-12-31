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
            if axes[0].lines:
                seen.append("时间")
                np.testing.assert_allclose(axes[0].lines[0].get_ydata(), [0.6, np.nan, 0.6], equal_nan=True)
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
                assert len(page._images) == len(labels) * 2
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
        assert len(seen) == len(labels) * 2 * (len(sections) - 1)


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
