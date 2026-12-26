"""对照原始行计算曲线坐标及分母。"""

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import pytest

from hscredit.core.viz import calibration_plot, confusion_matrix_plot, gain_plot, pr_plot, threshold_analysis_plot
from hscredit.core.viz import reset_style, roc_plot, set_style


@pytest.fixture(autouse=True)
def close_plots():
    yield
    plt.close("all")


@pytest.mark.parametrize("theme", [None, "risk", "minimal"])
def test_default_theme_has_no_background_grid_and_keeps_reference_lines(theme):
    try:
        set_style("report")
        if theme is None:
            reset_style()
        else:
            set_style(theme)
        assert not mpl.rcParams["axes.grid"]
        y, p = [0, 1, 1, 0], [0.1, 0.8, 0.2, 0.5]
        for plot in [threshold_analysis_plot, gain_plot, roc_plot, pr_plot, calibration_plot]:
            fig, ax = plt.subplots()
            ax.minorticks_on()
            ax.grid(True, which="both")
            plot(y, p, ax=ax)
            fig.canvas.draw()
            assert len(ax.lines) >= 2
            for panel in fig.axes:
                for axis in (panel.xaxis, panel.yaxis):
                    assert not any(t.gridline.get_visible() for t in [*axis.get_major_ticks(), *axis.get_minor_ticks()])
    finally:
        reset_style()


def test_approval_is_low_risk_share_including_threshold_ties():
    fig = threshold_analysis_plot([0, 1, 1, 0], [0.1, 0.5, 0.6, 0.9], thresholds=[0, 0.5, 0.6, 1], sample_weight=[1, 2, 3, 4])
    curves = {line.get_label(): line.get_ydata() for line in fig.axes[0].lines}
    np.testing.assert_allclose(curves["通过率"], [0, 0.1, 0.3, 1])
    np.testing.assert_allclose(curves["召回率"], [1, 1, 0.6, 0])
    np.testing.assert_allclose(curves["精确率"], [0.5, 5 / 9, 3 / 7, 0])


def test_threshold_single_class_and_invalid_metrics():
    fig = threshold_analysis_plot([0, 0], [0, 0.1], thresholds=[0.5], metrics="approval_rate")
    assert fig.axes[0].lines[0].get_ydata()[0] == 1
    with pytest.raises(ValueError, match="指标"):
        threshold_analysis_plot([0], [0.4], metrics=["unknown"])


def test_gain_is_independent_of_tie_order_and_preserves_population_depth():
    for y, weight in [([1, 0, 1, 0], [1, 5, 3, 2]), ([0, 1, 1, 0], [5, 1, 3, 2])]:
        fig = gain_plot(y, [0.9, 0.9, 0.5, 0.1], n_bins=4, sample_weight=weight)
        line = fig.axes[0].lines[-1]
        np.testing.assert_allclose(line.get_xdata(), [0, 25, 50, 75, 100])
        np.testing.assert_allclose(line.get_ydata(), [0, 12.5, 25, 100, 100])


def test_pr_curve_and_baseline_use_same_weights():
    fig = pr_plot([0, 0, 1], [0.9, 0.1, 0.5], sample_weight=[1, 1, 3])
    baseline, model = fig.axes[0].lines
    np.testing.assert_allclose(baseline.get_ydata(), [0.6, 0.6])
    assert "0.750" in model.get_label()


def test_confusion_matrix_empty_prediction_column_stays_zero():
    fig = confusion_matrix_plot([0, 1], [0, 0], normalize="pred", sample_weight=[3, 1])
    matrix = fig.axes[0].collections[0].get_array().reshape(2, 2)
    assert not np.any(np.ma.getmaskarray(matrix))
    np.testing.assert_allclose(matrix, [[0.75, 0], [0.25, 0]])


def test_calibration_histogram_and_curve_share_cut_points():
    fig = calibration_plot([0, 1, 0], [0, 0.5, 1], n_bins=2, sample_weight=[1, 3, 1])
    line = fig.axes[0].lines[1]
    np.testing.assert_allclose(line.get_xdata(), [0, 0.625])
    np.testing.assert_allclose(line.get_ydata(), [0, 0.75])
    np.testing.assert_allclose([bar.get_height() for bar in fig.axes[1].patches], [1, 4])
    assert "Brier=0.350" in line.get_label()
