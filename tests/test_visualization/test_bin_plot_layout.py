"""测试分箱图的刻度方向、指标角标开关与小图自适应布局。"""

import matplotlib
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgba

matplotlib.use("Agg")

from hscredit.core.binning import OptimalBinning2D
import hscredit.core.viz.binning_plots as binning_plots
from hscredit.core.viz.binning_plots import bin_2d_plot, bin_plot, _xtick_rotation_for_length


def _numeric_feature_table():
    """构造含 IV/KS/LIFT 的数值型分箱表（样本数为短数值，刻度默认垂直）。"""
    return pd.DataFrame(
        {
            "分箱": [0, 1, 2],
            "分箱标签": ["[0, 100)", "[100, 200)", "[200, inf)"],
            "好样本数": [80, 60, 50],
            "坏样本数": [20, 40, 50],
            "样本总数": [100, 100, 100],
            "坏样本率": [0.2, 0.4, 0.5],
            "指标IV值": [0.1, 0.2, 0.35],
            "分档KS值": [0.1, 0.2, 0.15],
            "LIFT值": [0.7, 1.4, 1.8],
        }
    )


def _summary_text(fig):
    """返回左上角指标角标的 Text 对象（不存在则为 None）。"""
    for text in fig.texts:
        if "IV" in text.get_text():
            return text
    return None


# ---------------------------------------------------------------------------
# 需求1：横向模式 x 轴刻度默认垂直，过长时按最大长度动态倾斜
# ---------------------------------------------------------------------------
def test_xtick_rotation_for_length_logic():
    # 未超过阈值保持垂直
    assert _xtick_rotation_for_length(3) == (90, "center")
    assert _xtick_rotation_for_length(5) == (90, "center")
    # 超过阈值后倾斜，且文本越长角度越小
    assert _xtick_rotation_for_length(6) == (80, "right")
    assert _xtick_rotation_for_length(8) == (60, "right")
    # 长度极大时夹到下限 30°
    assert _xtick_rotation_for_length(50)[0] == 30


def test_horizontal_xticks_default_vertical():
    fig = bin_plot(_numeric_feature_table(), orientation="horizontal", figsize=(12, 7))
    bottom_axis = fig.axes[0]  # 横向模式下 ax1 承载底部样本数 x 轴
    rotations = [t.get_rotation() for t in bottom_axis.get_xticklabels()]
    assert rotations and all(r == 90 for r in rotations)


def test_vertical_orientation_bin_labels_default_vertical():
    # 纵向模式下分箱标签默认垂直展示（常规长度不旋转）
    fig = bin_plot(_numeric_feature_table(), orientation="vertical", figsize=(12, 7))
    rotations = [t.get_rotation() for t in fig.axes[0].get_xticklabels()]
    assert rotations and all(r == 90 for r in rotations)


def test_vertical_orientation_bin_labels_slant_when_very_long():
    # 分箱标签非常长（超过阈值 18）时改为倾斜
    table = _numeric_feature_table()
    table["分箱标签"] = [
        "[非常长的类别名称A, 非常长的类别名称B)",
        "[非常长的类别名称C, 非常长的类别名称D)",
        "[非常长的类别名称E, +inf)",
    ]
    fig = bin_plot(table, orientation="vertical", figsize=(12, 7), max_len=40)
    rotations = [t.get_rotation() for t in fig.axes[0].get_xticklabels()]
    assert rotations and all(30 <= r < 90 for r in rotations)


# ---------------------------------------------------------------------------
# 需求2：show_metric_summary 控制左上角角标是否展示，默认展示
# ---------------------------------------------------------------------------
def test_metric_summary_shown_by_default():
    fig = bin_plot(_numeric_feature_table(), figsize=(12, 7))
    assert _summary_text(fig) is not None


def test_metric_summary_can_be_hidden():
    fig = bin_plot(_numeric_feature_table(), figsize=(12, 7), show_metric_summary=False)
    assert _summary_text(fig) is None


# ---------------------------------------------------------------------------
# 需求3：指标摘要字号与坐标轴标题一致，并保持防重叠布局
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_metric_summary_matches_axis_title_fontsize(orientation):
    fig = bin_plot(_numeric_feature_table(), figsize=(10, 5), orientation=orientation)
    axis_title = fig.axes[0].xaxis.label if orientation == "horizontal" else fig.axes[0].yaxis.label
    assert _summary_text(fig).get_fontsize() == pytest.approx(axis_title.get_fontsize())


def test_metric_summary_keeps_readable_font_on_report_figure():
    summary = _summary_text(bin_plot(_numeric_feature_table(), figsize=(10, 5)))
    assert summary.get_fontsize() >= 10.0
    assert all(len(line.split("    ")) == 2 for line in summary.get_text().splitlines())


def test_metric_summary_inherits_configured_axis_title_fontsize():
    import matplotlib.pyplot as plt

    with plt.rc_context({"axes.labelsize": 13.0}):
        fig = bin_plot(_numeric_feature_table(), figsize=(10, 5))
    assert fig.axes[0].xaxis.label.get_fontsize() == pytest.approx(13.0)
    assert _summary_text(fig).get_fontsize() == pytest.approx(13.0)


@pytest.mark.parametrize("figsize", [(12, 7), (10, 5), (6, 4)])
def test_metric_summary_stays_clear_of_legend(figsize):
    fig = bin_plot(_numeric_feature_table(), figsize=figsize)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    summary_bbox = _summary_text(fig).get_window_extent(renderer)
    legend_bbox = fig.legends[0].get_window_extent(renderer)
    gap_pixels = 8.0 * fig.dpi / 72.0
    assert summary_bbox.x1 + gap_pixels <= legend_bbox.x0 + 1.0


def test_embedded_metric_summary_matches_axis_title_fontsize():
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4, 3))
    try:
        bin_plot(_numeric_feature_table(), ax=ax)
        summary = next(text for axis in fig.axes for text in axis.texts if "IV" in text.get_text())
        assert summary.get_fontsize() == pytest.approx(ax.xaxis.label.get_fontsize())
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# 需求4：二维分箱图九宫格顺序、隐藏元素与紧凑间距
# ---------------------------------------------------------------------------
def _normalized_segment(segment):
    points = tuple(tuple(float(value) for value in point) for point in segment)
    return tuple(sorted(points))


def _boundary_collections(ax):
    return [artist for artist in ax.collections if (artist.get_gid() or "").startswith("bin-2d-boundary-")]


def _bin_index_labels(ax):
    return [text for text in ax.texts if (text.get_gid() or "").startswith("bin-2d-index-")]


def _has_segment(artist, expected):
    expected = np.asarray(_normalized_segment(expected))
    return any(np.allclose(np.asarray(_normalized_segment(segment)), expected) for segment in artist.get_segments())


def test_draw_2d_bin_boundaries_insets_distinct_bin_outlines():
    """共享边界两侧保留各自箱色，且彩色轮廓不覆盖坐标轴外框。"""
    import matplotlib.pyplot as plt

    solution = np.array([[0, 0, 1], [0, 2, 1]])
    fig, ax = plt.subplots()
    try:
        artists = binning_plots._draw_2d_bin_boundaries(
            ax,
            solution,
            expected_shape=(2, 3),
        )

        assert {artist.get_gid() for artist in artists} == {
            "bin-2d-boundary-0",
            "bin-2d-boundary-1",
            "bin-2d-boundary-2",
        }
        colors = {tuple(artist.get_colors()[0]) for artist in artists}
        assert len(colors) == 3

        by_id = {int(artist.get_gid().rsplit("-", 1)[1]): artist for artist in artists}
        # 显示矩阵底行中，箱 0 与箱 2 的共享边界为 x=0.5；两侧轮廓分别内缩到 0.46/0.54。
        assert _has_segment(by_id[0], ((0.46, -0.46), (0.46, 0.46)))
        assert _has_segment(by_id[2], ((0.54, -0.46), (0.54, 0.46)))
        # 显示矩阵顶行的两个相邻格同属箱 0，不能出现平行的彩色内部边。
        assert not _has_segment(by_id[0], ((0.46, 0.54), (0.46, 1.46)))
        assert not _has_segment(by_id[0], ((0.54, 0.54), (0.54, 1.46)))
        # L 形箱的凹拐角必须用水平/垂直短线闭合，不能跨角画斜线。
        assert _has_segment(by_id[0], ((0.46, 0.46), (0.46, 0.54)))
        assert _has_segment(by_id[0], ((0.46, 0.54), (0.54, 0.54)))

        for artist in artists:
            for segment in artist.get_segments():
                points = np.asarray(segment)
                delta = np.abs(points[1] - points[0])
                assert np.isclose(delta[0], 0.0) or np.isclose(delta[1], 0.0)
                assert np.all(points[:, 0] > -0.5)
                assert np.all(points[:, 0] < 2.5)
                assert np.all(points[:, 1] > -0.5)
                assert np.all(points[:, 1] < 1.5)
    finally:
        plt.close(fig)


def test_draw_2d_bin_boundaries_labels_each_bin_at_top_left():
    """每个最终箱只在自身最高一行的最左单元格左上角显示一次箱 index。"""
    import matplotlib.pyplot as plt

    solution = np.array([[0, 0, 1], [0, 2, 1]])
    fig, ax = plt.subplots()
    try:
        binning_plots._draw_2d_bin_boundaries(ax, solution, expected_shape=(2, 3))

        labels = _bin_index_labels(ax)
        assert {label.get_gid() for label in labels} == {
            "bin-2d-index-0",
            "bin-2d-index-1",
            "bin-2d-index-2",
        }
        by_id = {int(label.get_gid().rsplit("-", 1)[1]): label for label in labels}
        assert {bin_id: label.get_text() for bin_id, label in by_id.items()} == {
            0: "0",
            1: "1",
            2: "2",
        }
        assert np.allclose(by_id[0].get_position(), (-0.4, 1.4))
        assert np.allclose(by_id[1].get_position(), (1.6, 1.4))
        assert np.allclose(by_id[2].get_position(), (0.6, 0.4))
        for label in labels:
            assert label.get_horizontalalignment() == "left"
            assert label.get_verticalalignment() == "top"
            assert label.get_color() == "#000000"
            assert np.allclose(label.get_bbox_patch().get_facecolor(), (1.0, 1.0, 1.0, 1.0))
    finally:
        plt.close(fig)


def test_draw_2d_bin_boundaries_insets_single_bin_outline():
    """单一最终箱仍有完整内缩轮廓，但不能覆盖坐标轴外框。"""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    try:
        artists = binning_plots._draw_2d_bin_boundaries(
            ax,
            np.zeros((2, 3), dtype=int),
            expected_shape=(2, 3),
        )
        assert len(artists) == 1
        assert artists[0].get_segments()
        for segment in artists[0].get_segments():
            points = np.asarray(segment)
            assert np.all(points[:, 0] > -0.5)
            assert np.all(points[:, 0] < 2.5)
            assert np.all(points[:, 1] > -0.5)
            assert np.all(points[:, 1] < 1.5)
    finally:
        plt.close(fig)


def test_draw_2d_bin_boundaries_rejects_invalid_solution_shape():
    """空映射和与热力图不一致的映射必须被明确拒绝。"""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    try:
        with pytest.raises(ValueError, match="二维分箱映射必须是非空二维矩阵"):
            binning_plots._draw_2d_bin_boundaries(ax, np.array([]))
        with pytest.raises(ValueError, match="二维分箱映射形状"):
            binning_plots._draw_2d_bin_boundaries(
                ax,
                np.zeros((2, 3)),
                expected_shape=(3, 2),
            )
    finally:
        plt.close(fig)


@pytest.fixture(scope="module")
def bin_2d_binner():
    rng = np.random.RandomState(42)
    size = 400
    frame = pd.DataFrame(
        {
            "特征1": rng.normal(size=size),
            "特征2": rng.normal(size=size),
        }
    )
    probability = 1 / (1 + np.exp(-(frame["特征1"] + 0.6 * frame["特征2"])))
    target = pd.Series((rng.random_sample(size) < probability).astype(int), name="目标")
    binner = OptimalBinning2D(max_n_bins=4, max_n_bins_2d=6, min_bin_size=0.05)
    binner.fit(frame, target, features=["特征1", "特征2"])
    return binner


@pytest.fixture(scope="module")
def bin_2d_figure(bin_2d_binner):
    return bin_2d_plot(bin_2d_binner, figsize=(15, 13))


def test_bin_2d_plot_uses_requested_grid(bin_2d_figure):
    axes = bin_2d_figure.axes[:9]
    assert [ax.get_title() for ax in axes] == [
        "特征2 KS曲线",
        "分箱图",
        "风险拒绝比",
        "样本占比",
        "坏样本率",
        "分箱图",
        "LIFT",
        "坏账改善",
        "特征1 KS曲线",
    ]


@pytest.mark.parametrize("width, fontsize", [(15, 10), (10, 13)])
def test_bin_2d_ks_titles_fit_long_feature_names(width, fontsize):
    """两个 KS 标题应保留字段首尾，避开顶部 KS 标注，完整字段名仍可在总标题和轴标签查看。"""
    import matplotlib.pyplot as plt

    x = "SEON.email_details.account_aggregates.personal.dating.checked"
    y = "SEON.email_details.associated_domain_registrations.first_registration_date days ago"
    # 最后一个箱仅有一个好样本，使特征 2 的 KS 标注靠近子图右上角。
    frame = pd.DataFrame({x: np.arange(200) % 10, y: [0] * 199 + [1], "目标": [0, 1] * 99 + [0, 0]})
    binner = OptimalBinning2D(user_splits_x=[3, 6], user_splits_y=[0.5], min_bin_size=0.001)
    binner.fit(frame, frame["目标"], features=[x, y])
    fig = bin_2d_plot(binner, figsize=(width, 13), fontsize=fontsize)
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax, feature in [(fig.axes[0], y), (fig.axes[8], x)]:
            title = ax.get_title()
            assert title.startswith(feature[:3]) and title.endswith(f"{feature[-3:]} KS曲线")
            assert "…" in title
            box = ax.title.get_window_extent(renderer)
            bounds = ax.get_window_extent(renderer)
            assert bounds.x0 <= box.x0 < box.x1 <= bounds.x1
            label = next(text for text in ax.texts if text.get_text().startswith("KS="))
            label_box = label.get_window_extent(renderer)
            assert not box.overlaps(label_box)
            assert bounds.x0 < label_box.x0 < label_box.x1 < bounds.x1
            assert bounds.y0 < label_box.y0 < label_box.y1 < bounds.y1
        assert fig.texts[0].get_text() == f"{x} × {y} 二维交叉分箱分析"
        assert fig.axes[3].get_ylabel() == f"特征1：{x}"
        assert fig.axes[7].get_xlabel() == f"特征2：{y}"
    finally:
        plt.close(fig)


@pytest.mark.parametrize("figsize, fontsize", [((15, 13), 10), ((5, 4), 20)])
def test_bin_2d_ks_labels_stay_inside_at_top_center_and_origin(figsize, fontsize):
    """完全区分与没有区分度时，顶边正中和左下角的 KS 标注都须留在框内。"""
    import matplotlib.pyplot as plt

    frame = pd.DataFrame({"特征甲": np.repeat([0, 1], 100), "特征乙": np.arange(200) % 2})
    binner = OptimalBinning2D(user_splits_x=[0.5], user_splits_y=[0.5]).fit(frame, frame["特征乙"])
    fig = bin_2d_plot(binner, figsize=figsize, fontsize=fontsize)
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax, feature, expected in [(fig.axes[0], "特征乙", "KS=100.00%"), (fig.axes[8], "特征甲", "KS=0.00%")]:
            if figsize == (15, 13):
                assert ax.get_title() == f"{feature} KS曲线"
            label = next(text for text in ax.texts if text.get_text() == expected)
            bounds = ax.get_window_extent(renderer)
            box = label.get_window_extent(renderer)
            assert not ax.title.get_window_extent(renderer).overlaps(box)
            assert bounds.x0 < box.x0 < box.x1 < bounds.x1
            assert bounds.y0 < box.y0 < box.y1 < bounds.y1
    finally:
        plt.close(fig)


def test_bin_2d_plot_draws_same_distinct_inset_boundaries_on_five_metric_axes(bin_2d_figure):
    """五个交叉指标子图必须复用同一组高区分度内缩彩色轮廓。"""
    axes = bin_2d_figure.axes[:9]
    metric_axis_indexes = (2, 3, 4, 6, 7)
    reference = _boundary_collections(axes[metric_axis_indexes[0]])

    assert len(reference) > 1
    reference_gids = [artist.get_gid() for artist in reference]
    reference_segments = [[_normalized_segment(segment) for segment in artist.get_segments()] for artist in reference]
    reference_colors = [artist.get_colors()[0] for artist in reference]
    assert len({tuple(np.round(color, 6)) for color in reference_colors}) == len(reference)
    for axis_index in metric_axis_indexes[1:]:
        actual = _boundary_collections(axes[axis_index])
        assert [artist.get_gid() for artist in actual] == reference_gids
        assert [[_normalized_segment(segment) for segment in artist.get_segments()] for artist in actual] == reference_segments
        assert np.allclose(
            [artist.get_colors()[0] for artist in actual],
            reference_colors,
        )
    for axis_index in (0, 1, 5, 8):
        assert _boundary_collections(axes[axis_index]) == []


def test_bin_2d_plot_draws_same_bin_indexes_on_five_metric_axes(bin_2d_figure):
    """五个交叉指标子图复用相同的白底黑字分箱 index。"""
    axes = bin_2d_figure.axes[:9]
    metric_axis_indexes = (2, 3, 4, 6, 7)
    reference = _bin_index_labels(axes[metric_axis_indexes[0]])

    assert reference
    expected = [(label.get_gid(), label.get_text(), label.get_position()) for label in reference]
    for label in reference:
        assert label.get_color() == "#000000"
        assert np.allclose(label.get_bbox_patch().get_facecolor(), (1.0, 1.0, 1.0, 1.0))

    for axis_index in metric_axis_indexes[1:]:
        actual = _bin_index_labels(axes[axis_index])
        assert [(label.get_gid(), label.get_text(), label.get_position()) for label in actual] == expected
        assert all(label.get_color() == "#000000" for label in actual)
        assert all(np.allclose(label.get_bbox_patch().get_facecolor(), (1.0, 1.0, 1.0, 1.0)) for label in actual)

    for axis_index in (0, 1, 5, 8):
        assert _bin_index_labels(axes[axis_index]) == []


def test_bin_2d_plot_hides_requested_axes_and_legends(bin_2d_figure):
    axes = bin_2d_figure.axes
    # 特征2 KS 仅显示纵坐标，特征1 KS 仅显示横坐标
    assert not axes[0].get_xticks().size
    assert axes[0].get_yticks().size
    assert axes[8].get_xticks().size
    assert not axes[8].get_yticks().size
    assert axes[0].get_legend() is axes[8].get_legend() is None

    reject_axis = axes[2]
    assert not reject_axis.get_xticks().size
    assert not reject_axis.get_yticks().size

    # 两个分箱图标题在 2D 图内使用主题蓝色，但不改变独立 bin_plot 的默认标题样式
    assert axes[1].title.get_color() == axes[5].title.get_color() == "#2639E9"
    standalone = bin_plot(_numeric_feature_table(), title="分箱图")
    assert standalone.axes[0].title.get_color() != "#2639E9"

    # 坏样本率副轴和特征1分箱标签不重复展示
    assert not any(label.get_visible() for label in axes[9].get_yticklabels())
    assert not any(label.get_visible() for label in axes[10].get_xticklabels())
    assert not any(label.get_visible() for label in axes[5].get_yticklabels())

    assert not any(label.get_visible() for label in axes[1].get_xticklabels())

    # 特征2分箱标签在底行热力图垂直展示
    feature_2_labels = [label for axis in (axes[6], axes[7]) for label in axis.get_xticklabels() if label.get_visible()]
    assert feature_2_labels
    assert all(label.get_rotation() == 90 for label in feature_2_labels)


def test_bin_2d_feature_1_name_does_not_overlap_ticks(bin_2d_figure):
    axis = bin_2d_figure.axes[3]
    assert axis.get_ylabel() == "特征1：特征1"
    bin_2d_figure.canvas.draw()
    renderer = bin_2d_figure.canvas.get_renderer()
    name_box = axis.yaxis.label.get_window_extent(renderer)
    tick_boxes = [label.get_window_extent(renderer) for label in axis.get_yticklabels() if label.get_visible()]
    assert tick_boxes
    assert name_box.x1 < min(box.x0 for box in tick_boxes)
    assert name_box.x0 >= 0


def test_bin_2d_plot_cells_are_tightly_spaced(bin_2d_figure):
    axes = bin_2d_figure.axes[:9]
    horizontal_gap = axes[1].get_position().x0 - axes[0].get_position().x1
    vertical_gap = axes[0].get_position().y0 - axes[3].get_position().y1
    assert horizontal_gap < 0.01
    assert vertical_gap < 0.05


def test_bin_2d_feature_2_labels_stay_inside_canvas(bin_2d_figure):
    axis = bin_2d_figure.axes[7]
    assert axis.get_xlabel() == "特征2：特征2"
    bin_2d_figure.canvas.draw()
    renderer = bin_2d_figure.canvas.get_renderer()
    boxes = [axis.xaxis.label.get_window_extent(renderer)]
    boxes.extend(label.get_window_extent(renderer) for label in axis.get_xticklabels() if label.get_visible())
    assert min(box.y0 for box in boxes) >= 0


def test_bin_2d_plot_axis_bins_follow_numeric_interval_order():
    """组合图横纵坐标应按分箱索引对应的数值区间升序排列."""
    rng = np.random.RandomState(24)
    size = 500
    frame = pd.DataFrame(
        {
            "x": rng.uniform(-20, 20, size),
            "y": rng.uniform(0, 100, size),
        }
    )
    target = pd.Series(rng.randint(0, 2, size), name="目标")
    binner = OptimalBinning2D(
        user_splits_x=[-10, 0, 10],
        user_splits_y=[20, 40, 60, 80],
        max_n_bins_2d=8,
    ).fit(frame, target, features=["x", "y"])

    # 模拟一维分箱表被报表层重排，绘图仍必须按“分箱”列而不是表行序取标签。
    binner.binner_x_.bin_tables_["x"] = binner.binner_x_.bin_tables_["x"].sample(frac=1, random_state=3).reset_index(drop=True)
    binner.binner_y_.bin_tables_["y"] = binner.binner_y_.bin_tables_["y"].sample(frac=1, random_state=4).reset_index(drop=True)
    fig = bin_2d_plot(binner, figsize=(15, 13))
    axes = fig.axes[:9]

    # Matplotlib 返回 y 刻度时按坐标值从底到顶；组合图视觉顺序需反转为从上到下。
    x_labels = [label.get_text() for label in reversed(axes[3].get_yticklabels()) if label.get_visible()]
    y_labels = [label.get_text() for label in axes[7].get_xticklabels() if label.get_visible()]
    assert x_labels[0].startswith("[-inf,")
    assert x_labels[-1].endswith("+inf)")
    assert y_labels[0].startswith("[-inf,")
    assert y_labels[-1].endswith("+inf)")


def test_bin_2d_plot_includes_missing_bins_in_heatmaps():
    """缺失箱应作为最后一行/列显示，并纳入二维热力图统计."""
    rng = np.random.RandomState(31)
    size = 600
    frame = pd.DataFrame(
        {
            "x": rng.uniform(-20, 20, size),
            "y": rng.uniform(0, 100, size),
        }
    )
    frame.loc[:39, "x"] = np.nan
    frame.loc[40:79, "y"] = np.nan
    frame.loc[80:99, ["x", "y"]] = np.nan
    target = pd.Series(rng.randint(0, 2, size), name="目标")
    binner = OptimalBinning2D(
        max_n_bins=4,
        max_n_bins_2d=6,
        missing_separate=True,
    ).fit(frame, target, features=["x", "y"])

    fig = bin_2d_plot(binner, figsize=(15, 13))
    axes = fig.axes[:9]
    expected_shape = (binner.n_bins_x_ + 1, binner.n_bins_y_ + 1)

    for axis_index in (2, 3, 4, 6, 7):
        assert axes[axis_index].images[0].get_array().shape == expected_shape

    x_labels = [label.get_text() for label in reversed(axes[3].get_yticklabels()) if label.get_visible()]
    y_labels = [label.get_text() for label in axes[7].get_xticklabels() if label.get_visible()]
    assert x_labels[-1] == "缺失值"
    assert y_labels[-1] == "缺失值"

    sample_share = np.asarray(axes[3].images[0].get_array(), dtype=float)
    assert np.isclose(np.nansum(sample_share), 1.0)

    expected_boundary_gids = {f"bin-2d-boundary-{bin_id}" for bin_id in np.unique(binner.solution_)}
    expected_index_gids = {f"bin-2d-index-{bin_id}" for bin_id in np.unique(binner.solution_)}
    for axis_index in (2, 3, 4, 6, 7):
        assert {artist.get_gid() for artist in _boundary_collections(axes[axis_index])} == expected_boundary_gids
        assert {label.get_gid() for label in _bin_index_labels(axes[axis_index])} == expected_index_gids


def test_bin_2d_plot_ks_does_not_require_retained_training_rows():
    rng = np.random.RandomState(77)
    size = 300
    frame = pd.DataFrame({"x": rng.normal(size=size), "y": rng.normal(size=size)})
    target = pd.Series(rng.randint(0, 2, size), name="目标")
    binner = OptimalBinning2D(max_n_bins=3).fit(frame, target)
    assert binner._X is None
    assert binner._y is None

    figure = bin_2d_plot(binner, figsize=(15, 13))
    all_text = [text.get_text() for axis in figure.axes for text in axis.texts]
    assert not any("KS 异常" in text for text in all_text)


def test_binned_ks_curve_sorts_by_woe_and_includes_reserved_bins():
    table = pd.DataFrame(
        {
            "分箱": [0, 1, 2, -2],
            "样本总数": [90, 20, 90, 20],
            "好样本数": [80, 10, 10, 10],
            "坏样本数": [10, 10, 80, 10],
            "分档WOE值": [-2.0, 0.0, 2.0, 1.0],
        }
    )

    curve = binning_plots._binned_ks_curve(table)
    assert len(curve) == 5
    assert curve.iloc[0].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert curve.iloc[1]["累计样本占比"] == pytest.approx(90 / 220)
    assert curve.iloc[1]["累积好样本占比"] == pytest.approx(10 / 110)
    assert curve.iloc[1]["累积坏样本占比"] == pytest.approx(80 / 110)
    assert curve.iloc[1]["KS值"] == pytest.approx(70 / 110)
    assert curve.iloc[-1]["累计样本占比"] == pytest.approx(1.0)
    assert curve.iloc[-1]["累积好样本占比"] == pytest.approx(1.0)
    assert curve.iloc[-1]["累积坏样本占比"] == pytest.approx(1.0)
    assert curve.iloc[-1]["KS值"] == pytest.approx(0.0)


def test_binned_ks_curve_aggregates_equal_woe_as_one_threshold():
    """相同 WOE 是同一评分阈值，不能用箱内顺序制造不可达到的 KS。"""
    table = pd.DataFrame(
        {
            "分箱": [0, 1],
            "样本总数": [100, 100],
            "好样本数": [0, 100],
            "坏样本数": [100, 0],
            "分档WOE值": [0.0, 0.0],
        }
    )

    curve = binning_plots._binned_ks_curve(table)
    assert len(curve) == 2
    assert curve["KS值"].max() == pytest.approx(0.0)
    assert curve.iloc[-1].tolist() == [1.0, 1.0, 1.0, 0.0]


def test_bin_2d_plot_ks_marks_maximum_gap_between_cumulative_curves(bin_2d_binner, bin_2d_figure):
    """两个 KS 子图都应标出累计好坏样本曲线之间的最大垂直距离。"""
    cases = [
        (bin_2d_figure.axes[0], bin_2d_binner.binner_y_, "特征2"),
        (bin_2d_figure.axes[8], bin_2d_binner.binner_x_, "特征1"),
    ]
    for axis, axis_binner, feature in cases:
        curve = binning_plots._binned_ks_curve(axis_binner.get_bin_table(feature))
        maximum = curve.iloc[int(curve["KS值"].to_numpy().argmax())]

        annotations = [text.get_text() for text in axis.texts if text.get_text().startswith("KS=")]
        assert annotations == [f"KS={maximum['KS值']:.2%}"]
        gap_lines = [line for line in axis.lines if line.get_linestyle() == "--"]
        assert len(gap_lines) == 1
        x_data = np.asarray(gap_lines[0].get_xdata(), dtype=float)
        y_data = np.asarray(gap_lines[0].get_ydata(), dtype=float)
        assert x_data.tolist() == pytest.approx([maximum["累计样本占比"]] * 2)
        assert y_data.tolist() == pytest.approx(sorted([maximum["累积好样本占比"], maximum["累积坏样本占比"]]))


def test_bin_2d_plot_global_denominators_include_special_values(monkeypatch):
    rng = np.random.RandomState(78)
    size = 240
    frame = pd.DataFrame({"x": rng.normal(size=size), "y": rng.normal(size=size)})
    frame.loc[:29, "x"] = -999
    target = pd.Series(rng.randint(0, 2, size), name="目标")
    binner = OptimalBinning2D(max_n_bins=3, special_codes_x=[-999]).fit(frame, target)

    captured = []
    original = binning_plots._cross_heatmap_cell

    def capture(ax, matrix, *args, **kwargs):
        captured.append(np.asarray(matrix, dtype=float).copy())
        return original(ax, matrix, *args, **kwargs)

    monkeypatch.setattr(binning_plots, "_cross_heatmap_cell", capture)
    bin_2d_plot(binner, figsize=(15, 13))

    row = binner.get_cross_table().query("分箱 >= 0 and 样本总数 > 0").iloc[0]
    total = float(binner.get_bin_table()["样本总数"].sum())
    total_bad = float(binner.get_bin_table()["坏样本数"].sum())
    overall_rate = total_bad / total
    remaining_rate = (total_bad - row["坏样本数"]) / (total - row["样本总数"])
    expected_improvement = (overall_rate - remaining_rate) / overall_rate
    actual_improvement = captured[4][int(row["特征1分箱"]), int(row["特征2分箱"])]
    assert actual_improvement == pytest.approx(expected_improvement)
