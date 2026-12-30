# -*- coding: utf-8 -*-
"""
评分卡可视化函数.

提供常用的绘图功能，包括分箱图、KS/ROC曲线、分布图、PSI/CSI分析图等。

注：分箱统计计算已统一收口到hscredit.core.metrics.compute_bin_stats
"""

from hscredit.utils.dates import date_groups, format_time_labels, normalize_freq
from hscredit.utils.arguments import analysis_inputs, binning_options

from ...utils.targets import TargetInput, bind_targets, reject_legacy_target_keywords

import logging
import re
import warnings
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea
from matplotlib.transforms import offset_copy
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from typing import Union, Optional, List, Dict, Any

from ...utils.overdue import validate_overdue_operator
from .utils import (
    DEFAULT_COLORS,
    setup_axis_style,
    save_figure,
    format_bin_label,
    BAD_RATE_COLOR,
    REFERENCE_COLOR,
    EXTENDED_COLORS,
    get_series_colors,
    make_colormap,
    make_diverging_cmap,
    _layout_top_center_legend,
    _create_subplots,
    _tight_layout,
)
from ..._lazy import LazyModule
from ..._compat import normalize_seaborn_inf
from ...utils.parallel import ParallelWorkload, parallel_execute
from ..metrics import compute_bin_stats
from ..metrics._ranking import _binary_roc_statistics
from ...exceptions import NotFittedError

# 延迟加载 seaborn：仅在首次实际绘图（访问 sns 属性）时才导入，
# 避免 import hscredit 时即触发 seaborn（及其 ipywidgets/IPython 依赖）的加载。
sns = LazyModule("seaborn")

logger = logging.getLogger(__name__)


def _is_feature_table(data):
    """判断是否为特征分箱统计表"""
    if not isinstance(data, pd.DataFrame):
        return False
    # 必须包含样本统计列
    stat_cols = ["好样本数", "坏样本数", "样本总数", "坏样本率"]
    if not all(col in data.columns for col in stat_cols):
        return False
    # 分箱标识列：'分箱' 或 '分箱标签' 至少有一个
    return "分箱" in data.columns or "分箱标签" in data.columns


def _compute_bin_stats_from_raw_data(
    data: Union[pd.DataFrame, pd.Series],
    target: Union[str, pd.Series, np.ndarray],
    feature: Optional[str] = None,
    method: str = "quantile",
    max_n_bins: int = 10,
    min_bin_size: float = 0.01,
    rules: Optional[List] = None,
    **kwargs,
) -> pd.DataFrame:
    """从原始数据计算分箱统计表

    此函数基于hscredit.core.binning.OptimalBinning进行分箱，
    使用hscredit.core.metrics.compute_bin_stats计算分箱统计。

    :param data: 特征数据（DataFrame 或 Series）
    :param target: 目标变量（列名或数据）
    :param feature: 特征列名（当 data 为 DataFrame 时需要）
    :param method: 分箱方法，可选（与 OptimalBinning.VALID_METHODS 一致，共17种）：

        - 无监督方法: 'uniform'(等宽), 'quantile'(等频), 'kmeans'(K-Means聚类),
                    'kernel_density'(核密度)

        - 有监督方法: 'tree'(决策树), 'cart'(CART), 'chi'(卡方), 'mdlp'(信息论),
                    'best_ks'(最优KS), 'best_iv'(最优IV), 'best_lift'(最优Lift),
                    'target_bad_rate'(目标坏样本率), 'monotonic'(单调性),
                    'genetic'(遗传算法), 'smooth'(平滑)

        - 运筹规划方法: 'or_tools'、'cp_sat'，可使用 OR-Tools 原生求解器，
                    缺少 OR-Tools 时使用候选搜索后端

        默认: 'quantile'

    :param max_n_bins: 最大分箱数，默认10
    :param min_bin_size: 每箱最小样本占比，默认0.01
    :param rules: 自定义分箱边界（优先级高于method）
    :param kwargs: 其他传递给OptimalBinning的参数
    :return: 分箱统计表
    """
    # 处理输入数据
    if isinstance(data, pd.Series):
        X = data.copy()
        if feature is None:
            feature = data.name if data.name else "feature"
    elif isinstance(data, pd.DataFrame):
        if feature is None:
            feature = data.columns[0]
        X = data[feature].copy()
    else:
        X = pd.Series(data)
        feature = "feature"

    # 处理目标变量
    if isinstance(target, str):
        if isinstance(data, pd.DataFrame) and target in data.columns:
            y = data[target].copy()
        else:
            raise ValueError(f"目标列 '{target}' 不在数据中")
    elif isinstance(target, (pd.Series, np.ndarray)):
        target_values = np.asarray(target)
        if target_values.ndim != 1:
            raise ValueError("target 必须是一维 Series 或数组")
        y = pd.Series(target_values, index=X.index, name="target")
    else:
        raise ValueError("target 必须是列名、Series 或数组")

    # 确保数据长度一致
    if len(X) != len(y):
        raise ValueError(f"特征数据长度 ({len(X)}) 与目标变量长度 ({len(y)}) 不一致")

    # 目标缺失无法参与监督统计；特征缺失由分箱器保留为独立缺失箱。
    valid_mask = ~pd.isna(y)
    X_valid = X[valid_mask]
    y_valid = y[valid_mask]

    if len(X_valid) == 0:
        raise ValueError("没有有效数据（全部为缺失值）")

    # 构建DataFrame
    df = pd.DataFrame(
        {
            feature: X_valid.to_numpy(),
            "target": y_valid.to_numpy(),
        }
    )

    # 使用OptimalBinning进行分箱
    from ..binning import OptimalBinning

    if rules is not None:
        # 使用自定义分箱规则
        binner = OptimalBinning(user_splits={feature: rules}, max_n_bins=max_n_bins, min_bin_size=min_bin_size, verbose=False, **kwargs)
    else:
        binner = OptimalBinning(method=method, max_n_bins=max_n_bins, min_bin_size=min_bin_size, verbose=False, **kwargs)

    binner.fit(df[[feature]], df["target"])

    # 应用分箱获取分箱索引
    bin_indices = binner.transform(df[[feature]], metric="indices").values.flatten()

    # 获取分箱标签
    bin_labels = None
    if feature in binner.bin_tables_:
        bin_table = binner.bin_tables_[feature]
        if "分箱" in bin_table.columns and "分箱标签" in bin_table.columns:
            label_by_bin = {}
            for _, bin_row in bin_table.iterrows():
                bin_id = int(bin_row["分箱"])
                if bin_id == -1:
                    label = "缺失值"
                elif bin_id == -2:
                    label = "特殊值"
                else:
                    label = bin_row["分箱标签"]
                label_by_bin[bin_id] = label
            bin_labels = [label_by_bin.get(int(bin_id), f"分箱_{int(bin_id)}") for bin_id in np.unique(bin_indices)]

    # 使用统一的compute_bin_stats计算分箱统计
    stats_df = compute_bin_stats(bin_indices, y_valid.values, bin_labels=bin_labels, round_digits=False)

    # 构建结果DataFrame（兼容viz模块的期望格式）
    results = []
    for _, row in stats_df.iterrows():
        # 获取分箱标签
        if "分箱标签" in row and pd.notna(row["分箱标签"]):
            label = row["分箱标签"]
        else:
            bin_id = int(row["分箱"])
            if bin_id == -1:
                label = "缺失值"
            elif bin_id == -2:
                label = "特殊值"
            else:
                label = f"分箱_{bin_id}"

        results.append(
            {
                "分箱": label,
                "分箱标签": label,
                "样本总数": int(row["样本总数"]),
                "好样本数": int(row["好样本数"]),
                "坏样本数": int(row["坏样本数"]),
                "坏样本率": row["坏样本率"],
                "样本占比": row["样本占比"],
                "指标IV值": row.get("指标IV值", np.nan),
                "分档KS值": row.get("分档KS值", np.nan),
                "LIFT值": row.get("LIFT值", np.nan),
            }
        )

    return pd.DataFrame(results)


def _is_missing_bin_label(label: Any) -> bool:
    """判断是否为缺失分箱标签。"""
    if pd.isna(label):
        return True
    text = str(label).strip().lower()
    return text in {"missing", "nan", "none", "null", "缺失", "缺失值"}


def _is_special_bin_label(label: Any) -> bool:
    """判断是否为特殊值分箱标签。"""
    if pd.isna(label):
        return False
    text = str(label).strip().lower()
    return text in {"special", "特殊", "特殊值"}


def _is_total_bin_label(label: Any) -> bool:
    """判断是否为分箱表合计标签。"""
    if pd.isna(label):
        return False
    return str(label).strip() == "合计"


def _exclude_total_bin_rows(feature_table: pd.DataFrame) -> pd.DataFrame:
    """排除分箱表中的合计行。"""
    total_mask = pd.Series(False, index=feature_table.index)
    for label_col in ("分箱", "分箱标签"):
        if label_col in feature_table.columns:
            total_mask |= feature_table[label_col].apply(_is_total_bin_label)
    return feature_table.loc[~total_mask].copy()


def _is_interval_like_label(label: Any) -> bool:
    """判断分箱标签是否像数值区间。"""
    if pd.isna(label):
        return False
    text = str(label).strip()
    if _is_missing_bin_label(text):
        return False
    return bool(re.match(r"^[\(\[].*,.*[\)\]]$", text))


def _infer_numeric_feature_table(feature_table: pd.DataFrame) -> bool:
    """根据分箱标签粗略判断是否为数值型特征分箱表。"""
    label_col = "分箱标签" if "分箱标签" in feature_table.columns else "分箱"
    labels = feature_table[label_col].dropna() if label_col in feature_table.columns else pd.Series(dtype=object)
    labels = labels[~labels.apply(_is_missing_bin_label)]
    if labels.empty:
        return False
    interval_hits = labels.apply(_is_interval_like_label)
    return bool(interval_hits.any())


def _detect_bad_rate_trend(feature_table: pd.DataFrame) -> str:
    """判断坏样本率趋势，排除缺失值和特殊值分箱。"""
    if "坏样本率" not in feature_table.columns:
        return "未知"

    working = feature_table.copy()

    # 通过分箱索引排除缺失值(-1)和特殊值(-2)分箱
    if "分箱" in working.columns:
        bin_idx = pd.to_numeric(working["分箱"], errors="coerce")
        working = working[bin_idx.isna() | (bin_idx >= 0)]

    # 通过标签排除缺失值和特殊值分箱
    label_col = "分箱标签" if "分箱标签" in working.columns else "分箱"
    if label_col in working.columns:
        # 空字符串列的 apply 会保留原 dtype；显式转为布尔掩码后再筛选。
        missing_mask = working[label_col].apply(_is_missing_bin_label).astype(bool)
        special_mask = working[label_col].apply(_is_special_bin_label).astype(bool)
        working = working.loc[~missing_mask & ~special_mask]

    rates = pd.to_numeric(working["坏样本率"], errors="coerce").dropna().to_numpy()
    if len(rates) <= 1:
        return "未知"

    diffs = np.diff(rates)
    tol = 1e-6
    diffs = diffs[np.abs(diffs) > tol]
    if len(diffs) == 0:
        return "平稳"
    if np.all(diffs >= 0):
        return "上升"
    if np.all(diffs <= 0):
        return "下降"

    signs = np.sign(diffs)
    non_zero = signs[signs != 0]
    sign_changes = 0 if len(non_zero) <= 1 else int(np.sum(non_zero[1:] != non_zero[:-1]))
    if sign_changes == 1:
        return "U型" if non_zero[0] < 0 < non_zero[-1] else "倒U型"
    return "波动"


def _build_bin_metric_summary(feature_table: pd.DataFrame, per_row: int = 2) -> str:
    """构建分箱图角标摘要。

    :param feature_table: 分箱统计表
    :param per_row: 每行展示的指标个数，默认 2（紧凑两列）；小图可用 1 使角标更窄
    """
    items = []

    if "指标IV值" in feature_table.columns:
        iv_values = pd.to_numeric(feature_table["指标IV值"], errors="coerce").dropna()
        if not iv_values.empty:
            items.append(f"IV {iv_values.iloc[-1]:.4f}")

    if _infer_numeric_feature_table(feature_table) and "分档KS值" in feature_table.columns:
        ks_values = pd.to_numeric(feature_table["分档KS值"], errors="coerce").dropna()
        if not ks_values.empty:
            items.append(f"KS {ks_values.max():.4f}")

    if "LIFT值" in feature_table.columns:
        lift_values = pd.to_numeric(feature_table["LIFT值"], errors="coerce").dropna()
        if not lift_values.empty:
            items.append(f"LIFT {lift_values.min():.2f}~{lift_values.max():.2f}")

    trend = _detect_bad_rate_trend(feature_table)
    if trend != "未知":
        items.append(f"趋势 {trend}")

    if not items:
        return ""

    per_row = max(1, int(per_row))
    rows = []
    for i in range(0, len(items), per_row):
        rows.append("    ".join(items[i : i + per_row]))

    return "\n".join(rows)


def _fit_bin_metric_summary_text(
    text_artist: Any,
    feature_table: pd.DataFrame,
    renderer: Any,
    available_width_pixels: float,
    preferred_fontsize: float,
    minimum_fontsize: float = 8.0,
) -> None:
    """按实际可用宽度调整分箱指标摘要的列数与字号。"""
    preferred_fontsize = float(preferred_fontsize)
    minimum_fontsize = float(min(minimum_fontsize, preferred_fontsize))
    available_width_pixels = max(float(available_width_pixels), 0.0)

    text_artist.set_text(_build_bin_metric_summary(feature_table, per_row=2))
    text_artist.set_fontsize(preferred_fontsize)
    summary_width = text_artist.get_window_extent(renderer).width

    if summary_width > available_width_pixels:
        text_artist.set_text(_build_bin_metric_summary(feature_table, per_row=1))
        summary_width = text_artist.get_window_extent(renderer).width

    if summary_width > available_width_pixels and summary_width > 0:
        fitted_fontsize = preferred_fontsize * available_width_pixels / summary_width
        text_artist.set_fontsize(max(minimum_fontsize, fitted_fontsize))


class _FullWidthBinMetricSummary(AnchoredOffsetbox):
    """与所属坐标轴等宽、文字居中的单行分箱指标摘要。"""

    def __init__(self, ax: Any, text: str, fontsize: float, color: str) -> None:
        self._metric_items = text.split("    ")
        text_area = TextArea(
            text,
            textprops={
                "fontsize": fontsize,
                "color": color,
                "horizontalalignment": "center",
            },
        )
        self.metric_text = text_area.get_children()[0]
        self._full_width_child = HPacker(
            pad=0,
            sep=0,
            width=None,
            height=None,
            align="center",
            mode="expand",
            children=[DrawingArea(0, 0), text_area, DrawingArea(0, 0)],
        )
        super().__init__(
            loc="lower left",
            pad=0.28,
            borderpad=0,
            child=self._full_width_child,
            prop={"size": fontsize},
            frameon=True,
            bbox_to_anchor=(0.0, 1.0),
            bbox_transform=ax.transAxes,
        )
        self.patch.set_boxstyle("square,pad=0")
        self.patch.set_facecolor("white")
        self.patch.set_edgecolor(color)
        self.patch.set_alpha(0.9)
        self.patch.set_linewidth(0.8)
        self.set_clip_on(False)
        self.set_gid("bin-metric-summary")

    def get_extent(self, renderer: Any):
        """在每次渲染时按最新坐标轴像素宽度更新摘要容器。"""
        self._update_child_width(renderer)
        return super().get_extent(renderer)

    def get_bbox(self, renderer: Any):
        """兼容 Matplotlib 3.7+ 的 ``OffsetBox`` 尺寸计算接口。"""
        self._update_child_width(renderer)
        return super().get_bbox(renderer)

    def _update_child_width(self, renderer: Any) -> float:
        """适配当前面板，并返回能容纳所选文字及留白的像素宽度。"""
        axes_width = self.axes.get_window_extent(renderer).width
        fontsize_pixels = renderer.points_to_pixels(self.prop.get_size_in_points())
        padding_pixels = self.pad * fontsize_pixels
        # 字体/主题切换会改变文字度量。优先压缩指标间空白，不缩小文字，
        # 并在每次渲染时重算，覆盖外层布局随后收窄面板的情况。
        available = max(0.0, axes_width - 2.0 * padding_pixels - 2.0)
        variants = ["    ".join(self._metric_items), "  ".join(self._metric_items), " ".join(self._metric_items)]
        compact_items = [item.replace(" ", "") for item in self._metric_items]
        variants.extend(["  ".join(compact_items), " ".join(compact_items)])
        for variant in variants:
            self.metric_text.set_text(variant)
            text_width = self.metric_text.get_window_extent(renderer).width
            if text_width <= available:
                break
        self._full_width_child.set_width(max(0.0, axes_width - 2.0 * padding_pixels))
        return text_width + 2.0 * padding_pixels + 2.0


def _embedded_bin_plot_decoration_top(ax1: Any, ax2: Any, renderer: Any) -> float:
    """返回嵌入式分箱图坐标轴及其刻度/轴标题占用的最高像素位置。"""
    tops = []
    for axis in (ax1, ax2):
        tops.append(axis.get_window_extent(renderer).y1)
        for component in (axis.xaxis, axis.yaxis):
            if not component.get_visible():
                continue
            bbox = component.get_tightbbox(renderer)
            if bbox is not None and np.isfinite(bbox.y1):
                tops.append(bbox.y1)
    return max(tops)


def _layout_embedded_bin_plot_header(
    fig: Any,
    ax1: Any,
    ax2: Any,
    summary_text: Any,
    title_text: str,
    min_gap_points: float = 6.5,
) -> None:
    """按真实渲染边界依次排布坐标轴、指标摘要和子图标题。"""
    title_artist = ax1.set_title(title_text)
    summary_text.set_gid("bin-metric-summary")

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes_top = ax1.get_window_extent(renderer).y1
    decoration_top = _embedded_bin_plot_decoration_top(ax1, ax2, renderer)
    decoration_offset_points = max(0.0, decoration_top - axes_top) * 72.0 / fig.dpi

    summary_transform = offset_copy(
        ax1.transAxes,
        fig=fig,
        y=decoration_offset_points + float(min_gap_points),
        units="points",
    )
    if isinstance(summary_text, _FullWidthBinMetricSummary):
        summary_text.set_bbox_to_anchor((0.0, 1.0), transform=summary_transform)
    else:
        summary_text.set_position((0.0, 1.0))
        summary_text.set_transform(summary_transform)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    summary_bbox = summary_text.get_window_extent(renderer)
    title_bbox = title_artist.get_window_extent(renderer)
    min_gap_pixels = float(min_gap_points) * fig.dpi / 72.0
    missing_gap_pixels = summary_bbox.y1 + min_gap_pixels - title_bbox.y0

    if missing_gap_pixels > 0:
        default_pad = float(plt.rcParams.get("axes.titlepad", 6.0))
        title_pad = default_pad + missing_gap_pixels * 72.0 / fig.dpi
        title_artist = ax1.set_title(title_text, pad=title_pad)

        # 字体度量存在亚像素取整，二次校正可确保导出到不同 DPI 时仍保留最小间距。
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        title_bbox = title_artist.get_window_extent(renderer)
        remaining_gap_pixels = summary_text.get_window_extent(renderer).y1 + min_gap_pixels - title_bbox.y0
        if remaining_gap_pixels > 0.5:
            ax1.set_title(title_text, pad=title_pad + remaining_gap_pixels * 72.0 / fig.dpi)


def _xtick_rotation_for_length(max_len: int, threshold: int = 5):
    """根据刻度文本最大长度决定横向分箱图 x 轴刻度的旋转角度与对齐方式.

    未超过 ``threshold`` 时保持垂直（90°）；超过后改为倾斜，且文本越长角度越小
    （越接近水平），下限 30°，避免过长文本纵向占用过多。

    :param max_len: 刻度文本的最大字符长度
    :param threshold: 触发倾斜的长度阈值
    :return: (rotation, horizontalalignment)
    """
    if max_len <= threshold:
        return 90, "center"
    return max(30, 90 - (max_len - threshold) * 10), "right"


def _auto_rotate_horizontal_xticks(fig, ax, threshold: int = 35) -> None:
    """横向分箱图 x 轴（样本数）刻度方向自适应.

    默认垂直展示，避免相邻数值刻度相互重叠；当刻度文本最大长度超过 ``threshold``
    时改为倾斜展示（角度由  :func:`_xtick_rotation_for_length`  动态决定）。

    :param fig: 刻度所在 Figure（需先绘制以读取自动生成的刻度文本）
    :param ax: 横向模式下承载样本数的 x 轴 Axes
    :param threshold: 触发倾斜的刻度文本长度阈值，未超过则保持垂直
    """
    fig.canvas.draw()
    lengths = [len(t.get_text()) for t in ax.get_xticklabels() if t.get_text()]
    if not lengths:
        return

    rotation, ha = _xtick_rotation_for_length(max(lengths), threshold)
    ax.tick_params(axis="x", labelrotation=rotation)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment(ha)
        if ha == "right":
            label.set_rotation_mode("anchor")


@binning_options
def bin_plot(
    data: Union[pd.DataFrame, pd.Series],
    target: Optional[Union[str, pd.Series, np.ndarray]] = None,
    feature: Optional[str] = None,
    desc: str = "",
    figsize: tuple = (12, 7),
    colors: Optional[List[str]] = None,
    save: Optional[str] = None,
    anchor: Optional[float] = None,
    max_len: int = 35,
    fontdict: Optional[dict] = None,
    hatch: bool = True,
    ending: str = "分箱图",
    title: Optional[str] = None,
    max_n_bins: int = 10,
    method: str = "quantile",
    rules: Optional[List] = None,
    show_data_points: bool = True,
    show_overall_bad_rate: bool = True,
    show_metric_summary: bool = True,
    metric_summary_layout: str = "compact",
    show_rate_axis: bool = True,
    iv: bool = True,
    result: bool = False,
    ax: Optional[Any] = None,
    orientation: str = "horizontal",
    dpi: int = 240,
    bin_params=None,
    **kwargs,
):
    """特征分箱可视化图.

    支持两种使用方式：

    **方式1：传入原始数据（toad 模式）**

    .. code-block:: python

        # DataFrame + 列名
        bin_plot(df, x='feature_name', target='target')

        # Series + 目标数组
        bin_plot(df['feature'], target=df['target'])

        # 使用已创建的画布
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        for i, col in enumerate(features):
            bin_plot(df[col], target=y, ax=axes[i], title=f'{col}分箱')

    **方式2：传入分箱统计表（scorecardpipeline 模式）**

    .. code-block:: python

        # 传入已计算好的分箱统计表
        bin_plot(feature_table, desc="特征描述")

    :param dpi: 默认值为 ``240`` 。保存图片的分辨率（每英寸点数）；仅在保存图片时影响输出文件的像素尺寸
    :type dpi: int

    :param data: 数据（DataFrame、Series 或分箱统计表）
    :type data: Union[pd.DataFrame, pd.Series]
    :param target: 默认值为 ``None`` 。目标变量（列名、Series 或数组）
    :type target: Optional[Union[str, pd.Series, np.ndarray]]
    :param feature: 默认值为 ``None`` 。特征列名（当 data 为 DataFrame 且不明确时使用）
    :type feature: Optional[str]
    :param desc: 默认值为 ``''`` 。特征中文描述
    :type desc: str
    :param figsize: 默认值为 ``(12, 7)`` 。图像尺寸（创建新图时使用）
    :type figsize: tuple
    :param colors: 默认值为 ``None`` 。配色方案
    :type colors: Optional[List[str]]
    :param save: 默认值为 ``None`` 。保存路径
    :type save: Optional[str]
    :param anchor: 图例位置；默认根据实际图高自适应，显式传入时以用户值为准
    :type anchor: Optional[float]
    :param max_len: 默认值为 ``35`` 。分箱标签最大长度
    :type max_len: int
    :param fontdict: 默认值为 ``None`` 。字体样式
    :type fontdict: Optional[dict]
    :param hatch: 默认值为 ``True`` 。是否显示斜线
    :type hatch: bool
    :param ending: 默认值为 ``'分箱图'`` 。标题后缀
    :type ending: str
    :param title: 默认值为 ``None`` 。完整标题（优先级高于 desc + ending）
    :type title: Optional[str]
    :param max_n_bins: 默认值为 ``10`` 。分箱数量（仅用于方式1）
    :type max_n_bins: int
    :param method: 默认值为 ``'quantile'`` 。分箱方法（仅用于方式1），可选 'quantile' 或 'uniform'
    :type method: str
    :param rules: 默认值为 ``None`` 。自定义分箱边界（仅用于方式1）
    :type rules: Optional[List]
    :param show_data_points: 默认值为 ``True`` 。是否显示数据点标记
    :type show_data_points: bool
    :param show_overall_bad_rate: 默认值为 ``True`` 。是否显示整体坏样本率参考线
    :type show_overall_bad_rate: bool
    :param show_metric_summary: 是否显示左上角的指标角标（IV/KS/LIFT/趋势摘要），默认显示
    :type show_metric_summary: bool
    :param metric_summary_layout: 默认值为 ``'compact'`` 。指标摘要布局； ``'compact'`` 为紧凑左对齐
        ``'full_width_center'`` 为与坐标轴等宽的单行居中摘要条

    :type metric_summary_layout: str
    :param show_rate_axis: 是否显示坏样本率坐标轴刻度与标签（趋势线本身始终保留），默认显示
    :type show_rate_axis: bool
    :param iv: 默认值为 ``True`` 。是否显示 IV 值（暂不支持）
    :type iv: bool
    :param result: 默认值为 ``False`` 。是否返回分箱统计表
    :type result: bool
    :param ax: 默认值为 ``None`` 。可选的 matplotlib Axes 对象，用于在已有画布上绘图
    :type ax: Optional[Any]
    :param orientation: 图表方向，'horizontal'/'h'(横向，默认) 或 'vertical'/'v'(纵向)
    :type orientation: str
    :param kwargs: 其他参数（兼容性）
    :return: 独立绘图时返回 Figure 或 (Figure, DataFrame)；传入 ax 时返回
        Axes， ``result=True`` 时返回 (Axes, DataFrame)

    **参考样例**

    >>> from hscredit.core.viz import bin_plot
    >>> # 方式1：原始数据（自动分箱）
    >>> bin_plot(df, feature='score', target='target', max_n_bins=10, method='quantile')
    >>> # Series + 目标数组
    >>> bin_plot(df['score'], target=df['target'])
    >>> # 方式2：传入已算好的分箱统计表
    >>> from hscredit.report import feature_bin_stats
    >>> table = feature_bin_stats(df, 'score', target='target')
    >>> bin_plot(table, desc='衡枢鉴真分')
    >>> # 纵向 + 返回统计表
    >>> fig, stat = bin_plot(df, feature='score', target='target',
    ...                      orientation='vertical', result=True)
    """
    if colors is None:
        colors = DEFAULT_COLORS
    if fontdict is None:
        fontdict = {"color": "#000000"}

    # 判断输入类型并处理
    if _is_feature_table(data):
        # 方式2：传入的是分箱统计表
        feature_table = data.copy()
        # 兼容 feature_bin_stats 返回的格式（有 分箱标签 但无 分箱 列）
        if "分箱" not in feature_table.columns and "分箱标签" in feature_table.columns:
            feature_table["分箱"] = feature_table["分箱标签"]
    else:
        # 方式1：传入的是原始数据，需要计算分箱统计
        if target is None:
            raise ValueError("当传入原始数据时，必须提供 target 参数。\n" "用法示例:\n" "  bin_plot(df, x='feature', target='target')\n" "  bin_plot(df['feature'], target=df['target'])")

        # 兼容 toad 的参数命名（x 参数）
        if "x" in kwargs:
            raise TypeError("x 参数已移除，请使用 feature")

        feature_table = _compute_bin_stats_from_raw_data(
            data=data,
            target=target,
            feature=feature,
            max_n_bins=max_n_bins,
            method=method,
            rules=rules,
            **kwargs,
        )

    # margins=True 生成的合计行不属于实际分箱，不参与绘图及指标计算
    feature_table = _exclude_total_bin_rows(feature_table)
    if feature_table.empty:
        raise ValueError("分箱表排除合计行后没有可绘制的分箱数据")

    # 处理分箱标签：优先显示具体分箱标签，而不是分箱索引
    plot_labels = None
    if "分箱标签" in feature_table.columns:
        candidate_labels = feature_table["分箱标签"]
        if candidate_labels.notna().any():
            plot_labels = candidate_labels.astype(str)

    if plot_labels is None:
        plot_labels = feature_table["分箱"].astype(str)

    feature_table = feature_table.copy()
    feature_table["_plot_bin_label"] = plot_labels.apply(lambda x: format_bin_label(x, max_len))

    # 判断方向
    orientation_key = orientation.lower()
    if orientation_key not in ["horizontal", "h", "横向", "vertical", "v", "纵向"]:
        raise ValueError("orientation 仅支持 'horizontal'/'h'/'横向' 或 'vertical'/'v'/'纵向'")
    is_horizontal = orientation_key in ["horizontal", "h", "横向"]

    # 统一排序：分离缺失值/特殊值分箱，数值型按区间下界升序，类别型保持原顺序
    label_col = "分箱标签" if "分箱标签" in feature_table.columns else "分箱"
    missing_mask = feature_table[label_col].apply(_is_missing_bin_label)
    special_mask = feature_table[label_col].apply(_is_special_bin_label)
    normal_rows = feature_table[~missing_mask & ~special_mask].copy()
    special_rows = feature_table[special_mask].copy()
    missing_rows = feature_table[missing_mask].copy()

    # 仅对数值型区间分箱排序，类别型分箱保持原有顺序
    is_numeric = _infer_numeric_feature_table(feature_table)
    if len(normal_rows) > 0 and is_numeric:

        def extract_lower_bound(bin_label):
            try:
                text = str(bin_label).strip()
                if text.startswith("(") or text.startswith("["):
                    left = text[1:].split(",")[0].strip()
                    if left in ("-inf", "-∞"):
                        return float("-inf")
                    return float(left)
            except Exception:
                pass
            return float("inf")

        normal_rows["_sort_key"] = normal_rows[label_col].apply(extract_lower_bound)
        normal_rows = normal_rows.sort_values("_sort_key").drop(columns=["_sort_key"])

    # 重新组合：普通分箱(升序) + 特殊值分箱 + 缺失值分箱(最后)
    feature_table = pd.concat([normal_rows, special_rows, missing_rows], ignore_index=True)

    # 保存升序排列的表用于 result（不受横向反转影响）
    _sorted_table = feature_table.copy()

    if is_horizontal:
        # barh 第一行在底部、最后一行在顶部，反转使视觉从上到下为升序
        feature_table = feature_table.iloc[::-1].reset_index(drop=True)

    overall_bad_rate = float(feature_table["坏样本率"].mul(feature_table["样本总数"]).sum() / feature_table["样本总数"].sum())
    axis_theme = colors[0]
    line_color = BAD_RATE_COLOR
    reference_color = REFERENCE_COLOR
    rate_fontdict = {
        "color": line_color,
        "fontsize": 10,
        "fontweight": "semibold",
        "bbox": dict(boxstyle="square,pad=0.18", facecolor="white", edgecolor=line_color, linewidth=0.6, alpha=0.92),
    }

    # 获取或创建 Axes
    if ax is not None:
        ax1 = ax
        fig = ax.figure
        return_ax = True
    else:
        fig, ax1 = _create_subplots(figsize=figsize)
        return_ax = False

    if is_horizontal:
        # 横向柱状图（默认）—— 统一使用整数位置，与纵向模式保持一致
        y_pos = np.arange(len(feature_table))
        ax1.barh(
            y_pos,
            feature_table["好样本数"],
            color=colors[0],
            label="好样本",
            hatch="/" if hatch else None,
            edgecolor="white" if hatch else None,
            alpha=0.92,
        )
        ax1.barh(
            y_pos,
            feature_table["坏样本数"],
            left=feature_table["好样本数"],
            color=colors[1],
            label="坏样本",
            hatch="\\" if hatch else None,
            edgecolor="white" if hatch else None,
            alpha=0.92,
        )
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(feature_table["_plot_bin_label"])
        ax1.set_xlabel("样本数", color=axis_theme)

        ax2 = ax1.twiny()
        ax2.plot(
            feature_table["坏样本率"],
            y_pos,
            color=line_color,
            label="坏样本率",
            linestyle=(0, (4, 3)),
            linewidth=2.1,
            marker="o" if show_data_points else None,
            markersize=5.5,
            markerfacecolor="white",
            markeredgecolor=line_color,
            markeredgewidth=1.4,
        )
        ax2.set_xlabel("坏样本率", color=axis_theme)
        ax2.set_xlim(left=0.0)

        if show_overall_bad_rate:
            ax2.axvline(
                overall_bad_rate,
                color=reference_color,
                linestyle=(0, (2, 2)),
                linewidth=1.8,
                alpha=0.9,
                label="整体坏样本率",
            )

        x_right = max(ax2.get_xlim()[1], float(feature_table["坏样本率"].max()) * 1.15 if len(feature_table) > 0 else 0.1)
        ax2.set_xlim(right=x_right)
        x_offset = max((ax2.get_xlim()[1] - ax2.get_xlim()[0]) * 0.012, 0.003)
        for i, rate in enumerate(feature_table["坏样本率"]):
            ax2.text(rate + x_offset, i, f"{rate:.2%}", va="center", ha="left", fontdict=rate_fontdict, clip_on=False)

        ax2.xaxis.set_major_formatter(PercentFormatter(1, decimals=0, is_latex=True))
    else:
        # 纵向柱状图
        x_pos = np.arange(len(feature_table))
        width = 0.6

        ax1.bar(
            x_pos,
            feature_table["好样本数"],
            width,
            color=colors[0],
            label="好样本",
            hatch="/" if hatch else None,
            edgecolor="white" if hatch else None,
            alpha=0.92,
        )
        ax1.bar(
            x_pos,
            feature_table["坏样本数"],
            width,
            bottom=feature_table["好样本数"],
            color=colors[1],
            label="坏样本",
            hatch="\\" if hatch else None,
            edgecolor="white" if hatch else None,
            alpha=0.92,
        )
        ax1.set_ylabel("样本数", color=axis_theme)
        ax1.set_xticks(x_pos)
        # 分箱标签默认垂直展示，仅当标签非常长（阈值 18）时才按长度动态倾斜
        bin_labels = feature_table["_plot_bin_label"].tolist()
        label_rotation, label_ha = _xtick_rotation_for_length(max((len(str(label)) for label in bin_labels), default=0), threshold=18)
        ax1.set_xticklabels(bin_labels, rotation=label_rotation, ha=label_ha)
        if label_rotation != 90:
            for lbl in ax1.get_xticklabels():
                lbl.set_rotation_mode("anchor")

        ax2 = ax1.twinx()
        ax2.plot(
            x_pos,
            feature_table["坏样本率"],
            color=line_color,
            label="坏样本率",
            linestyle=(0, (4, 3)),
            linewidth=2.1,
            marker="o" if show_data_points else None,
            markersize=5.5,
            markerfacecolor="white",
            markeredgecolor=line_color,
            markeredgewidth=1.4,
        )
        ax2.set_ylabel("坏样本率", color=axis_theme)
        ax2.set_ylim(bottom=0.0)

        if show_overall_bad_rate:
            ax2.axhline(
                overall_bad_rate,
                color=reference_color,
                linestyle=(0, (2, 2)),
                linewidth=1.8,
                alpha=0.9,
                label="整体坏样本率",
            )

        y_top = max(float(feature_table["坏样本率"].max()) if len(feature_table) > 0 else 0.0, overall_bad_rate)
        ax2.set_ylim(top=max(ax2.get_ylim()[1], y_top * 1.18 if y_top > 0 else 0.1))
        y_offset = max(ax2.get_ylim()[1] * 0.015, 0.003)
        for i, rate in enumerate(feature_table["坏样本率"]):
            ax2.text(i, rate + y_offset, f"{rate:.2%}", ha="center", va="bottom", fontdict=rate_fontdict, clip_on=False)

        ax2.yaxis.set_major_formatter(PercentFormatter(1, decimals=0, is_latex=True))

    setup_axis_style(ax1, [axis_theme], hide_top_right=False)
    setup_axis_style(ax2, [axis_theme], hide_top_right=False)
    ax1.tick_params(axis="both", colors=axis_theme)
    ax2.tick_params(axis="both", colors=axis_theme)
    ax1.grid(False)
    ax2.grid(False)

    if not show_rate_axis:
        # 隐藏坏样本率坐标轴刻度与标签（趋势线保留）：横向在顶部 x 轴，纵向在右侧 y 轴
        if is_horizontal:
            ax2.tick_params(axis="x", top=False, labeltop=False)
            ax2.set_xlabel("")
        else:
            ax2.tick_params(axis="y", right=False, labelright=False)
            ax2.set_ylabel("")

    # 横向模式：样本数 x 轴刻度默认垂直，文本过长时按最大长度动态倾斜
    if is_horizontal:
        _auto_rotate_horizontal_xticks(fig, ax1)

    valid_summary_layouts = {"compact", "full_width_center"}
    if metric_summary_layout not in valid_summary_layouts:
        raise ValueError(f"metric_summary_layout 必须是 {sorted(valid_summary_layouts)} 之一")

    _summary_source = feature_table.drop(columns=["_plot_bin_label"], errors="ignore")
    summary_items_per_row = 100 if metric_summary_layout == "full_width_center" else 2
    metric_summary = _build_bin_metric_summary(_summary_source, per_row=summary_items_per_row) if show_metric_summary else ""
    axis_title = ax1.xaxis.label if is_horizontal else ax1.yaxis.label
    summary_fontsize = float(axis_title.get_fontsize())
    if not return_ax:
        # 图例字号随图尺寸自适应；角标在完成布局后按实际可用宽度单独调整。
        fig_w, fig_h = fig.get_size_inches()
        raw_scale = min(fig_w / 12.0, fig_h / 7.0)
        size_scale = float(np.clip(raw_scale, 0.5, 1.0))
        legend_fontsize = float(np.clip(10.0 * size_scale, 7.0, 10.0))

        if title is not None:
            title_artist = fig.suptitle(title)
        else:
            title_artist = fig.suptitle(f"{desc}{ending}")

        handles1, labels1 = ax1.get_legend_handles_labels()
        handles2, labels2 = ax2.get_legend_handles_labels()
        legend_labels = labels1 + labels2
        n_items = len(legend_labels)
        # 小图且需展示角标时，图例换行以缩小横向占用，为左上角角标让出空间
        if metric_summary and size_scale < 0.75 and n_items > 2:
            legend_ncol = int(np.ceil(n_items / 2))
        else:
            legend_ncol = n_items
        legend_anchor = 0.935 if anchor is None else anchor
        legend = fig.legend(
            handles1 + handles2,
            legend_labels,
            loc="upper center",
            ncol=legend_ncol,
            bbox_to_anchor=(0.5, legend_anchor),
            frameon=False,
            fontsize=legend_fontsize,
        )

        _tight_layout(fig)
        if anchor is None:
            _layout_top_center_legend(fig, legend, title=title_artist, axes=[ax1, ax2])
        if metric_summary:
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            ax_pos = ax1.get_position()
            legend_bbox = legend.get_window_extent(renderer).transformed(fig.transFigure.inverted())
            summary_text = fig.text(
                ax_pos.x0,
                legend_bbox.y0,
                metric_summary,
                ha="left",
                va="bottom",
                fontsize=summary_fontsize,
                color=axis_theme,
                bbox=dict(boxstyle="square,pad=0.28", facecolor="white", edgecolor=axis_theme, alpha=0.9, linewidth=0.8),
            )
            gap_pixels = 8.0 * fig.dpi / 72.0
            axes_left_pixels = ax_pos.x0 * fig.bbox.width
            available_width_pixels = legend.get_window_extent(renderer).x0 - axes_left_pixels - gap_pixels
            _fit_bin_metric_summary_text(
                summary_text,
                _summary_source,
                renderer,
                available_width_pixels,
                preferred_fontsize=summary_fontsize,
                minimum_fontsize=summary_fontsize,
            )
            # 达到轴标题字号下限后仍可能没有足够横向空间（如12pt主题+6英寸图）。
            # 使用画布左侧留白，不通过缩小字号或侵入居中图例解决。
            summary_bbox = summary_text.get_window_extent(renderer)
            deficit = summary_bbox.x1 + gap_pixels - legend.get_window_extent(renderer).x0
            if deficit > 0:
                left = max(gap_pixels, summary_bbox.x0 - deficit)
                summary_text.set_x(left / fig.bbox.width)
            padding_pixels = 0.28 * summary_fontsize * fig.dpi / 72.0
            top_overflow = summary_bbox.y1 + padding_pixels + gap_pixels - fig.bbox.y1
            if top_overflow > 0:
                summary_text.set_y(summary_text.get_position()[1] - top_overflow / fig.bbox.height)
            for _ in range(2):
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
                summary_bottom = summary_text.get_window_extent(renderer).y0 - padding_pixels
                decoration_top = _embedded_bin_plot_decoration_top(ax1, ax2, renderer)
                deficit = decoration_top + gap_pixels - summary_bottom
                if deficit <= 0.5:
                    break
                top = fig.subplotpars.top - deficit / fig.bbox.height
                if top <= fig.subplotpars.bottom:
                    break
                fig.subplots_adjust(top=top)
        save_figure(fig, save, dpi=dpi)

        if result:
            return fig, _sorted_table.drop(columns=["_plot_bin_label"], errors="ignore")
        return fig
    else:
        title_text = title if title is not None else f"{desc}{ending}"
        if metric_summary:
            if metric_summary_layout == "full_width_center":
                summary_text = _FullWidthBinMetricSummary(
                    ax1,
                    metric_summary,
                    fontsize=summary_fontsize,
                    color=axis_theme,
                )
                ax1.add_artist(summary_text)
            else:
                # 摘要挂在主轴上，便于外层共享图例布局统一识别并预留顶部空间。
                summary_text = ax1.text(
                    0.0,
                    1.0,
                    metric_summary,
                    transform=ax1.transAxes,
                    ha="left",
                    va="bottom",
                    fontsize=summary_fontsize,
                    color=axis_theme,
                    bbox=dict(
                        boxstyle="square,pad=0.28",
                        facecolor="white",
                        edgecolor=axis_theme,
                        alpha=0.9,
                        linewidth=0.8,
                    ),
                    clip_on=False,
                )
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
                _fit_bin_metric_summary_text(
                    summary_text,
                    _summary_source,
                    renderer,
                    ax1.get_window_extent(renderer).width,
                    preferred_fontsize=summary_fontsize,
                    minimum_fontsize=summary_fontsize,
                )
            _layout_embedded_bin_plot_header(fig, ax1, ax2, summary_text, title_text)
        else:
            ax1.set_title(title_text)
        if result:
            return ax1, _sorted_table.drop(columns=["_plot_bin_label"], errors="ignore")
        return ax1


def corr_plot(
    data,
    fontsize=16,
    mask=False,
    save=None,
    annot=True,
    max_len=35,
    linewidths=0.1,
    fmt=".2f",
    step=11,
    linecolor="white",
    ax=None,
    figsize=(16, 8),
    dpi: int = 240,
    *,
    precomputed: bool = False,
    **kwargs,
):
    """特征相关性热力图.

    :param dpi: 默认值为 ``240`` 。保存图片的分辨率（每英寸点数）；仅在保存图片时影响输出文件的像素尺寸
    :type dpi: int

    :param data: 特征数据
    :param precomputed: 默认 False。传入已计算的相关系数矩阵时设为 True，矩阵行列名称与顺序须一致。
    :type precomputed: bool
    :param figsize: 默认值为 ``(16, 8)`` 。图像尺寸（创建新图时使用）
    :param fontsize: 默认值为 ``16`` 。字体大小
    :param mask: 默认值为 ``False`` 。是否只显示下三角
    :param save: 默认值为 ``None`` 。保存路径
    :param annot: 默认值为 ``True`` 。是否显示数值
    :param max_len: 默认值为 ``35`` 。特征名最大长度
    :param fmt: 默认值为 ``'.2f'`` 。数值格式
    :param step: 默认值为 ``11`` 。色阶步数
    :param linewidths: 默认值为 ``0.1`` 。边框宽度
    :param linecolor: 默认值为 ``'white'`` 。边框颜色
    :param ax: 默认值为 ``None`` 。可选的 matplotlib Axes 对象
    :return: matplotlib Figure 或 Axes（传入 ax 时返回 ax）

    **参考样例**

    >>> from hscredit.core.viz import corr_plot
    >>> corr_plot(df[['score', 'age', 'income']])
    >>> corr_plot(df[num_cols], mask=True, annot=False)   # 只显示下三角、不标注数值
    """
    if precomputed and not data.index.equals(data.columns):
        raise ValueError("预计算的相关系数矩阵必须具有相同的行列名称与顺序")
    corr = data if precomputed else data.corr()
    if max_len is not None:
        labels = {c: f"{str(c)[:max_len]}..." for c in corr.columns if len(str(c)) > max_len}
        corr = corr.rename(columns=labels, index=labels)

    corr_mask = np.zeros_like(corr, dtype=bool)
    corr_mask[np.triu_indices_from(corr_mask)] = True

    # 获取或创建 Axes
    if ax is None:
        fig, ax = _create_subplots(figsize=figsize)
        return_ax = False
    else:
        fig = ax.figure
        return_ax = True

    map_plot = sns.heatmap(
        corr,
        cmap=make_diverging_cmap("hscredit_corr", n=max(step, 3)),
        vmax=1,
        vmin=-1,
        center=0,
        square=True,
        linewidths=linewidths,
        annot=annot,
        fmt=fmt,
        linecolor=linecolor,
        robust=True,
        cbar=True,
        ax=ax,
        mask=corr_mask if mask else None,
        **kwargs,
    )

    map_plot.tick_params(axis="x", labelrotation=270, labelsize=fontsize)
    map_plot.tick_params(axis="y", labelrotation=0, labelsize=fontsize)
    setup_axis_style(map_plot)
    if map_plot.collections and map_plot.collections[0].colorbar is not None:
        setup_axis_style(map_plot.collections[0].colorbar.ax)

    if not return_ax:
        save_figure(fig, save, dpi=dpi)
        return fig
    else:
        return ax


def ks_plot(
    score,
    target,
    title="",
    fontsize=14,
    figsize=(16, 8),
    save=None,
    colors=None,
    anchor=None,
    axes=None,
    ax=None,
    curve="both",
    pos_label=1,
    score_direction="auto",
    sample_weight=None,
    *,
    dpi: int = 240,
):
    """KS曲线和ROC曲线.

    :param dpi: 默认值为 ``240`` 。保存图片的分辨率（每英寸点数）；仅在保存图片时影响输出文件的像素尺寸
    :type dpi: int

    :param score: 预测分数或评分
    :param target: 真实标签
    :param title: 默认值为 ``''`` 。图表标题
    :param fontsize: 默认值为 ``14`` 。字体大小
    :param figsize: 默认值为 ``(16, 8)`` 。图像尺寸（创建新图时使用）
    :param save: 默认值为 ``None`` 。保存路径
    :param colors: 默认值为 ``None`` 。配色方案
    :param anchor: 图例位置；默认根据实际图高自适应，显式传入时以用户值为准
    :param axes: 默认值为 ``None`` 。可选的 matplotlib Axes 对象数组 [ax1, ax2]
    :param ax: 默认值为 ``None`` 。可选的单个 Axes（配合 curve='ks'/'roc' 仅绘制单条曲线时使用）
    :param curve: 绘制内容，默认 ``'both'`` ：

        - ``'both'`` ：同时绘制 KS 曲线与 ROC 曲线（需两个 Axes）

        - ``'ks'`` ：仅绘制 KS 曲线（单个 Axes，便于嵌入组合图）

        - ``'roc'`` ：仅绘制 ROC 曲线（单个 Axes）

    :param pos_label: 正样本标签，默认 1；字符串或非 0/1 标签必须显式指定
    :param score_direction: 分数方向，可选 auto（默认，AUC 小于 0.5 时自动反向）、
        higher_risk（值越大正样本风险越高）或 higher_safe（值越大越安全）

    :param sample_weight: 默认值为 ``None`` 。可选非负样本权重；传入后曲线、AUC和覆盖率均按权重计算

    同分样本按同一阈值整体累计；标签或分数缺失的样本成对删除，同一权重下KS与 ``metrics.ks`` 一致。

    :return: matplotlib Figure 或 Axes（嵌入模式下返回所用 Axes）

    **参考样例**

    >>> from hscredit.core.viz import ks_plot
    >>> ks_plot(df['score'], df['target'], title='衡枢鉴真分')
    >>> ks_plot(y_prob, y_true, curve='ks')   # 仅 KS 曲线
    """
    if colors is None:
        colors = DEFAULT_COLORS
    if curve not in ("both", "ks", "roc"):
        raise ValueError("curve 仅支持 'both'/'ks'/'roc'")

    # 兼容 axes 和 ax 参数；不能对 ndarray 使用布尔求值。
    if axes is None and isinstance(ax, (list, tuple, np.ndarray)):
        axes = ax

    result = _binary_roc_statistics(target, score, pos_label, score_direction, sample_weight)
    auc_value = result.auc
    if result.auto_reversed:
        warnings.warn("评分 AUC 小于 50%，已按“值越大越安全”自动反向后绘图")
    coverage, fpr, tpr = result.coverage, result.fpr, result.tpr
    df_ks = pd.DataFrame({"group": coverage, "cumgood": fpr, "cumbad": tpr, "ks": np.abs(tpr - fpr)})

    need_ks = curve in ("both", "ks")
    need_roc = curve in ("both", "roc")

    def _is_single_ax(obj):
        return obj is not None and hasattr(obj, "plot") and not hasattr(obj, "__len__")

    # 获取或创建 Axes
    if curve == "both":
        if _is_single_ax(axes):
            # 传入的是单个 Axes，只用第一个子图，另建一个用于 ROC 曲线
            fig = axes.figure
            ax1 = axes
            ax2 = fig.add_subplot(122)
            return_axes = True
        elif axes is not None and hasattr(axes, "__len__") and len(axes) >= 2:
            ax1, ax2 = axes[0], axes[1]
            fig = ax1.figure
            return_axes = True
        else:
            fig, _ax = _create_subplots(1, 2, figsize=figsize)
            ax1, ax2 = _ax[0], _ax[1]
            return_axes = False
    else:
        # 单曲线模式：仅需一个 Axes
        single = axes if _is_single_ax(axes) else (ax if _is_single_ax(ax) else None)
        if single is None and axes is not None and hasattr(axes, "__len__") and len(axes) >= 1:
            single = axes[0]
        if single is not None:
            target_ax = single
            fig = target_ax.figure
            return_axes = True
        else:
            fig, target_ax = _create_subplots(figsize=figsize)
            return_axes = False
        ax1 = target_ax if curve == "ks" else None
        ax2 = target_ax if curve == "roc" else None

    handles1, labels1, handles2, labels2 = [], [], [], []

    # KS曲线
    if need_ks:
        dfks = df_ks.loc[lambda x: x.ks == max(x.ks)].sort_values("group").iloc[0]

        ax1.plot(df_ks.group, df_ks.ks, color=colors[0], label="KS曲线")
        ax1.plot(df_ks.group, df_ks.cumgood, color=colors[1], label="累积好客户占比")
        ax1.plot(df_ks.group, df_ks.cumbad, color=colors[2], label="累积坏客户占比")
        ax1.fill_between(df_ks.group, df_ks.cumbad, df_ks.cumgood, color=colors[0], alpha=0.25)

        ax1.plot([dfks["group"], dfks["group"]], [0, dfks["ks"]], "r--")
        ax1.text(
            dfks["group"],
            dfks["ks"],
            f"KS: {round(dfks['ks'], 4)} at: {dfks.group:.2%}",
            horizontalalignment="center",
            fontsize=fontsize,
        )

        ax1.set_xlabel("累计样本占比", fontsize=fontsize)
        ax1.set_ylabel("累计坏/好样本占比", fontsize=fontsize)
        ax1.set_xlim((0, 1))
        ax1.set_ylim((0, 1))
        handles1, labels1 = ax1.get_legend_handles_labels()

    # ROC曲线
    if need_roc:
        ax2.plot(fpr, tpr, color=colors[0], label="ROC 曲线")
        ax2.stackplot(fpr, tpr, color=colors[0], alpha=0.25)
        ax2.plot([0, 1], [0, 1], color=colors[1], lw=2, linestyle=":")
        ax2.text(0.5, 0.5, f"AUC: {auc_value:.4f}", fontsize=fontsize, horizontalalignment="center", transform=ax2.transAxes)

        ax2.set_xlabel("假正例率", fontsize=fontsize)
        ax2.set_ylabel("真正例率", fontsize=fontsize)
        ax2.set_xlim((0, 1))
        ax2.set_ylim((0, 1))
        if curve == "both":
            ax2.yaxis.tick_right()
            ax2.yaxis.set_label_position("right")
        handles2, labels2 = ax2.get_legend_handles_labels()

    for plot_ax in (ax1, ax2):
        if plot_ax is not None:
            setup_axis_style(plot_ax, colors)

    if not return_axes:
        if curve == "both":
            title_artist = fig.suptitle(title or "K-S 与 ROC 曲线", fontsize=fontsize, fontweight="bold")
            legend_anchor = 0.945 if anchor is None else anchor
            legend = fig.legend(
                handles1 + handles2,
                labels1 + labels2,
                loc="upper center",
                ncol=len(labels1 + labels2),
                bbox_to_anchor=(0.5, legend_anchor),
                frameon=False,
            )
        else:
            single_ax = ax1 if curve == "ks" else ax2
            if title:
                single_ax.set_title(f"{title}", fontsize=fontsize)
            handles, labels = handles1 + handles2, labels1 + labels2
            if labels:
                single_ax.legend(handles, labels, loc="best", frameon=False, fontsize=max(fontsize - 4, 8))
        _tight_layout(fig)
        if curve == "both" and anchor is None:
            _layout_top_center_legend(fig, legend, title=title_artist, axes=[ax1, ax2])
        save_figure(fig, save, dpi=dpi)
        return fig
    else:
        if curve == "both":
            return axes
        single_ax = ax1 if curve == "ks" else ax2
        if title:
            single_ax.set_title(f"{title}", fontsize=fontsize)
        handles, labels = handles1 + handles2, labels1 + labels2
        if labels:
            single_ax.legend(handles, labels, loc="best", frameon=False, fontsize=max(fontsize - 4, 7))
        return single_ax


def hist_plot(
    score,
    y_true=None,
    figsize=(15, 10),
    bins=30,
    save=None,
    labels=None,
    desc="",
    anchor=None,
    fontsize=14,
    kde=False,
    title=None,
    ax=None,
    dpi: int = 240,
    **kwargs,
):
    """特征值分布直方图.

    :param dpi: 默认值为 ``240`` 。保存图片的分辨率（每英寸点数）；仅在保存图片时影响输出文件的像素尺寸
    :type dpi: int

    :param score: 特征值
    :param y_true: 默认值为 ``None`` 。标签
    :param figsize: 默认值为 ``(15, 10)`` 。图像尺寸（创建新图时使用）
    :param bins: 默认值为 ``30`` 。分箱数
    :param save: 默认值为 ``None`` 。保存路径
    :param labels: 默认值为 ``None`` 。图例标签
    :param desc: 默认值为 ``''`` 。描述
    :param anchor: 图例位置；默认根据实际图高自适应，显式传入时以用户值为准
    :param fontsize: 默认值为 ``14`` 。字体大小
    :param kde: 默认值为 ``False`` 。是否显示核密度估计
    :param title: 默认值为 ``None`` 。完整标题（优先级高于 desc）
    :param ax: 默认值为 ``None`` 。可选的 matplotlib Axes 对象
    :param kwargs: 其他参数
    :return: matplotlib Figure 或 Axes（传入 ax 时返回 ax）

    **参考样例**

    >>> from hscredit.core.viz import hist_plot
    >>> hist_plot(df['score'])                              # 整体分布
    >>> hist_plot(df['score'], y_true=df['target'], kde=True)  # 好/坏分组叠加 + 核密度
    """
    if labels is None:
        labels = ["好样本", "坏样本"]

    score = normalize_seaborn_inf(score)

    target_unique = 1 if y_true is None else len(np.unique(y_true))

    if y_true is not None:
        label_mapping = labels if isinstance(labels, dict) else dict(enumerate(labels))
        y_true = y_true.map(label_mapping)
        hue_order = list(label_mapping.values())
    else:
        y_true = None
        hue_order = None

    # 获取或创建 Axes
    if ax is not None:
        return_ax = True
        fig = ax.figure
    else:
        return_ax = False
        fig, ax = _create_subplots(1, 1, figsize=figsize)

    if y_true is not None:
        series_colors = get_series_colors(len(label_mapping))
        # 绘制顺序可以反转，标签 0/1 的好坏样本颜色不能随之反转。
        palette = {label: DEFAULT_COLORS[int(value)] if value in (0, 1) else series_colors[position] for position, (value, label) in enumerate(label_mapping.items())}

    # 处理 hue_order 参数
    if hue_order is not None:
        hue_order_final = hue_order[::-1]
    else:
        hue_order_final = None

    hist_kwargs = dict(
        x=score,
        hue=y_true,
        element="step",
        stat="probability",
        bins=bins,
        common_bins=True,
        common_norm=True,
        ax=ax,
        kde=kde,
    )
    if y_true is not None:
        hist_kwargs.update(palette=palette, hue_order=hue_order_final)
    else:
        hist_kwargs.update(color=kwargs.pop("color", DEFAULT_COLORS[0]))

    sns.histplot(**hist_kwargs, **kwargs)

    # 使用公共函数设置坐标轴样式
    setup_axis_style(ax)

    ax.set_xlabel("值域范围", fontsize=fontsize)
    ax.set_ylabel("样本占比", fontsize=fontsize)
    ax.yaxis.set_major_formatter(PercentFormatter(1))

    # 标题处理：独立画布使用 Figure 标题，为标题/图例/坐标轴建立稳定的三段布局。
    title_text = title if title is not None else f"{desc + ' ' if desc else '特征'}分布情况"
    if return_ax:
        title_artist = ax.set_title(title_text, fontsize=fontsize)
    else:
        title_artist = fig.suptitle(title_text, fontsize=fontsize)

    if y_true is not None:
        legend_anchor = 1.15 if anchor is None else anchor
        native_legend = ax.get_legend()
        if native_legend is not None:
            handles = getattr(native_legend, "legend_handles", None)
            if handles is None:
                handles = native_legend.legendHandles
            legend_labels = [text.get_text() for text in native_legend.get_texts()]
            by_label = dict(zip(legend_labels, handles))
            legend_labels = [label for label in hue_order if label in by_label]
            handles = [by_label[label] for label in legend_labels]
        else:
            handles, legend_labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(
                handles,
                legend_labels,
                loc="upper center",
                ncol=len(handles),
                bbox_to_anchor=(0.5, legend_anchor),
                frameon=False,
                fontsize=fontsize,
            )
        else:
            ax.legend(
                hue_order,
                loc="upper center",
                ncol=target_unique,
                bbox_to_anchor=(0.5, legend_anchor),
                frameon=False,
                fontsize=fontsize,
            )

    if not return_ax:
        fig.tight_layout()
        if y_true is not None and anchor is None:
            _layout_top_center_legend(fig, ax.get_legend(), title=title_artist, axes=[ax])
        save_figure(fig, save, dpi=dpi)
        return fig
    else:
        return ax


@binning_options
def psi_plot(
    expected,
    actual,
    y=None,
    labels=None,
    desc="",
    save=None,
    colors=None,
    figsize=(15, 8),
    anchor=None,
    width=0.35,
    result=False,
    plot=True,
    max_len=None,
    hatch=True,
    title=None,
    dpi: int = 240,
    bin_params=None,
    **kwargs,
):
    """PSI稳定性分析图.

    支持两种输入方式：

    1. 直接传入原始分数数据（pd.Series 或单列 pd.DataFrame），自动分箱计算PSI

    2. 传入已计算好的分箱表（pd.DataFrame，含 '分箱' 列），直接绘图

    :param dpi: 默认值为 ``240`` 。保存图片的分辨率（每英寸点数）；仅在保存图片时影响输出文件的像素尺寸
    :type dpi: int

    :param expected: 期望分布（原始数据或分箱表）
    :param actual: 实际分布（原始数据或分箱表）
    :param y: 默认值为 ``None`` 。目标变量（pd.Series），用于绘制坏样本率折线图。当传入原始数据时
        应与 expected/actual 长度之和一致，按相同分箱计算坏样本率；为 None 时仅展示
        预期/实际样本占比，不创建坏样本率副轴和图例。

    :param labels: 默认值为 ``None`` 。标签
    :param desc: 默认值为 ``''`` 。描述
    :param save: 默认值为 ``None`` 。保存路径
    :param colors: 默认值为 ``None`` 。配色
    :param figsize: 默认值为 ``(15, 8)`` 。图像尺寸
    :param anchor: 图例位置；默认根据实际图高自适应，显式传入时以用户值为准
    :param width: 默认值为 ``0.35`` 。柱宽
    :param result: 默认值为 ``False`` 。是否返回统计表
    :param plot: 默认值为 ``True`` 。是否绘图
    :param max_len: 默认值为 ``None`` 。标签最大长度
    :param hatch: 默认值为 ``True`` 。是否显示斜线
    :param title: 默认值为 ``None`` 。完整标题（优先级高于 desc）
    :return: 当 ``result=True`` 时返回 PSI 分箱统计表（ ``pd.DataFrame`` ），否则返回图对象

    **参考样例**

    >>> from hscredit.core.viz import psi_plot
    >>> # 原始分数：自动分箱并计算 PSI
    >>> psi_plot(train_df['score'], test_df['score'], desc='评分')
    >>> # 叠加坏样本率折线，并返回统计表
    >>> combined_y = pd.concat([train_df['target'], test_df['target']], ignore_index=True)
    >>> tbl = psi_plot(train_df['score'], test_df['score'], y=combined_y, result=True)
    """
    if labels is None:
        labels = ["预期", "实际"]
    if colors is None:
        colors = DEFAULT_COLORS
    show_bad_rate = y is not None

    # 统一提取一维数值数组
    def _to_series(data):
        if isinstance(data, np.ndarray):
            return pd.Series(data.ravel(), name=data.name if hasattr(data, "name") else None)
        if isinstance(data, pd.Series):
            return data
        return data.iloc[:, 0]

    def _has_bins(data):
        if isinstance(data, np.ndarray):
            return False
        if isinstance(data, pd.Series):
            return False
        # 分箱表: 有 '分箱' + '样本总数' (分箱统计表)
        if "分箱" in data.columns and "样本总数" in data.columns:
            return True
        # psi_table 输出: 有 '分箱' + '期望样本数' + '实际样本数'
        if "分箱" in data.columns and "期望样本数" in data.columns and "实际样本数" in data.columns:
            return True
        return False

    exp_series = _to_series(expected)
    act_series = _to_series(actual)

    if _has_bins(expected) and _has_bins(actual):
        # 检查是否为 psi_table 输出格式（有 '期望样本数' 列）
        is_psi_table_fmt = "期望样本数" in expected.columns and "实际样本数" in expected.columns and "期望样本数" in actual.columns and "实际样本数" in actual.columns

        if is_psi_table_fmt:
            # psi_table 格式：重命名期望/实际列，再 merge
            exp_renamed = expected.rename(
                columns={
                    "期望样本数": f"{labels[0]}样本数",
                    "期望占比": f"{labels[0]}样本占比",
                }
            )
            act_renamed = actual.rename(
                columns={
                    "实际样本数": f"{labels[1]}样本数",
                    "实际占比": f"{labels[1]}样本占比",
                }
            )
            cols_to_keep = [
                "分箱",
                f"{labels[0]}样本数",
                f"{labels[0]}样本占比",
                f"{labels[1]}样本数",
                f"{labels[1]}样本占比",
            ]
            exp_cols = {c: c for c in cols_to_keep if c in exp_renamed.columns}
            act_cols = {c: c for c in cols_to_keep if c in act_renamed.columns}
            df_psi = exp_renamed[list(exp_cols.values())].merge(act_renamed[list(act_cols.values())], on="分箱", how="outer").replace(np.nan, 0)
            # psi_table 输出没有坏样本率列，设为0避免绘图报错
            for lbl in labels:
                df_psi[f"{lbl}坏样本率"] = 0.0
        else:
            # 分箱表格式：分别重命名 '样本总数' + '样本占比' + '坏样本率' 列
            exp_renamed = expected.rename(
                columns={
                    "样本总数": f"{labels[0]}样本数",
                    "样本占比": f"{labels[0]}样本占比",
                    "坏样本率": f"{labels[0]}坏样本率",
                }
            )
            act_renamed = actual.rename(
                columns={
                    "样本总数": f"{labels[1]}样本数",
                    "样本占比": f"{labels[1]}样本占比",
                    "坏样本率": f"{labels[1]}坏样本率",
                }
            )
            df_psi = exp_renamed.merge(act_renamed, on="分箱", how="outer").replace(np.nan, 0)
        df_psi[f"{labels[1]}% - {labels[0]}%"] = df_psi[f"{labels[1]}样本占比"] - df_psi[f"{labels[0]}样本占比"]
        df_psi[f"ln({labels[1]}% / {labels[0]}%)"] = np.log(df_psi[f"{labels[1]}样本占比"] / df_psi[f"{labels[0]}样本占比"])
        df_psi["分档PSI值"] = df_psi[f"{labels[1]}% - {labels[0]}%"] * df_psi[f"ln({labels[1]}% / {labels[0]}%)"]
        df_psi = df_psi.fillna(0).replace([np.inf, -np.inf], 0)
        df_psi["总体PSI值"] = df_psi["分档PSI值"].sum()
        df_psi["指标名称"] = desc
    else:
        # 路径B：传入原始分数，使用同一个分箱器计算 PSI 与坏样本率。

        # 创建统一 binner，避免 PSI 分布与坏样本率使用不同的分箱。
        from ..binning import OptimalBinning

        exp_values = exp_series.rename("value").reset_index(drop=True)
        act_values = act_series.rename("value").reset_index(drop=True)
        combined = pd.concat([exp_values, act_values], ignore_index=True)
        dummy_y = np.arange(len(combined), dtype=int) % 2
        binning_kwargs = dict(kwargs)
        method = binning_kwargs.pop("method", "quantile")
        max_n_bins = binning_kwargs.pop("max_n_bins", 10)
        min_bin_size = binning_kwargs.pop("min_bin_size", 0.01)
        binner = OptimalBinning(
            method=method,
            max_n_bins=max_n_bins,
            min_bin_size=min_bin_size,
            verbose=False,
            **binning_kwargs,
        )
        binner.fit(combined.to_frame(), dummy_y)

        exp_frame = exp_values.to_frame()
        act_frame = act_values.to_frame()
        exp_bins = binner.transform(exp_frame, metric="indices").values.flatten()
        act_bins = binner.transform(act_frame, metric="indices").values.flatten()

        # 如果传入了 y，计算各分箱的坏样本率
        if y is not None:
            y_combined = pd.Series(np.asarray(y).reshape(-1), name="y").reset_index(drop=True)
            expected_length = len(exp_values) + len(act_values)
            if len(y_combined) != expected_length:
                raise ValueError(f"y 长度应等于 expected 与 actual 长度之和: " f"{len(y_combined)} != {expected_length}")
            exp_y = y_combined.iloc[: len(exp_values)].to_numpy()
            act_y = y_combined.iloc[len(exp_values) :].to_numpy()
            _bad_exp_map = pd.DataFrame({"bin": exp_bins, "y": exp_y}).groupby("bin")["y"].mean().to_dict()
            _bad_act_map = pd.DataFrame({"bin": act_bins, "y": act_y}).groupby("bin")["y"].mean().to_dict()
        else:
            _bad_exp_map = {}
            _bad_act_map = {}

        unique_bins = sorted(set(exp_bins) | set(act_bins))
        bin_table = binner.bin_tables_.get("value")

        def _bin_label(bin_idx):
            if bin_table is not None and 0 <= int(bin_idx) < len(bin_table) and "分箱标签" in bin_table.columns:
                return bin_table.iloc[int(bin_idx)]["分箱标签"]
            return f"Bin_{bin_idx}"

        rows = []
        epsilon = 1e-10
        for bin_idx in unique_bins:
            exp_count = int(np.sum(exp_bins == bin_idx))
            act_count = int(np.sum(act_bins == bin_idx))
            exp_prop = max(exp_count / len(exp_bins), epsilon) if len(exp_bins) else epsilon
            act_prop = max(act_count / len(act_bins), epsilon) if len(act_bins) else epsilon
            rows.append(
                {
                    "分箱": _bin_label(bin_idx),
                    f"{labels[0]}样本数": exp_count,
                    f"{labels[1]}样本数": act_count,
                    f"{labels[0]}样本占比": exp_prop,
                    f"{labels[1]}样本占比": act_prop,
                    "分档PSI值": (act_prop - exp_prop) * np.log(act_prop / exp_prop),
                    "_bin_idx": bin_idx,
                }
            )
        df_psi = pd.DataFrame(rows)
        # 坏样本率：优先使用 y 计算的值，否则设为 0
        for lbl, bad_map in [(labels[0], _bad_exp_map), (labels[1], _bad_act_map)]:
            if bad_map:
                df_psi[f"{lbl}坏样本率"] = df_psi["_bin_idx"].apply(lambda b: bad_map.get(b, 0.0))
            else:
                df_psi[f"{lbl}坏样本率"] = 0.0
        # 补充 result=True 需要的差值列
        df_psi[f"{labels[1]}% - {labels[0]}%"] = df_psi[f"{labels[1]}样本占比"] - df_psi[f"{labels[0]}样本占比"]
        df_psi[f"ln({labels[1]}% / {labels[0]}%)"] = np.log(df_psi[f"{labels[1]}样本占比"] / df_psi[f"{labels[0]}样本占比"])
        df_psi["总体PSI值"] = df_psi["分档PSI值"].sum()
        df_psi["指标名称"] = desc
        df_psi = df_psi.drop(columns=["_bin_idx"])

    if plot:
        x = df_psi["分箱"].apply(lambda label: label if max_len is None or len(str(label)) < max_len else f"{str(label)[:max_len]}...")
        x_indexes = np.arange(len(x))
        fig, ax1 = _create_subplots(figsize=figsize)

        ax1.bar(
            x_indexes - width / 2,
            df_psi[f"{labels[0]}样本占比"],
            width,
            label=f"{labels[0]}样本占比",
            color=colors[0],
            hatch="/" if hatch else None,
            edgecolor="white" if hatch else None,
        )
        ax1.bar(
            x_indexes + width / 2,
            df_psi[f"{labels[1]}样本占比"],
            width,
            label=f"{labels[1]}样本占比",
            color=colors[1],
            hatch="\\" if hatch else None,
            edgecolor="white" if hatch else None,
        )

        ax1.set_ylabel("样本占比")
        ax1.yaxis.set_major_formatter(PercentFormatter(1))
        ax1.set_xticks(x_indexes)
        ax1.set_xticklabels(x)
        ax1.tick_params(axis="x", labelrotation=90)

        ax2 = None
        if show_bad_rate:
            ax2 = ax1.twinx()
            # 长类别标签截断后可能相同，曲线必须与柱状图按原始箱序对齐。
            ax2.plot(x_indexes, df_psi[f"{labels[0]}坏样本率"], color=colors[0], label=f"{labels[0]}坏样本率", linestyle=(5, (10, 3)))
            ax2.plot(x_indexes, df_psi[f"{labels[1]}坏样本率"], color=colors[1], label=f"{labels[1]}坏样本率", linestyle=(5, (10, 3)))
            ax2.scatter(x_indexes, df_psi[f"{labels[0]}坏样本率"], marker=".")
            ax2.scatter(x_indexes, df_psi[f"{labels[1]}坏样本率"], marker=".")
            ax2.set_ylabel("坏样本率")
            ax2.yaxis.set_major_formatter(PercentFormatter(1))

        # 标题处理：优先使用 title 参数
        if title is not None:
            title_artist = fig.suptitle(title)
        else:
            title_artist = fig.suptitle(f"{desc + ' ' if desc else ''}{labels[0]} vs {labels[1]} " f"群体稳定性指数(PSI): {df_psi['分档PSI值'].sum():.4f}")

        handles1, labels1 = ax1.get_legend_handles_labels()
        handles2, labels2 = ax2.get_legend_handles_labels() if ax2 is not None else ([], [])
        legend_anchor = 0.94 if anchor is None else anchor
        legend = fig.legend(
            handles1 + handles2,
            labels1 + labels2,
            loc="upper center",
            ncol=len(labels1 + labels2),
            bbox_to_anchor=(0.5, legend_anchor),
            frameon=False,
        )

        fig.tight_layout()
        if anchor is None:
            panel_axes = [ax1, ax2] if ax2 is not None else [ax1]
            _layout_top_center_legend(fig, legend, title=title_artist, axes=panel_axes)

        if save:
            save_figure(fig, save, dpi=dpi)

    if result:
        return df_psi[
            [
                "指标名称",
                "分箱",
                f"{labels[0]}样本数",
                f"{labels[0]}样本占比",
                f"{labels[0]}坏样本率",
                f"{labels[1]}样本数",
                f"{labels[1]}样本占比",
                f"{labels[1]}坏样本率",
                f"{labels[1]}% - {labels[0]}%",
                f"ln({labels[1]}% / {labels[0]}%)",
                "分档PSI值",
                "总体PSI值",
            ]
        ]
    if plot:
        return fig


def dataframe_plot(
    df,
    row_height=0.4,
    fontsize=14,
    header_color=None,
    row_colors=None,
    edge_color="w",
    bbox=[0, 0, 1, 1],
    header_columns=0,
    ax=None,
    save=None,
    dpi: int = 240,
    **kwargs,
):
    """将DataFrame转换为图像.

    :param dpi: 默认值为 ``240`` 。保存图片的分辨率（每英寸点数）；仅在保存图片时影响输出文件的像素尺寸
    :type dpi: int

    :param df: 数据框
    :param row_height: 默认值为 ``0.4`` 。行高
    :param fontsize: 默认值为 ``14`` 。字体大小
    :param header_color: 默认值为 ``None`` 。表头颜色
    :param row_colors: 默认值为 ``None`` 。行颜色
    :param edge_color: 默认值为 ``'w'`` 。边框颜色
    :param bbox: 默认值为 ``[0, 0, 1, 1]`` 。边框
    :param header_columns: 默认值为 ``0`` 。表头列数
    :param ax: 默认值为 ``None`` 。坐标系
    :param save: 默认值为 ``None`` 。保存路径
    :return: matplotlib Figure

    **参考样例**

    >>> from hscredit.core.viz import dataframe_plot
    >>> # 将统计表渲染为图片，便于嵌入报告或拼接子图
    >>> dataframe_plot(summary_df, save='摘要表.png')
    """
    if header_color is None:
        header_color = DEFAULT_COLORS[0]
    if row_colors is None:
        row_colors = ["#EEF1FF", "w"]

    data = df.copy()
    for col in data.select_dtypes("datetime"):
        data[col] = data[col].dt.strftime("%Y-%m-%d")

    for col in data.select_dtypes("float"):
        data[col] = data[col].apply(lambda x: np.nan if pd.isnull(x) else round(x, 4))

    data = data.astype(object).where(data.notna(), "")

    cols_width = [max(data[col].apply(lambda x: len(str(x).encode())).max(), len(str(col).encode())) / 8.0 for col in data.columns]

    if ax is None:
        size = (sum(cols_width), (len(data) + 1) * row_height)
        fig, ax = plt.subplots(figsize=size)
        ax.axis("off")
    else:
        fig = ax.get_figure()

    mpl_table = ax.table(cellText=data.values, colWidths=cols_width, bbox=bbox, colLabels=data.columns, **kwargs)

    mpl_table.auto_set_font_size(False)
    mpl_table.set_fontsize(fontsize)

    for k, cell in mpl_table._cells.items():
        cell.set_edgecolor(edge_color)
        if k[0] == 0 or k[1] < header_columns:
            cell.set_text_props(weight="bold", color="w")
            cell.set_facecolor(header_color)
        else:
            cell.set_facecolor(row_colors[k[0] % len(row_colors)])

    fig.tight_layout()

    save_figure(fig, save, dpi=dpi)

    return fig


@analysis_inputs("data", roles=("date",))
def distribution_plot(
    data,
    date="date",
    target: Optional[TargetInput] = None,
    save=None,
    figsize=(10, 6),
    colors=None,
    freq="M",
    anchor=None,
    result=False,
    hatch=True,
    overdue=None,
    dpds=None,
    title=None,
    del_grey: bool = False,
    *,
    overdue_operator: str = ">=",
    dpi: int = 240,
    handle_missing_target="drop",
):
    """样本时间分布图.

    支持两种模式：

    1. 单目标模式：传入 target 列名，展示好/坏样本堆叠柱状图 + 坏样本率折线

    2. 多逾期口径模式：传入 overdue + dpds，展示样本总数柱状图 + 多条坏样本率折线

    :param dpi: 默认值为 ``240`` 。保存图片的分辨率（每英寸点数）；仅在保存图片时影响输出文件的像素尺寸
    :type dpi: int

    :param data: 数据集
    :param date: 默认值为 ``'date'`` 。日期列名
    :param target: 默认值为 ``None`` 。支持列名、一维 Series/ndarray/list、callable，
        或 ``{标签名: 标签数据或 callable}``；与 ``overdue+dpds`` 互斥。
        callable 接收当前完整 DataFrame；Series 按索引对齐，数组和列表按行位置对应。
        None 且未指定逾期模式时使用数据中的 ``target`` 列。
    :type target: Optional[TargetInput]
    :param save: 默认值为 ``None`` 。保存路径
    :param figsize: 默认值为 ``(10, 6)`` 。图像尺寸
    :param colors: 默认值为 ``None`` 。配色
    :param freq: 默认值为 ``'M'`` 。日期频率，'D'/'W'/'M'/'Q'
    :param anchor: 图例位置；默认根据实际图高自适应，显式传入时以用户值为准
    :param result: 默认值为 ``False`` 。是否返回统计表
    :param hatch: 默认值为 ``True`` 。是否显示斜线
    :param overdue: 默认值为 ``None`` 。逾期天数字段名或字段名序列；与 ``dpds`` 必须同时传入，
        与 ``target`` 互斥，标签方向由 ``overdue_operator`` 控制。
    :param dpds: 默认值为 ``None`` 。逾期阈值标量或非空序列，支持整数或小数；
        必须与 ``overdue`` 同时传入。字段与阈值一一对应，二者长度必须一致。
    :param title: 默认值为 ``None`` 。图表标题
    :return: matplotlib Figure or pd.DataFrame

    **参考样例**

    >>> # 单目标模式
    >>> distribution_plot(df, date='apply_date', target='target')

    >>> # 多逾期口径模式
    >>> distribution_plot(
    ...     df, date='apply_date',
    ...     overdue=['dpd7', 'dpd15', 'dpd30'], dpds=[1, 1, 1]
    ... )

    :param del_grey: 是否逐标签剔除灰客户。``target`` 模式剔除非 0/1 的非缺失值；缺失由 handle_missing_target 独立处理；
        逾期模式下 ``>`` 剔除 ``(0, DPD]``，``>=`` 剔除 ``(0, DPD)``，
        ``<``、``<=`` 不设置灰区。各标签独立计算有效样本分母。
        默认 False；显式标签中非 0/1 值按 0 计算，逾期标签按比较结果计算。
    :param overdue_operator: 逾期标签比较符，支持 ``>`` 、 ``>=`` 、 ``<`` 、 ``<=`` ，默认 ``>=`` 。
        满足比较条件记为坏样本(1)，否则为好样本(0)。
        ``del_grey=True`` 时， ``>`` 剔除 ``(0, dpd]`` ， ``>=`` 剔除 ``(0, dpd)`` ；
        ``<`` 和 ``<=`` 暂无灰客户，保留参数但不剔除样本。

    :type overdue_operator: str

    :param handle_missing_target: 缺失标签策略，默认 drop 剔除；positive 归为正样本，negative 归为负样本，raise 报错。与 del_grey 独立。
    """
    validate_overdue_operator(overdue_operator)
    if colors is None:
        colors = DEFAULT_COLORS

    df, targets = bind_targets(
        data,
        target,
        overdue,
        dpds,
        del_grey,
        overdue_operator,
        default_target="target",
        paired=True,
        handle_missing_target=handle_missing_target,
    )
    target = targets.columns[0]

    if "time" not in str(df[date].dtype):
        df[date] = pd.to_datetime(df[date])

    resample_freq = normalize_freq(freq)

    # ---------- 多逾期口径模式 ----------
    if targets.mode == "overdue" or len(targets) > 1:
        # 按日期聚合样本总数
        df_indexed = df.set_index(date)
        total_counts = df_indexed.resample(resample_freq).size()
        total_counts.index = format_time_labels(total_counts.index, freq, period=False)

        fig, ax1 = _create_subplots(1, 1, figsize=figsize)
        total_counts.plot(
            kind="bar",
            ax=ax1,
            color=colors[0],
            hatch="/" if hatch else None,
            edgecolor="white" if hatch else None,
            legend=False,
            label="样本总数",
        )
        ax1.tick_params(axis="x", labelrotation=-90)
        ax1.set(xlabel=None)
        ax1.set_ylabel("样本数")

        if title is None:
            title = "不同时点多逾期口径坏样本率分布"
        title_artist = fig.suptitle(title)

        ax2 = ax1.twinx()
        # 定义多条折线的样式
        line_styles = ["--", "-.", ":", "-", (0, (3, 1, 1, 1))]
        # 多条逾期口径折线统一使用 hscredit 扩展色板（坏样本率/基线语义色打头），保持整体风格一致
        line_colors = colors[1:] if len(colors) > 1 else ([BAD_RATE_COLOR, REFERENCE_COLOR] + list(EXTENDED_COLORS))
        # 确保颜色足够
        if len(line_colors) < len(targets):
            line_colors = get_series_colors(len(targets))

        result_frames = []
        for i, (label, y_target) in enumerate(targets.y_map(df, "plain").items()):
            df_temp = df_indexed.copy()
            df_temp["_bad"] = y_target.values
            bad_rate = df_temp.resample(resample_freq)["_bad"].mean()
            bad_rate.index = format_time_labels(bad_rate.index, freq, period=False)

            style = line_styles[i % len(line_styles)]
            color = line_colors[i % len(line_colors)]
            bad_rate.plot(
                ax=ax2,
                color=color,
                style=style,
                linewidth=2,
                marker="o",
                markersize=4,
                markerfacecolor="white",
                label=label,
            )

            if result:
                rate_df = bad_rate.reset_index()
                rate_df.columns = ["日期", f"{label}_坏样本率"]
                result_frames.append(rate_df.set_index("日期"))

        ax2.set_ylabel("坏样本率")
        ax2.yaxis.set_major_formatter(PercentFormatter(1))

        handles1, labels1 = ax1.get_legend_handles_labels()
        handles2, labels2 = ax2.get_legend_handles_labels()
        legend_anchor = 0.94 if anchor is None else anchor
        legend = fig.legend(
            handles1 + handles2,
            labels1 + labels2,
            loc="upper center",
            ncol=min(len(labels1 + labels2), 6),
            bbox_to_anchor=(0.5, legend_anchor),
            frameon=False,
        )

        fig.tight_layout()
        if anchor is None:
            _layout_top_center_legend(fig, legend, title=title_artist, axes=[ax1, ax2])

        save_figure(fig, save, dpi=dpi)

        if result:
            counts_df = total_counts.reset_index()
            counts_df.columns = ["日期", "样本总数"]
            merged = counts_df.set_index("日期")
            for rf in result_frames:
                merged = merged.join(rf, how="left")
            return merged.reset_index()

        return fig

    # ---------- 单目标模式（原逻辑） ----------
    temp = (
        df.set_index(date)
        .assign(
            好样本=lambda x: (x[target] == 0).astype(int),
            坏样本=lambda x: (x[target] == 1).astype(int),
        )
        .resample(resample_freq)
        .agg({"好样本": "sum", "坏样本": "sum"})
    )

    temp.index = format_time_labels(temp.index, freq, period=False)

    fig, ax1 = plt.subplots(1, 1, figsize=figsize)
    temp.plot(
        kind="bar",
        stacked=True,
        ax=ax1,
        color=colors[:2],
        hatch="/" if hatch else None,
        edgecolor="white" if hatch else None,
        legend=False,
    )
    ax1.tick_params(axis="x", labelrotation=-90)
    ax1.set(xlabel=None)
    ax1.set_ylabel("样本数")

    if title is None:
        title = "不同时点数据集样本分布情况"
    title_artist = fig.suptitle(title)

    ax2 = ax1.twinx()
    (temp["坏样本"] / temp.sum(axis=1)).plot(ax=ax2, color=BAD_RATE_COLOR, style="--", linewidth=2, label="坏样本率")
    ax2.set_ylabel("坏样本率")
    ax2.yaxis.set_major_formatter(PercentFormatter(1))
    setup_axis_style(ax1, colors)
    setup_axis_style(ax2, colors)

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    legend_anchor = 0.94 if anchor is None else anchor
    legend = fig.legend(
        handles1 + handles2,
        labels1 + labels2,
        loc="upper center",
        ncol=len(labels1 + labels2),
        bbox_to_anchor=(0.5, legend_anchor),
        frameon=False,
    )

    fig.tight_layout()
    if anchor is None:
        _layout_top_center_legend(fig, legend, title=title_artist, axes=[ax1, ax2])

    save_figure(fig, save, dpi=dpi)

    if result:
        temp = temp.reset_index().rename(columns={date: "日期", "index": "日期", 0: "好样本", 1: "坏样本"})
        temp["样本总数"] = temp["坏样本"] + temp["好样本"]
        temp["样本占比"] = temp["样本总数"] / temp["样本总数"].sum()
        temp["好样本占比"] = temp["好样本"] / temp["好样本"].sum()
        temp["坏样本占比"] = temp["坏样本"] / temp["坏样本"].sum()
        temp["坏样本率"] = temp["坏样本"] / temp["样本总数"]

        return temp[["日期", "样本总数", "样本占比", "好样本", "好样本占比", "坏样本", "坏样本占比", "坏样本率"]]

    return fig


# ==================== 多维度分箱趋势图 ====================


def _compute_feature_bin_stats(
    data: pd.DataFrame,
    feature: str,
    target: str,
    group: Optional[str] = None,
    group_value: Optional[Any] = None,
    method: str = "quantile",
    max_n_bins: int = 10,
    min_bin_size: float = 0.02,
    rules: Optional[Dict] = None,
    special_codes: Optional[List] = None,
    fitted_binner=None,
    **kwargs,
) -> pd.DataFrame:
    """计算特征分箱统计.

    :param data: 输入数据
    :param feature: 特征列名
    :param target: 目标变量列名
    :param group: 分组列名
    :param group_value: 分组值
    :param method: 分箱方法
    :param max_n_bins: 最大分箱数
    :param min_bin_size: 最小箱占比
    :param rules: 预定义分箱规则
    :param special_codes: 特殊值列表
    :return: 分箱统计表
    """
    # 筛选分组数据
    if group is not None and group_value is not None:
        df_sub = data[data[group] == group_value].copy()
    else:
        df_sub = data.copy()

    if len(df_sub) == 0:
        return pd.DataFrame()

    X = df_sub[feature].copy()
    y = df_sub[target].copy()

    # 目标缺失无法参与监督统计；特征缺失与显式配置为 np.nan 的特殊值
    # 必须交给分箱器按统一保留箱契约处理。
    valid_mask = ~pd.isna(y)
    X_valid = X[valid_mask]
    y_valid = y[valid_mask]

    if len(X_valid) == 0:
        raise ValueError(f"特征 '{feature}' 没有目标非缺失的有效样本")

    # 使用 OptimalBinning 进行分箱
    from ..binning import OptimalBinning

    if fitted_binner is not None:
        binner = fitted_binner
    elif rules is not None and feature in rules:
        binner = OptimalBinning(
            user_splits={feature: rules[feature]},
            max_n_bins=max_n_bins,
            min_bin_size=min_bin_size,
            special_codes=special_codes,
            verbose=False,
            **kwargs,
        )
    else:
        binner = OptimalBinning(
            method=method,
            max_n_bins=max_n_bins,
            min_bin_size=min_bin_size,
            special_codes=special_codes,
            verbose=False,
            **kwargs,
        )

    if fitted_binner is None:
        binner.fit(X_valid.to_frame(), y_valid)
    bin_indices = binner.transform(X_valid.to_frame(), metric="indices").values.flatten()

    # compute_bin_stats 按实际箱号排序，因此标签也必须先按箱号建立映射；
    # 不能直接传入已经排好版的 bin_table 行序，否则 -1/-2 保留箱会使标签错位。
    bin_labels = None
    if feature in binner.bin_tables_:
        bin_table = binner.bin_tables_[feature]
        if "分箱" in bin_table.columns and "分箱标签" in bin_table.columns:
            label_by_bin = {-1: "缺失值", -2: "特殊值", -3: "未知类别"}
            for _, bin_row in bin_table.iterrows():
                bin_id = int(bin_row["分箱"])
                if bin_id == -1:
                    label = "缺失值"
                elif bin_id == -2:
                    label = "特殊值"
                else:
                    label = bin_row["分箱标签"]
                label_by_bin[bin_id] = label
            bin_labels = [label_by_bin.get(int(bin_id), f"分箱_{int(bin_id)}") for bin_id in np.unique(bin_indices)]

    stats_df = compute_bin_stats(bin_indices, y_valid.values, bin_labels=bin_labels, round_digits=False)

    # IV/KS 只使用特征和目标均非缺失的普通指标样本；保留箱统计仍在 stats_df 中。
    metric_mask = ~pd.isna(X_valid)
    X_metric = X_valid[metric_mask]
    y_metric = y_valid[metric_mask]
    has_both_classes = y_metric.nunique() > 1
    try:
        from ..metrics import iv as iv_metric

        iv_val = iv_metric(y_metric, X_metric) if has_both_classes else np.nan
    except Exception:
        iv_val = 0

    try:
        from ..metrics import ks as ks_metric

        ks_val = ks_metric(y_metric, X_metric) if has_both_classes else np.nan
    except Exception:
        ks_val = 0

    stats_df["iv_bin"] = iv_val / len(stats_df) if len(stats_df) > 0 else 0
    stats_df["ks_bin"] = ks_val
    stats_df["total_count"] = len(y_valid)
    stats_df["total_bad"] = y_valid.sum()
    stats_df["feature"] = feature
    return stats_df


def _bin_plot_legend_handles(colors: List[str]) -> List[Any]:
    """返回分箱图共享的四项标准图例。"""
    return [
        Patch(facecolor=colors[0], edgecolor="white", label="好样本"),
        Patch(facecolor=colors[1], edgecolor="white", label="坏样本"),
        Line2D(
            [0],
            [0],
            color=BAD_RATE_COLOR,
            linestyle=(0, (4, 3)),
            linewidth=2.1,
            marker="o",
            markersize=5,
            markerfacecolor="white",
            label="坏样本率",
        ),
        Line2D(
            [0],
            [0],
            color=REFERENCE_COLOR,
            linestyle=(0, (2, 2)),
            linewidth=1.8,
            label="整体坏样本率",
        ),
    ]


def _create_bin_plot_figure_legend(fig: plt.Figure, colors: List[str], anchor: float = 0.94) -> Any:
    """创建水平居中的 Figure 级分箱图图例。"""
    return fig.legend(
        handles=_bin_plot_legend_handles(colors),
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, anchor),
        frameon=False,
        fontsize=9,
    )


def _layout_bin_panel_rows(
    fig: plt.Figure,
    axes: List[Any],
    min_gap_points: float = 6.0,
    max_iterations: int = 8,
) -> None:
    """按真实渲染边界为多行分箱图保留垂直间距。"""
    panel_axes = sorted(
        (axis for axis in axes if axis.get_visible()),
        key=lambda axis: axis.get_position().y0,
        reverse=True,
    )
    panel_rows = []
    for axis in panel_axes:
        for row in panel_rows:
            if np.isclose(axis.get_position().y0, row[0].get_position().y0):
                row.append(axis)
                break
        else:
            panel_rows.append([axis])

    if len(panel_rows) < 2:
        return

    min_gap_pixels = float(min_gap_points) * fig.dpi / 72.0
    for _ in range(max_iterations):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        maximum_deficit = 0.0

        for upper_row, lower_row in zip(panel_rows, panel_rows[1:]):
            upper_bottoms = []
            for upper_axis in upper_row:
                upper_bottoms.append(upper_axis.get_window_extent(renderer).y0)
                upper_xaxis_bbox = upper_axis.xaxis.get_tightbbox(renderer)
                if upper_xaxis_bbox is not None and np.isfinite(upper_xaxis_bbox.y0):
                    upper_bottoms.append(upper_xaxis_bbox.y0)

            lower_header_tops = []
            for lower_axis in lower_row:
                lower_header_tops.append(lower_axis.get_window_extent(renderer).y1)
                if lower_axis.title.get_visible() and lower_axis.title.get_text().strip():
                    title_bbox = lower_axis.title.get_window_extent(renderer)
                    if np.isfinite(title_bbox.y1):
                        lower_header_tops.append(title_bbox.y1)
                for artist in [*lower_axis.texts, *lower_axis.artists]:
                    if artist.get_visible() and artist.get_gid() == "bin-metric-summary":
                        summary_bbox = artist.get_window_extent(renderer)
                        if np.isfinite(summary_bbox.y1):
                            lower_header_tops.append(summary_bbox.y1)

            actual_gap = min(upper_bottoms) - max(lower_header_tops)
            maximum_deficit = max(maximum_deficit, min_gap_pixels - actual_gap)

        if maximum_deficit <= 0.05:
            return

        average_axis_height = np.mean([axis.get_window_extent(renderer).height for axis in panel_axes])
        if not np.isfinite(average_axis_height) or average_axis_height <= 0:
            return
        fig.subplots_adjust(hspace=fig.subplotpars.hspace + maximum_deficit / average_axis_height)


def _layout_bin_panel_columns(
    fig: plt.Figure,
    axes: List[Any],
    min_gap_points: float = 6.0,
    max_iterations: int = 8,
) -> None:
    """按真实渲染边界为同一行的分箱面板保留最小水平间距。"""
    panel_axes = [axis for axis in axes if axis.get_visible()]
    panel_rows = []
    for axis in panel_axes:
        for row in panel_rows:
            if np.isclose(axis.get_position().y0, row[0].get_position().y0):
                row.append(axis)
                break
        else:
            panel_rows.append([axis])
    for row in panel_rows:
        row.sort(key=lambda axis: axis.get_position().x0)

    if not any(len(row) > 1 for row in panel_rows):
        return

    min_gap_pixels = float(min_gap_points) * fig.dpi / 72.0
    for _ in range(max_iterations):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        maximum_deficit = 0.0

        def panel_horizontal_bounds(owner):
            x_bounds = []
            owner_position = owner.get_position().bounds
            for panel_axis in fig.axes:
                if not panel_axis.get_visible():
                    continue
                if not np.allclose(panel_axis.get_position().bounds, owner_position, atol=1e-8):
                    continue
                axes_bbox = panel_axis.get_window_extent(renderer)
                x_bounds.extend([axes_bbox.x0, axes_bbox.x1])
                for component in (panel_axis.xaxis, panel_axis.yaxis):
                    bbox = component.get_tightbbox(renderer)
                    if bbox is not None and np.isfinite(bbox.x0) and np.isfinite(bbox.x1):
                        x_bounds.extend([bbox.x0, bbox.x1])
            return min(x_bounds), max(x_bounds)

        for row in panel_rows:
            for left_axis, right_axis in zip(row, row[1:]):
                _, left_right = panel_horizontal_bounds(left_axis)
                right_left, _ = panel_horizontal_bounds(right_axis)
                actual_gap = right_left - left_right
                maximum_deficit = max(maximum_deficit, min_gap_pixels - actual_gap)

        if maximum_deficit <= 0.05:
            return

        average_axis_width = np.mean([axis.get_window_extent(renderer).width for axis in panel_axes])
        if not np.isfinite(average_axis_width) or average_axis_width <= 0:
            return
        fig.subplots_adjust(wspace=fig.subplotpars.wspace + maximum_deficit / average_axis_width)


def _layout_bin_panel_grid(
    fig: plt.Figure,
    axes: List[Any],
    min_gap_points: float = 6.0,
    max_iterations: int = 8,
) -> None:
    """在一次画布迭代中同时收敛多行、多列面板间距。"""
    panel_axes = [axis for axis in axes if axis.get_visible()]
    panel_rows = []
    for axis in sorted(panel_axes, key=lambda item: item.get_position().y0, reverse=True):
        for row in panel_rows:
            if np.isclose(axis.get_position().y0, row[0].get_position().y0):
                row.append(axis)
                break
        else:
            panel_rows.append([axis])
    for row in panel_rows:
        row.sort(key=lambda item: item.get_position().x0)

    if len(panel_rows) < 2 or not any(len(row) > 1 for row in panel_rows):
        return

    min_gap_pixels = float(min_gap_points) * fig.dpi / 72.0
    for _ in range(max_iterations):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        vertical_deficit = 0.0
        horizontal_deficit = 0.0

        for upper_row, lower_row in zip(panel_rows, panel_rows[1:]):
            upper_bottoms = []
            for upper_axis in upper_row:
                upper_bottoms.append(upper_axis.get_window_extent(renderer).y0)
                xaxis_bbox = upper_axis.xaxis.get_tightbbox(renderer)
                if xaxis_bbox is not None and np.isfinite(xaxis_bbox.y0):
                    upper_bottoms.append(xaxis_bbox.y0)

            lower_header_tops = []
            for lower_axis in lower_row:
                lower_header_tops.append(lower_axis.get_window_extent(renderer).y1)
                if lower_axis.title.get_visible() and lower_axis.title.get_text().strip():
                    title_bbox = lower_axis.title.get_window_extent(renderer)
                    if np.isfinite(title_bbox.y1):
                        lower_header_tops.append(title_bbox.y1)
                for artist in [*lower_axis.texts, *lower_axis.artists]:
                    if artist.get_visible() and artist.get_gid() == "bin-metric-summary":
                        summary_bbox = artist.get_window_extent(renderer)
                        if np.isfinite(summary_bbox.y1):
                            lower_header_tops.append(summary_bbox.y1)

            actual_gap = min(upper_bottoms) - max(lower_header_tops)
            vertical_deficit = max(vertical_deficit, min_gap_pixels - actual_gap)

        def panel_horizontal_bounds(owner):
            x_bounds = []
            owner_position = owner.get_position().bounds
            for panel_axis in fig.axes:
                if not panel_axis.get_visible():
                    continue
                if not np.allclose(panel_axis.get_position().bounds, owner_position, atol=1e-8):
                    continue
                axes_bbox = panel_axis.get_window_extent(renderer)
                x_bounds.extend([axes_bbox.x0, axes_bbox.x1])
                for component in (panel_axis.xaxis, panel_axis.yaxis):
                    bbox = component.get_tightbbox(renderer)
                    if bbox is not None and np.isfinite(bbox.x0) and np.isfinite(bbox.x1):
                        x_bounds.extend([bbox.x0, bbox.x1])
            return min(x_bounds), max(x_bounds)

        for row in panel_rows:
            for left_axis, right_axis in zip(row, row[1:]):
                _, left_right = panel_horizontal_bounds(left_axis)
                right_left, _ = panel_horizontal_bounds(right_axis)
                horizontal_deficit = max(horizontal_deficit, min_gap_pixels - (right_left - left_right))

        if vertical_deficit <= 0.05 and horizontal_deficit <= 0.05:
            return

        adjustments = {}
        if vertical_deficit > 0.05:
            average_height = np.mean([axis.get_window_extent(renderer).height for axis in panel_axes])
            if np.isfinite(average_height) and average_height > 0:
                adjustments["hspace"] = fig.subplotpars.hspace + vertical_deficit / average_height
        if horizontal_deficit > 0.05:
            average_width = np.mean([axis.get_window_extent(renderer).width for axis in panel_axes])
            if np.isfinite(average_width) and average_width > 0:
                adjustments["wspace"] = fig.subplotpars.wspace + horizontal_deficit / average_width
        if not adjustments:
            return
        fig.subplots_adjust(**adjustments)


def _validate_plot_max_cols(max_cols: int) -> int:
    """校验组合图每行最大子图数。"""
    if isinstance(max_cols, (bool, np.bool_)) or not isinstance(max_cols, (int, np.integer)) or int(max_cols) < 1:
        raise ValueError("max_cols 必须是正整数")
    return int(max_cols)


def _binning_plot_cost_per_item(method: str, rules: Optional[Dict] = None) -> float:
    """为静态并行规划提供不试跑用户计算的分箱成本估计。"""
    if rules:
        return 12.0
    method_key = str(method).strip().lower()
    if method_key in {"mdlp", "best_ks", "best_iv", "genetic", "or_tools", "cp_sat"}:
        return 250.0
    if method_key in {"tree", "cart", "chi", "monotonic", "smooth", "kernel_density", "best_lift"}:
        return 80.0
    return 12.0


def _feature_bin_stats_worker(task):
    """计算一个有序面板的分箱统计，并把业务异常交回主进程处理。"""
    label, frame, feature, target, options = task
    try:
        stats = _compute_feature_bin_stats(frame, feature, target, **options)
        # 单类回退和常规统计的分箱编码统一为 int64，确保分组汇总与总体索引一致。
        if "分箱" in stats and pd.api.types.is_integer_dtype(stats["分箱"]) and not stats["分箱"].isna().any():
            stats["分箱"] = stats["分箱"].astype(np.int64)
        return label, stats, None
    except Exception as exc:
        return label, pd.DataFrame(), exc


def _prepare_bin_trend_panels(
    data: pd.DataFrame,
    feature: str,
    target: str,
    group: Optional[Union[str, List[str]]] = None,
    date: Optional[str] = None,
    freq: str = "M",
    method: str = "quantile",
    max_n_bins: int = 10,
    min_bin_size: float = 0.02,
    rules: Optional[Dict] = None,
    special_codes: Optional[List] = None,
    shared_bins: Optional[Union[str, bool]] = "max_samples",
    sort_by: Optional[str] = None,
    sort_order: str = "asc",
    max_groups: Optional[int] = None,
    show_overall: bool = True,
    n_jobs=-1,
    parallel_backend=None,
    parallel_config=None,
    **kwargs,
) -> Dict[str, Any]:
    """准备趋势图全部面板的有序统计，过程不创建 Matplotlib 对象。"""
    if group is None:
        dimensions = []
    elif isinstance(group, str):
        dimensions = [group]
    else:
        dimensions = list(group)

    working = data
    if date is not None:
        working = data.copy()
        if not pd.api.types.is_datetime64_any_dtype(working[date]):
            working[date] = pd.to_datetime(working[date])
        working["_date_group"] = date_groups(working[date], freq)
        dimensions.append("_date_group")

    if dimensions:
        if working is data:
            working = data.copy()
        working["_group_key"] = working[dimensions].astype(str).agg("_".join, axis=1)
        partition_data = "_group_key"
    else:
        partition_data = None

    group_order = []
    full_group_order = []
    if partition_data is not None:
        groups = working[partition_data].unique()
        if sort_by is not None and sort_by in working.columns:
            full_group_order = working.groupby(partition_data)[sort_by].first().sort_values(ascending=(sort_order == "asc")).index.tolist()
        else:
            full_group_order = sorted(groups)
        group_order = list(full_group_order)
        if max_groups is not None and len(group_order) > max_groups:
            group_order = group_order[:max_groups]

    effective_rules = rules
    binner_options = dict(kwargs)
    binner_options.update(
        n_jobs=n_jobs,
        parallel_backend=parallel_backend,
        parallel_config=parallel_config,
    )

    # 同一套已拟合的切点用于所有共享面板，包括该期没有坏样本的客群。
    fitted_binner = None
    feature_rules = {feature: rules[feature]} if rules is not None and feature in rules else None
    if full_group_order and (shared_bins or feature_rules):
        from ..binning import OptimalBinning

        reference = working
        if feature_rules is None:
            choice = str(shared_bins).lower()
            if choice == "first":
                reference_group = full_group_order[0]
            elif choice == "last":
                reference_group = full_group_order[-1]
            else:
                reference_group = working.groupby(partition_data).size().idxmax()
            candidate = working.loc[working[partition_data] == reference_group]
            if candidate[target].nunique() > 1:
                reference = candidate
        valid_reference = reference.loc[reference[target].notna()]
        ref_options = dict(binner_options)
        if feature_rules is not None:
            ref_options["user_splits"] = feature_rules
        fitted_binner = OptimalBinning(
            method=method,
            max_n_bins=max_n_bins,
            min_bin_size=min_bin_size,
            special_codes=special_codes,
            verbose=False,
            **ref_options,
        )
        try:
            fitted_binner.fit(valid_reference[[feature]], valid_reference[target])
        except ValueError:
            if reference is working:
                raise
            # 指定参考组的有效样本不足以满足分箱约束时，仍为各组使用一套总体切点。
            from sklearn.base import clone

            overall = working.loc[working[target].notna()]
            fitted_binner = clone(fitted_binner).fit(overall[[feature]], overall[target])
        effective_rules = {feature: fitted_binner.splits_[feature]}

    stats_options = dict(
        method=method,
        max_n_bins=max_n_bins,
        min_bin_size=min_bin_size,
        rules=effective_rules,
        fitted_binner=fitted_binner,
        special_codes=special_codes,
        **binner_options,
    )
    tasks = [
        (
            "Overall",
            working.loc[:, [feature, target]].copy(),
            feature,
            target,
            stats_options,
        )
    ]
    for group_value in group_order:
        group_frame = working.loc[working[partition_data] == group_value, [feature, target]].copy()
        tasks.append((group_value, group_frame, feature, target, stats_options))

    labels = [task[0] for task in tasks]
    data_bytes = int(working.loc[:, [feature, target]].memory_usage(deep=True).sum())
    task_results = parallel_execute(
        _feature_bin_stats_worker,
        tasks,
        n_jobs=n_jobs,
        parallel_backend=parallel_backend,
        parallel_config=parallel_config,
        task_labels=labels,
        default_backend="loky",
        has_parallel_children=True,
        preserve_exceptions=True,
        workload=ParallelWorkload(
            task_count=len(tasks),
            rows=len(working),
            columns=2 if group_order else 1,
            data_bytes=data_bytes,
            cost_per_item=_binning_plot_cost_per_item(method, effective_rules),
            capability="process_safe",
            has_parallel_children=True,
            operation="分箱趋势面板统计",
        ),
    )

    overall_label, overall_stats, overall_error = task_results[0]
    if overall_error is not None:
        raise overall_error
    if overall_stats.empty:
        raise ValueError(f"无法计算特征 '{feature}' 的分箱统计")

    panel_stats = [(overall_label, overall_stats.copy())] if show_overall else []
    for group_label, stats, error in task_results[1:]:
        if error is not None:
            warnings.warn(f"分组 {group_label!r} 分箱计算失败: {error}")
            continue
        if not stats.empty:
            panel_stats.append((group_label, stats.copy()))

    if not panel_stats:
        raise ValueError("没有可用的分箱统计数据")
    return {
        "feature": feature,
        "overall_stats": overall_stats,
        "panel_stats": panel_stats,
    }


def _render_bin_trend_panels(
    feature: str,
    panel_stats: List,
    *,
    figsize: Optional[tuple] = None,
    colors: Optional[List[str]] = None,
    title: Optional[str] = None,
    show_stats: bool = True,
    orientation: str = "vertical",
    dpi: int = 150,
    save: Optional[str] = None,
    anchor: Optional[float] = None,
    max_cols: int = 3,
) -> plt.Figure:
    """在主进程按传入顺序渲染已经准备好的趋势面板。"""
    if colors is None:
        colors = DEFAULT_COLORS
    max_cols = _validate_plot_max_cols(max_cols)
    orientation_key = orientation.lower()
    is_horizontal = orientation_key in ["horizontal", "h", "横向"]

    n_panels = len(panel_stats)
    if is_horizontal:
        n_cols = 1
        n_rows = n_panels
    else:
        n_cols = min(max_cols, n_panels)
        n_rows = int(np.ceil(n_panels / n_cols))

    if is_horizontal:
        default_figsize = (10.5, max(4.8 * n_rows, 5.2))
    else:
        default_figsize = (max(5.2 * n_cols, 10.5), max(5.4 * n_rows, 5.2))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=default_figsize if figsize is None else figsize, squeeze=False)
    axes_flat = axes.flatten()
    if title is None:
        title = f"{feature} - Risk Trend Analysis"
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)

    summary_cols = ["指标IV值", "分档KS值", "LIFT值"]
    panel_max_len = 22 if is_horizontal else 18
    for idx, (group_name, group_df) in enumerate(panel_stats):
        ax = axes_flat[idx]
        group_total = group_df["样本总数"].sum()
        group_bad = group_df["坏样本数"].sum()
        group_bad_rate = group_bad / group_total if group_total > 0 else 0.0
        panel_title = f"{group_name}\n({int(group_bad)}/{int(group_total)}, {group_bad_rate:.1%})"
        panel_df = group_df.copy()
        if not show_stats:
            panel_df = panel_df.drop(columns=summary_cols, errors="ignore")
        try:
            bin_plot(
                data=panel_df,
                ax=ax,
                title=panel_title,
                colors=colors,
                orientation="horizontal" if is_horizontal else "vertical",
                max_len=panel_max_len,
                show_overall_bad_rate=True,
                show_metric_summary=show_stats,
                metric_summary_layout="full_width_center",
            )
        except Exception as exc:
            ax.text(0.5, 0.5, f"Error: {exc}", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(panel_title)

    for idx in range(n_panels, len(axes_flat)):
        axes_flat[idx].axis("off")

    legend_anchor = 0.94 if anchor is None else anchor
    legend = _create_bin_plot_figure_legend(fig, colors, anchor=legend_anchor)
    fig.subplots_adjust(
        top=0.84 if n_rows > 1 else 0.80,
        bottom=0.08,
        left=0.08 if is_horizontal else 0.06,
        right=0.98 if is_horizontal else 0.94,
        hspace=0.62 if n_rows > 1 else 0.42,
        wspace=0.0 if n_cols > 1 else 0.28,
    )
    panel_axes = list(axes_flat[:n_panels])
    if n_rows > 1 and n_cols > 1:
        _layout_bin_panel_grid(fig, panel_axes)
    elif n_rows > 1:
        _layout_bin_panel_rows(fig, panel_axes)
    elif n_cols > 1:
        _layout_bin_panel_columns(fig, panel_axes)
    if figsize is None and show_stats:
        # 列间距确定后，按实际字体补足默认画布宽度，保留单行、指标精度和轴标题字号。
        renderer = fig.canvas.get_renderer()
        width_scale = 1.0
        for axis in panel_axes:
            width = axis.get_window_extent(renderer).width
            for summary in axis.artists:
                if isinstance(summary, _FullWidthBinMetricSummary) and width > 0:
                    width_scale = max(width_scale, summary._update_child_width(renderer) / width)
        if width_scale > 1.0:
            fig.set_figwidth(fig.get_figwidth() * width_scale)
    if anchor is None:
        _layout_top_center_legend(fig, legend, title=fig._suptitle, axes=panel_axes)
    if save:
        save_figure(fig, save, dpi=dpi)
    return fig


@binning_options
@analysis_inputs("data", roles=("date", "group"), multi_group=True)
def bin_trend_plot(
    data: pd.DataFrame,
    feature: str,
    target: str,
    group: Optional[Union[str, List[str]]] = None,
    date: Optional[str] = None,
    freq: str = "M",
    method: str = "quantile",
    max_n_bins: int = 10,
    min_bin_size: float = 0.02,
    rules: Optional[Dict] = None,
    special_codes: Optional[List] = None,
    shared_bins: Optional[Union[str, bool]] = "max_samples",
    sort_by: Optional[str] = None,
    sort_order: str = "asc",
    max_groups: Optional[int] = None,
    figsize: Optional[tuple] = None,
    colors: Optional[List[str]] = None,
    title: Optional[str] = None,
    show_overall: bool = True,
    show_stats: bool = True,
    orientation: str = "vertical",
    dpi: int = 150,
    save: Optional[str] = None,
    anchor: Optional[float] = None,
    max_cols: int = 3,
    n_jobs=-1,
    parallel_backend=None,
    parallel_config=None,
    bin_params=None,
    **kwargs,
) -> plt.Figure:
    """绘制特征分箱风险趋势图.

    该图表集成了特征在不同维度下的样本分布、坏率走势、统计指标等信息。
    支持按时间维度（自动聚合）或指定维度列进行分组展示。

    :param data: 输入数据
    :type data: pd.DataFrame
    :param feature: 特征列名
    :type feature: str
    :param target: 目标变量列名（0/1）
    :type target: str
    :param group: 默认值为 ``None`` 。维度列名（单维或多维），用于分组展示
    :type group: Optional[Union[str, List[str]]]
    :param date: 默认值为 ``None`` 。日期列名，如提供则按日期分组
    :type date: Optional[str]
    :param freq: 日期聚合频率，'D'/'W'/'M'/'Q'，默认'M'
    :type freq: str
    :param method: 分箱方法，取值与 OptimalBinning.VALID_METHODS 一致（共17种），
        如 'quantile'/'uniform'/'cart' 等，默认 'quantile'

    :type method: str
    :param max_n_bins: 最大分箱数，默认10
    :type max_n_bins: int
    :param min_bin_size: 最小箱占比，默认0.02
    :type min_bin_size: float
    :param rules: 默认值为 ``None`` 。预定义分箱规则 {特征名: 分箱边界列表}
    :type rules: Optional[Dict]
    :param special_codes: 默认值为 ``None`` 。特殊值列表
    :type special_codes: Optional[List]
    :param shared_bins: 各分组是否共享同一切分点，默认 'max_samples'。参考组只有一类标签或无法满足分箱约束时，用总体样本拟合共享切点。

        - 'first': 使用第一个分组（最早时间/第一个维度值）的切分点

        - 'last': 使用最后一个分组（最近时间/最后一个维度值）的切分点

        - 'max_samples': 使用样本量最多的分组的切分点（默认）

        - False 或 None: 每个分组独立计算切分点

    :type shared_bins: Optional[Union[str, bool]]
    :param sort_by: 排序列名，None表示不排序，默认按维度值排序
    :type sort_by: Optional[str]
    :param sort_order: 默认值为 ``'asc'`` 。排序方向，'asc'/'desc'
    :type sort_order: str
    :param max_groups: 默认值为 ``None`` 。最大展示分组数，None表示全部展示
    :type max_groups: Optional[int]
    :param figsize: 图像尺寸。默认根据面板数量、坐标轴装饰和单行指标摘要的实际宽度计算。
    :type figsize: Optional[tuple]
    :param colors: 默认值为 ``None`` 。配色方案
    :type colors: Optional[List[str]]
    :param title: 默认值为 ``None`` 。图表标题
    :type title: Optional[str]
    :param show_overall: 默认值为 ``True`` 。是否显示整体样本面板
    :type show_overall: bool
    :param show_stats: 默认值为 ``True`` 。是否显示统计指标
    :type show_stats: bool
    :param orientation: 图表方向，'vertical'（纵向，默认）或 'horizontal'
    :type orientation: str
    :param dpi: 默认值为 ``150`` 。图像分辨率
    :type dpi: int
    :param save: 默认值为 ``None`` 。保存路径
    :type save: Optional[str]
    :param anchor: 图例位置；默认根据实际图高自适应，显式传入时以用户值为准
    :type anchor: Optional[float]
    :param max_cols: 纵向布局每行最大子图数，默认 3；横向布局保持单列
    :type max_cols: int
    :param n_jobs: 并行总预算，默认 ``-1`` 自动按物理核与工作量调度； ``1`` 或 ``None`` 为串行，
        正整数为 worker 上限， ``0 < n_jobs < 1`` 为物理核比例（向上取整）。
        不接受布尔值、 ``0`` 或小于 ``-1`` 的值；嵌套任务共享总预算。

    :param parallel_backend: joblib 后端名称，默认 ``None`` 由模块选择；常用 ``"threading"`` 、
        ``"loky"`` 、 ``"multiprocessing"`` ，也可使用已注册后端。
        显式后端必须与 ``parallel_config`` 中的共享内存要求兼容。

    :param parallel_config: 默认值为 ``None`` 。并行配置字典或 ``None`` 。支持 ``adaptive`` 、 ``prefer`` 、 ``require`` 、
        ``batch_size`` 、 ``pre_dispatch`` 、 ``max_nbytes`` 、 ``mmap_mode`` 、
        ``temp_folder`` 、 ``timeout`` 、 ``verbose`` 、 ``inner_max_num_threads`` 、
        ``backend_kwargs`` ；并行数和后端应分别通过对应公共参数传入。

    :param kwargs: 其他参数
    :return: matplotlib Figure

    **参考样例**

    >>> # 按月份查看特征趋势
    >>> fig = bin_trend_plot(
    ...     df, feature='age', target='bad', date='apply_date'
    ... )

    >>> # 按客群维度查看
    >>> fig = bin_trend_plot(
    ...     df, feature='score', target='bad', group='customer_type'
    ... )

    >>> # 多维度交叉
    >>> fig = bin_trend_plot(
    ...     df, feature='income', target='bad',
    ...     group=['region', 'channel']
    ... )

    >>> # 自定义分箱规则
    >>> fig = bin_trend_plot(
    ...     df, feature='score', target='bad',
    ...     rules={'score': [300, 500, 600, 700, 800]}
    ... )

    >>> # 各分组使用第一个分组的切分点
    >>> fig = bin_trend_plot(
    ...     df, feature='score', target='bad', date='apply_date',
    ...     shared_bins='first'
    ... )
    """
    prepared = _prepare_bin_trend_panels(
        data,
        feature,
        target,
        group=group,
        date=date,
        freq=freq,
        method=method,
        max_n_bins=max_n_bins,
        min_bin_size=min_bin_size,
        rules=rules,
        special_codes=special_codes,
        shared_bins=shared_bins,
        sort_by=sort_by,
        sort_order=sort_order,
        max_groups=max_groups,
        show_overall=show_overall,
        n_jobs=n_jobs,
        parallel_backend=parallel_backend,
        parallel_config=parallel_config,
        **kwargs,
    )
    return _render_bin_trend_panels(
        feature,
        prepared["panel_stats"],
        figsize=figsize,
        colors=colors,
        title=title,
        show_stats=show_stats,
        orientation=orientation,
        dpi=dpi,
        save=save,
        anchor=anchor,
        max_cols=max_cols,
    )


def _prepare_bin_trend_feature_worker(task):
    """准备一个批量特征的趋势面板，不在 worker 中创建 Figure。"""
    feature, frame, target, options = task
    try:
        return feature, _prepare_bin_trend_panels(frame, feature, target, **options), None
    except Exception as exc:
        return feature, None, exc


@analysis_inputs("data", roles=("date", "group"), multi_group=True)
def batch_bin_trend_plot(
    data: pd.DataFrame,
    features: List[str],
    target: str,
    group: Optional[Union[str, List[str]]] = None,
    date: Optional[str] = None,
    freq: str = "M",
    sort_by: str = "iv",
    max_features: int = 10,
    figsize_per_feature: Optional[tuple] = None,
    save_dir: Optional[str] = None,
    max_cols: int = 3,
    n_jobs=-1,
    parallel_backend=None,
    parallel_config=None,
    **kwargs,
) -> Dict[str, plt.Figure]:
    """批量绘制多个特征的风险趋势图.

    :param data: 输入数据
    :type data: pd.DataFrame
    :param features: 特征列表
    :type features: List[str]
    :param target: 目标变量列名
    :type target: str
    :param group: 默认值为 ``None`` 。维度列名
    :type group: Optional[Union[str, List[str]]]
    :param date: 默认值为 ``None`` 。日期列名
    :type date: Optional[str]
    :param freq: 日期聚合频率， ``'D'`` 日 / ``'W'`` 周 / ``'M'`` 月 / ``'Q'`` 季度，默认 ``'M'``
    :type freq: str
    :param sort_by: 特征排序指标， ``'iv'`` （默认）/ ``'ks'`` / ``'auc'`` ，决定绘图先后顺序
    :type sort_by: str
    :param max_features: 最大绘制特征数，默认 10
    :type max_features: int
    :param figsize_per_feature: 每个特征的图尺寸。默认由 bin_trend_plot 按面板方向、数量和实际文字宽度计算。

    :type figsize_per_feature: Optional[tuple]
    :param save_dir: 默认值为 ``None`` 。保存目录，提供时各特征图按特征名保存为图片
    :type save_dir: Optional[str]
    :param max_cols: 每个特征趋势图每行最大子图数，默认 3
    :type max_cols: int
    :param n_jobs: 并行总预算，默认 ``-1`` 自动按物理核与工作量调度； ``1`` 或 ``None`` 为串行，
        正整数为 worker 上限， ``0 < n_jobs < 1`` 为物理核比例（向上取整）。
        不接受布尔值、 ``0`` 或小于 ``-1`` 的值；嵌套任务共享总预算。

    :param parallel_backend: joblib 后端名称，默认 ``None`` 由模块选择；常用 ``"threading"`` 、
        ``"loky"`` 、 ``"multiprocessing"`` ，也可使用已注册后端。
        显式后端必须与 ``parallel_config`` 中的共享内存要求兼容。

    :param parallel_config: 默认值为 ``None`` 。并行配置字典或 ``None`` 。支持 ``adaptive`` 、 ``prefer`` 、 ``require`` 、
        ``batch_size`` 、 ``pre_dispatch`` 、 ``max_nbytes`` 、 ``mmap_mode`` 、
        ``temp_folder`` 、 ``timeout`` 、 ``verbose`` 、 ``inner_max_num_threads`` 、
        ``backend_kwargs`` ；并行数和后端应分别通过对应公共参数传入。

    :param kwargs: 其他参数传递给 bin_trend_plot
    :return: 特征名到 ``Figure`` 的字典

    **参考样例**

    >>> from hscredit.core.viz import batch_bin_trend_plot
    >>> figs = batch_bin_trend_plot(
    ...     df, features=['score', 'age', 'income'], target='target',
    ...     date='放款时间', freq='M', sort_by='iv', max_features=5,
    ... )
    >>> figs['score']   # 取单个特征的图
    """
    max_cols = _validate_plot_max_cols(max_cols)
    options = dict(kwargs)
    method = options.pop("method", "quantile")
    max_n_bins = options.pop("max_n_bins", 10)
    min_bin_size = options.pop("min_bin_size", 0.02)
    rules = options.pop("rules", None)
    special_codes = options.pop("special_codes", None)
    shared_bins = options.pop("shared_bins", "max_samples")
    sort_order = options.pop("sort_order", "asc")
    max_groups = options.pop("max_groups", None)
    show_overall = options.pop("show_overall", True)

    colors = options.pop("colors", None)
    title = options.pop("title", None)
    show_stats = options.pop("show_stats", True)
    orientation = options.pop("orientation", "vertical")
    dpi = options.pop("dpi", 150)
    anchor = options.pop("anchor", None)
    explicit_save = options.pop("save", None)

    if isinstance(group, str):
        dimension_names = [group]
    else:
        dimension_names = list(group or [])
    shared_columns = list(dict.fromkeys([target, *dimension_names, *([date] if date else [])]))

    prepare_options = dict(
        group=group,
        date=date,
        freq=freq,
        method=method,
        max_n_bins=max_n_bins,
        min_bin_size=min_bin_size,
        rules=rules,
        special_codes=special_codes,
        shared_bins=shared_bins,
        sort_by=None,
        sort_order=sort_order,
        max_groups=max_groups,
        show_overall=show_overall,
        n_jobs=n_jobs,
        parallel_backend=parallel_backend,
        parallel_config=parallel_config,
        **options,
    )
    tasks = []
    for feature in features:
        columns = list(dict.fromkeys([feature, *shared_columns]))
        tasks.append((feature, data.loc[:, columns].copy(), target, prepare_options))

    required_columns = list(dict.fromkeys([*features, *shared_columns]))
    data_bytes = int(data.loc[:, required_columns].memory_usage(deep=True).sum()) if required_columns else 0
    prepared_results = parallel_execute(
        _prepare_bin_trend_feature_worker,
        tasks,
        n_jobs=n_jobs,
        parallel_backend=parallel_backend,
        parallel_config=parallel_config,
        task_labels=list(features),
        default_backend="loky",
        has_parallel_children=True,
        preserve_exceptions=True,
        workload=ParallelWorkload(
            task_count=len(tasks),
            rows=len(data),
            columns=max(1, 2 * len(tasks)),
            data_bytes=data_bytes,
            cost_per_item=_binning_plot_cost_per_item(method, rules),
            capability="process_safe",
            has_parallel_children=True,
            operation="批量分箱趋势统计",
        ),
    )

    scored = []
    for input_order, (feature, prepared, error) in enumerate(prepared_results):
        if error is not None:
            warnings.warn(f"绘制特征 {feature} 失败: {error}")
            continue
        overall = prepared["overall_stats"]
        iv_value = float(overall["iv_bin"].sum())
        ks_value = float(overall["ks_bin"].max())
        score_value = iv_value if sort_by == "iv" else ks_value
        if not np.isfinite(score_value):
            score_value = float("-inf")
        scored.append((feature, prepared, score_value, input_order))

    # 并行完成顺序不影响展示；同分时继续遵循调用方 features 的输入顺序。
    scored.sort(key=lambda item: (-item[2], item[3]))
    selected = scored[:max_features]
    results = {}
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    for index, (feature, prepared, _, _) in enumerate(selected):
        logger.info("[%s/%s] 正在绘制 %s", index + 1, len(selected), feature)
        save_path = os.path.join(save_dir, f"{feature}_trend.png") if save_dir else explicit_save
        figure = _render_bin_trend_panels(
            feature,
            prepared["panel_stats"],
            figsize=figsize_per_feature,
            colors=colors,
            title=title,
            show_stats=show_stats,
            orientation=orientation,
            dpi=dpi,
            save=save_path,
            anchor=anchor,
            max_cols=max_cols,
        )
        results[feature] = figure
    return results


# ==================== 多逾期天数分箱图 ====================


def _is_multiindex_bin_table(df: pd.DataFrame) -> bool:
    """检查是否为多级表头的分箱表（来自 feature_bin_stats）."""
    return isinstance(df.columns, pd.MultiIndex)


def _extract_target_names_from_bin_table(bin_table: pd.DataFrame) -> List[str]:
    """从多级表头分箱表中提取目标名称列表."""
    # 获取第一级列名（排除 '分箱详情'）
    level_0_names = bin_table.columns.get_level_values(0).unique()
    target_names = [name for name in level_0_names if name != "分箱详情"]
    return target_names


def _get_stats_for_target(bin_table: pd.DataFrame, target_name: str) -> pd.DataFrame:
    """从多级表头分箱表中提取指定目标的统计信息.

    :param bin_table: 多级表头分箱表
    :param target_name: 目标名称
    :return: 单目标的分箱统计表（标准格式）
    """
    # 获取分箱详情列和目标列
    common_cols = []
    target_cols = []

    for col_tuple in bin_table.columns:
        if col_tuple[0] == "分箱详情":
            common_cols.append(col_tuple[1])
        elif col_tuple[0] == target_name:
            target_cols.append(col_tuple[1])

    # 构建标准格式的分箱表
    stats_df = pd.DataFrame()

    # 添加公共列（重命名以匹配标准格式）
    col_mapping = {
        "分箱标签": "分箱",
        "样本总数": "样本总数",
        "样本占比": "样本占比",
        "指标名称": "特征",
        "指标含义": "描述",
    }

    for orig_col, std_col in col_mapping.items():
        if orig_col in common_cols:
            stats_df[std_col] = bin_table[("分箱详情", orig_col)].values

    # 添加目标列（重命名以匹配标准格式）
    target_col_mapping = {
        # 剔灰后的多目标表不会把样本总数/占比放在“分箱详情”
        # 公共层级；此时它们仍属于当前目标，必须一并提取，
        # 否则 bin_plot 会误判为原始数据而要求 target 参数。
        "样本总数": "样本总数",
        "样本占比": "样本占比",
        "好样本数": "好样本数",
        "坏样本数": "坏样本数",
        "坏样本率": "坏样本率",
        "累计好样本占比": "累计好样本占比",
        "累计坏样本占比": "累计坏样本占比",
        "Lift": "LIFT值",
        "WOE值": "WOE值",
        "IV值": "指标IV值",
    }

    for orig_col, std_col in target_col_mapping.items():
        if orig_col in target_cols and std_col not in stats_df.columns:
            stats_df[std_col] = bin_table[(target_name, orig_col)].values

    # 计算 KS 值（如果坏样本率和累计占比存在）
    if "累计坏样本占比" in stats_df.columns and "累计好样本占比" in stats_df.columns:
        stats_df["分档KS值"] = (stats_df["累计坏样本占比"] - stats_df["累计好样本占比"]).abs()

    return stats_df


def _overdue_bin_stats_worker(task):
    """计算一个逾期定义的分箱统计，不在 worker 中创建 Figure。"""
    label, frame, target_values, feature, options = task
    try:
        stats = _compute_bin_stats_from_raw_data(
            data=frame,
            target=target_values,
            feature=feature,
            **options,
        )
        return label, stats, None
    except Exception as exc:
        return label, pd.DataFrame(), exc


@binning_options
def bin_overdues_plot(
    data: Optional[pd.DataFrame] = None,
    feature: Optional[str] = None,
    overdue: Optional[List[str]] = None,
    dpds: Optional[List[int]] = None,
    bin_table: Optional[pd.DataFrame] = None,
    method: str = "quantile",
    max_n_bins: int = 10,
    min_bin_size: float = 0.02,
    rules: Optional[Dict] = None,
    shared_bins: Optional[Union[str, bool]] = "max_samples",
    figsize: Optional[tuple] = None,
    colors: Optional[List[str]] = None,
    title: Optional[str] = None,
    show_stats: bool = True,
    max_cols: int = 3,
    save: Optional[str] = None,
    n_jobs=-1,
    parallel_backend=None,
    parallel_config=None,
    del_grey: bool = False,
    *,
    target: Optional[TargetInput] = None,
    overdue_operator: str = ">=",
    dpi: int = 240,
    bin_params=None,
    handle_missing_target="drop",
    **kwargs,
) -> plt.Figure:
    """绘制多个逾期天数的分箱图（横向展示）.

    支持两种输入方式：

    1. 原始数据 + overdue + dpds：根据原始数据计算分箱并绘图

    2. 分箱表（来自 feature_bin_stats）：读取多级表头，或按长表的逾期标签列分别绘图。

    :param dpi: 默认值为 ``240`` 。保存图片的分辨率（每英寸点数）；仅在保存图片时影响输出文件的像素尺寸
    :type dpi: int

    :param data: 默认值为 ``None`` 。输入数据（原始数据模式）或分箱表（当传入 bin_table 时忽略）
    :type data: Optional[pd.DataFrame]
    :param feature: 默认值为 ``None`` 。特征列名（原始数据模式需要）
    :type feature: Optional[str]
    :param target: 默认值为 ``None`` 。支持列名、一维 Series/ndarray/list、callable，
        或 ``{标签名: 标签数据或 callable}``；与 ``overdue+dpds`` 互斥。
        callable 接收当前完整 DataFrame；Series 按索引对齐，数组和列表按行位置对应。
    :param overdue: 默认值为 ``None`` 。逾期天数字段名或字段名序列；与 ``dpds`` 必须同时传入，
        与 ``target`` 互斥，标签方向由 ``overdue_operator`` 控制。
    :type overdue: Optional[List[str]]
    :param dpds: 默认值为 ``None`` 。逾期阈值标量或非空序列，支持整数或小数；
        必须与 ``overdue`` 同时传入。字段与阈值一一对应，二者长度必须一致。
    :type dpds: Optional[List[int]]
    :param bin_table: 默认值为 ``None`` 。feature_bin_stats 返回的宽表或长表。
        长表按逾期标签拆分子图；多特征长表需用 feature 指定要绘制的字段。

    :type bin_table: Optional[pd.DataFrame]
    :param method: 分箱方法，默认 'quantile'
    :type method: str
    :param max_n_bins: 最大分箱数，默认10
    :type max_n_bins: int
    :param min_bin_size: 最小箱占比，默认0.02
    :type min_bin_size: float
    :param rules: 默认值为 ``None`` 。预定义分箱规则 {特征名: 分箱边界列表}
    :type rules: Optional[Dict]
    :param shared_bins: 各逾期目标是否共享同一切分点，默认 'max_samples'

        - 'first': 使用第一个逾期定义的切分点

        - 'last': 使用最后一个逾期定义的切分点

        - 'max_samples': 使用有效样本量最多的逾期定义的切分点（默认）

        - False 或 None: 每个逾期定义独立计算切分点

    :type shared_bins: Optional[Union[str, bool]]
    :param figsize: 默认值为 ``None`` 。图像尺寸，None时自动计算
    :type figsize: Optional[tuple]
    :param colors: 默认值为 ``None`` 。配色方案
    :type colors: Optional[List[str]]
    :param title: 默认值为 ``None`` 。图表总标题
    :type title: Optional[str]
    :param show_stats: 默认值为 ``True`` 。是否显示统计指标
    :type show_stats: bool
    :param max_cols: 默认值为 ``3`` 。每行最多显示几个子图
    :type max_cols: int
    :param save: 默认值为 ``None`` 。保存路径
    :type save: Optional[str]
    :param n_jobs: 并行总预算，默认 ``-1`` 自动按物理核与工作量调度； ``1`` 或 ``None`` 为串行，
        正整数为 worker 上限， ``0 < n_jobs < 1`` 为物理核比例（向上取整）。
        不接受布尔值、 ``0`` 或小于 ``-1`` 的值；嵌套任务共享总预算。

    :param parallel_backend: joblib 后端名称，默认 ``None`` 由模块选择；常用 ``"threading"`` 、
        ``"loky"`` 、 ``"multiprocessing"`` ，也可使用已注册后端。
        显式后端必须与 ``parallel_config`` 中的共享内存要求兼容。

    :param parallel_config: 默认值为 ``None`` 。并行配置字典或 ``None`` 。支持 ``adaptive`` 、 ``prefer`` 、 ``require`` 、
        ``batch_size`` 、 ``pre_dispatch`` 、 ``max_nbytes`` 、 ``mmap_mode`` 、
        ``temp_folder`` 、 ``timeout`` 、 ``verbose`` 、 ``inner_max_num_threads`` 、
        ``backend_kwargs`` ；并行数和后端应分别通过对应公共参数传入。

    :param kwargs: 其他参数
    :return: matplotlib Figure

    **参考样例**

    >>> # 方式1：使用原始数据
    >>> fig = bin_overdues_plot(
    ...     df,
    ...     feature='score',
    ...     overdue=['dpd7', 'dpd15', 'dpd30'],
    ...     dpds=[1, 1, 1],
    ...     max_n_bins=5
    ... )

    >>> # 方式2：使用 feature_bin_stats 生成的分箱表
    >>> from hscredit.report.feature_analyzer import feature_bin_stats
    >>> bin_table = feature_bin_stats(
    ...     df,
    ...     feature='score',
    ...     overdue=['MOB1', 'MOB3'],
    ...     dpds=[0, 7]
    ... )
    >>> fig = bin_overdues_plot(bin_table=bin_table)

    :param del_grey: 是否逐标签剔除灰客户。``target`` 模式剔除非 0/1 的非缺失值；缺失由 handle_missing_target 独立处理；
        逾期模式下 ``>`` 剔除 ``(0, DPD]``，``>=`` 剔除 ``(0, DPD)``，
        ``<``、``<=`` 不设置灰区。各标签独立计算有效样本分母。
        默认 False；显式标签中非 0/1 值按 0 计算，逾期标签按比较结果计算。
    :param overdue_operator: 逾期标签比较符，支持 ``>`` 、 ``>=`` 、 ``<`` 、 ``<=`` ，默认 ``>=`` 。
        满足比较条件记为坏样本(1)，否则为好样本(0)。
        ``del_grey=True`` 时， ``>`` 剔除 ``(0, dpd]`` ， ``>=`` 剔除 ``(0, dpd)`` ；
        ``<`` 和 ``<=`` 暂无灰客户，保留参数但不剔除样本。

    :type overdue_operator: str

    :param handle_missing_target: 缺失标签策略，默认 drop 剔除；positive 归为正样本，negative 归为负样本，raise 报错。与 del_grey 独立。
    """
    reject_legacy_target_keywords(kwargs)
    validate_overdue_operator(overdue_operator)
    if colors is None:
        colors = DEFAULT_COLORS
    max_cols = _validate_plot_max_cols(max_cols)

    # 检查是否为分箱表模式
    if bin_table is not None:
        long_table = not _is_multiindex_bin_table(bin_table)
        if long_table:
            if not {"逾期标签", "分箱标签", "样本总数", "坏样本率"}.issubset(bin_table.columns):
                raise ValueError("bin_table 必须是多级表头的分箱表或含逾期标签的长格式分箱表（来自 feature_bin_stats）")
            bin_table = _exclude_total_bin_rows(bin_table)
            if "指标名称" in bin_table:
                if feature is not None:
                    bin_table = bin_table.loc[bin_table["指标名称"] == feature]
                elif bin_table["指标名称"].nunique() > 1:
                    raise ValueError("多特征长格式分箱表需要用 feature 选择一个字段")
            target_names = bin_table["逾期标签"].drop_duplicates().tolist()
        else:
            target_names = _extract_target_names_from_bin_table(bin_table)

        if len(target_names) == 0:
            raise ValueError("分箱表中没有找到目标列（除了 '分箱详情'）")

        # 从分箱详情中提取特征名（使用第一个分箱行）
        if long_table and "指标名称" in bin_table:
            feature = bin_table["指标名称"].iloc[0]
        elif ("分箱详情", "指标名称") in bin_table.columns:
            feature = bin_table[("分箱详情", "指标名称")].iloc[0]
        else:
            feature = "Feature"

        n_plots = len(target_names)

        # 计算行列数
        n_cols = min(max_cols, n_plots)
        n_rows = (n_plots + n_cols - 1) // n_cols

        # 自动计算图像尺寸
        if figsize is None:
            figsize = (5.2 * n_cols, 4 * n_rows)

        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)

        # 统一为一维 Axes 列表；单图时 axes 本身就是 Axes，不能再次包成 ndarray。
        axes = np.asarray(axes, dtype=object).reshape(-1).tolist()

        # 绘制每个目标的分箱图
        for idx, target_name in enumerate(target_names):
            ax = axes[idx]

            try:
                # 提取该目标的统计信息
                stats_df = bin_table.loc[bin_table["逾期标签"] == target_name] if long_table else _get_stats_for_target(bin_table, target_name)

                if stats_df.empty:
                    ax.text(0.5, 0.5, "No Data", ha="center", va="center", transform=ax.transAxes)
                    ax.set_title(target_name)
                    continue

                # 格式化分箱标签
                if "分箱" in stats_df.columns:
                    stats_df["分箱"] = stats_df["分箱"].apply(lambda x: format_bin_label(x, 35))

                # 使用 bin_plot 绘制单个子图
                bin_plot(
                    data=stats_df,
                    ax=ax,
                    title=target_name,
                    colors=colors,
                    orientation="vertical",
                    show_metric_summary=show_stats,
                    metric_summary_layout="full_width_center",
                )

            except Exception as e:
                ax.text(0.5, 0.5, f"Error: {str(e)}", ha="center", va="center", transform=ax.transAxes)
                ax.set_title(target_name)

        # 隐藏多余的子图
        for idx in range(n_plots, len(axes)):
            axes[idx].axis("off")

        # 设置总标题
        if title is None:
            title = f"{feature} - Multi DPD Binning Analysis"
        fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)

        fig.tight_layout(rect=(0, 0, 1, 0.92))
        legend = _create_bin_plot_figure_legend(fig, colors)
        _layout_top_center_legend(fig, legend, title=fig._suptitle, axes=list(axes[:n_plots]))

        if save:
            save_figure(fig, save, dpi=dpi)

        return fig

    # 原始数据模式
    if feature is None:
        raise ValueError("原始数据模式需要提供 feature 参数")
    data, targets = bind_targets(
        data,
        target,
        overdue,
        dpds,
        del_grey,
        overdue_operator,
        paired=True,
        handle_missing_target=handle_missing_target,
    )
    n_plots = len(targets)

    # 计算行列数
    n_cols = min(max_cols, n_plots)
    n_rows = (n_plots + n_cols - 1) // n_cols

    # 自动计算图像尺寸
    if figsize is None:
        figsize = (5.2 * n_cols, 4 * n_rows)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)

    # 统一为一维 Axes 列表；单图时 axes 本身就是 Axes，不能再次包成 ndarray。
    axes = np.asarray(axes, dtype=object).reshape(-1).tolist()

    binner_options = dict(kwargs)
    binner_options.update(
        n_jobs=n_jobs,
        parallel_backend=parallel_backend,
        parallel_config=parallel_config,
    )

    # 计算全局分箱规则
    if rules is None or feature not in rules:
        global_rules = None
        if shared_bins:
            from ..binning import OptimalBinning

            _shared = str(shared_bins).lower()
            if _shared == "first":
                ref_idx = 0
            elif _shared == "last":
                ref_idx = len(targets) - 1
            else:  # 'max_samples' 或其他真值
                valid_counts = []
                for y_tmp in targets.y_map(data).values():
                    valid_counts.append((~(pd.isna(data[feature]) | pd.isna(y_tmp))).sum())
                ref_idx = int(np.argmax(valid_counts))

            y = data[targets.columns[ref_idx]]
            valid_mask = ~pd.isna(y)
            X_valid = data.loc[valid_mask, feature]
            y_valid = y[valid_mask]

            binner = OptimalBinning(
                method=method,
                max_n_bins=max_n_bins,
                min_bin_size=min_bin_size,
                verbose=False,
                **binner_options,
            )
            binner.fit(X_valid.to_frame(), y_valid)

            bin_edges = binner.splits_.get(feature, [])
            global_rules = {feature: list(bin_edges)} if len(bin_edges) > 0 else None
    else:
        global_rules = rules

    stats_options = dict(
        method=method,
        max_n_bins=max_n_bins,
        min_bin_size=min_bin_size,
        rules=global_rules.get(feature, None) if global_rules else None,
        **binner_options,
    )
    tasks = []
    labels = []
    for name, definition in zip(targets.names(), targets.labels):
        label = f"{definition.overdue} ({targets.operator} {definition.dpd})" if definition.overdue is not None else name
        target_values = data[definition.column]
        tasks.append((label, data.loc[:, [feature]].copy(), target_values, feature, stats_options))
        labels.append(label)

    data_columns = list(dict.fromkeys([feature, *targets.columns]))
    data_bytes = int(data.loc[:, data_columns].memory_usage(deep=True).sum())
    overdue_results = parallel_execute(
        _overdue_bin_stats_worker,
        tasks,
        n_jobs=n_jobs,
        parallel_backend=parallel_backend,
        parallel_config=parallel_config,
        task_labels=labels,
        default_backend="loky",
        has_parallel_children=True,
        preserve_exceptions=True,
        workload=ParallelWorkload(
            task_count=len(tasks),
            rows=len(data),
            columns=max(1, len(tasks)),
            data_bytes=data_bytes,
            cost_per_item=_binning_plot_cost_per_item(method, global_rules),
            capability="process_safe",
            has_parallel_children=True,
            operation="多逾期分箱统计",
        ),
    )

    # parallel_execute 按提交顺序返回；Matplotlib 仍只在主进程逐轴渲染。
    for idx, (label, stats_df, error) in enumerate(overdue_results):
        ax = axes[idx]
        if error is not None:
            ax.text(0.5, 0.5, f"Error: {error}", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(label)
            continue
        if stats_df.empty:
            ax.text(0.5, 0.5, "No Data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(label)
            continue
        try:
            stats_df = stats_df.copy()
            stats_df["分箱"] = stats_df["分箱"].apply(lambda value: format_bin_label(value, 35))
            bin_plot(
                data=stats_df,
                ax=ax,
                title=label,
                colors=colors,
                orientation="vertical",
                show_metric_summary=show_stats,
                metric_summary_layout="full_width_center",
            )
        except Exception as exc:
            ax.text(0.5, 0.5, f"Error: {exc}", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(label)

    # 隐藏多余的子图
    for idx in range(n_plots, len(axes)):
        axes[idx].axis("off")

    # 设置总标题
    if title is None:
        title = f"{feature} - Multi DPD Binning Analysis"
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)

    fig.tight_layout(rect=(0, 0, 1, 0.92))
    legend = _create_bin_plot_figure_legend(fig, colors)
    _layout_top_center_legend(fig, legend, title=fig._suptitle, axes=list(axes[:n_plots]))

    if save:
        save_figure(fig, save, dpi=dpi)

    return fig


def _draw_2d_bin_boundaries(
    ax,
    solution: np.ndarray,
    *,
    bin_colors: Optional[Dict[int, Any]] = None,
    expected_shape: Optional[tuple] = None,
    linewidth: float = 2.4,
    inset: float = 0.04,
    index_fontsize: float = 8,
) -> List[LineCollection]:
    """绘制最终二维箱的内缩彩色轮廓，并在各箱左上角标注箱 index。"""
    solution = np.asarray(solution)
    if solution.ndim != 2 or solution.size == 0:
        raise ValueError("二维分箱映射必须是非空二维矩阵")
    if expected_shape is not None and solution.shape != tuple(expected_shape):
        raise ValueError(f"二维分箱映射形状 {solution.shape} 与热力图形状 {tuple(expected_shape)} 不一致")
    if not 0 < inset < 0.5:
        raise ValueError("二维分箱轮廓内缩量必须大于 0 且小于 0.5")

    display_solution = np.flipud(solution)
    bin_ids = sorted(int(bin_id) for bin_id in np.unique(display_solution) if bin_id >= 0)
    if bin_colors is None:
        bin_colors = dict(zip(bin_ids, get_series_colors(len(bin_ids))))

    n_rows, n_cols = display_solution.shape
    artists = []
    for bin_id in bin_ids:
        bin_cells = np.argwhere(display_solution == bin_id)
        segments = []
        corner_points = {}

        def _add_side(start_vertex, end_vertex, start_point, end_point, cell):
            segments.append((start_point, end_point))
            corner_points.setdefault(start_vertex, []).append((start_point, cell))
            corner_points.setdefault(end_vertex, []).append((end_point, cell))

        for row, col in bin_cells:
            cell = (int(row), int(col))
            left, right = col - 0.5, col + 0.5
            bottom, top = row - 0.5, row + 0.5
            if col == 0 or display_solution[row, col - 1] != bin_id:
                _add_side(
                    (left, bottom),
                    (left, top),
                    (left + inset, bottom + inset),
                    (left + inset, top - inset),
                    cell,
                )
            if col == n_cols - 1 or display_solution[row, col + 1] != bin_id:
                _add_side(
                    (right, bottom),
                    (right, top),
                    (right - inset, bottom + inset),
                    (right - inset, top - inset),
                    cell,
                )
            if row == 0 or display_solution[row - 1, col] != bin_id:
                _add_side(
                    (left, bottom),
                    (right, bottom),
                    (left + inset, bottom + inset),
                    (right - inset, bottom + inset),
                    cell,
                )
            if row == n_rows - 1 or display_solution[row + 1, col] != bin_id:
                _add_side(
                    (left, top),
                    (right, top),
                    (left + inset, top - inset),
                    (right - inset, top - inset),
                    cell,
                )

        # 每条边沿切向也做了内缩；在直线接缝和凹角处补短连接段，保持轮廓连续。
        for entries in corner_points.values():
            point_groups = []
            if len(entries) == 2:
                point_groups.append([entry[0] for entry in entries])
            else:
                by_cell = {}
                for point, cell in entries:
                    by_cell.setdefault(cell, []).append(point)
                point_groups.extend(points for points in by_cell.values() if len(points) == 2)
            for first, second in point_groups:
                if np.allclose(first, second):
                    continue
                if np.isclose(first[0], second[0]) or np.isclose(first[1], second[1]):
                    segments.append((first, second))
                    continue

                # 凹角的两个内缩端点在对角线上。选择仍落在当前箱内的折点，
                # 拆成两条正交短线，避免直接连接产生斜边。
                bend_candidates = (
                    (first[0], second[1]),
                    (second[0], first[1]),
                )
                bend = bend_candidates[0]
                for candidate in bend_candidates:
                    candidate_col = int(np.floor(candidate[0] + 0.5))
                    candidate_row = int(np.floor(candidate[1] + 0.5))
                    if 0 <= candidate_row < n_rows and 0 <= candidate_col < n_cols and display_solution[candidate_row, candidate_col] == bin_id:
                        bend = candidate
                        break
                segments.append((first, bend))
                segments.append((bend, second))

        artist = LineCollection(
            segments,
            colors=[bin_colors[bin_id]],
            linewidths=linewidth,
            capstyle="butt",
            joinstyle="miter",
            zorder=4,
        )
        artist.set_gid(f"bin-2d-boundary-{bin_id}")
        ax.add_collection(artist)
        artists.append(artist)

        # 非矩形箱也只标一次：取显示区域最高一行中最左侧的单元格左上角。
        top_row = int(bin_cells[:, 0].max())
        left_col = int(bin_cells[bin_cells[:, 0] == top_row, 1].min())
        index_offset = min(max(inset + 0.06, 0.10), 0.45)
        index_label = ax.text(
            left_col - 0.5 + index_offset,
            top_row + 0.5 - index_offset,
            str(bin_id),
            ha="left",
            va="top",
            fontsize=index_fontsize,
            fontweight="semibold",
            color="#000000",
            zorder=5,
            clip_on=True,
            bbox={
                "boxstyle": "square,pad=0.12",
                "facecolor": "#FFFFFF",
                "edgecolor": "none",
                "alpha": 1.0,
            },
        )
        index_label.set_gid(f"bin-2d-index-{bin_id}")
    return artists


def _cross_heatmap_cell(
    ax,
    M: np.ndarray,
    base_color: str,
    *,
    fmt: str = ".1%",
    annot: bool = True,
    diverging: bool = False,
    fontsize: int = 10,
    axis_color: str = DEFAULT_COLORS[0],
):
    """在指定 Axes 上绘制二维分箱交叉指标热力图（类似相关性图）.

    使用 imshow 将单元格中心对齐到整数坐标 (列=特征2 bin j -> x=j, 行=特征1 bin i -> y=nx-1-i)，
    从而与 ``bin_plot`` 的整数柱位置共用坐标系。所有数值以百分数标注。

    :param ax: 目标 Axes
    :param M: 指标矩阵，形状 (nx, ny)，M[i, j] 对应 特征1 bin i × 特征2 bin j
    :param base_color: 顺序型配色的基准色（diverging=False 时生效）
    :param fmt: 数值标注格式（百分数），如 '.1%'、'.2%'
    :param annot: 是否标注数值
    :param diverging: 是否使用以 0 为中心的发散配色（用于可正可负的指标，如坏账改善）
    :param fontsize: 标注字体大小
    :param axis_color: 坐标轴边框颜色
    :return: imshow 返回的 AxesImage
    """
    import copy as _copy
    import matplotlib.colors as mcolors

    nx, ny = M.shape
    # 行翻转：使图像第 r 行对应 y=r，即 特征1 bin (nx-1-r)，与 barh 分箱图保持一致
    A = np.flipud(M)
    finite = np.isfinite(M)

    if diverging:
        vabs = float(np.nanmax(np.abs(M))) if finite.any() else 1.0
        vabs = vabs if vabs > 0 else 1.0
        norm = mcolors.TwoSlopeNorm(vmin=-vabs, vcenter=0.0, vmax=vabs)
        cmap = make_diverging_cmap("hscredit_cross_diverging")
    else:
        vmin = float(np.nanmin(M)) if finite.any() else 0.0
        vmax = float(np.nanmax(M)) if finite.any() else 1.0
        if vmin == vmax:
            vmax = vmin + 1e-9
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
        cmap = make_colormap("hscredit_cross", ["#F7F8FF", base_color])

    cmap = _copy.copy(cmap)
    cmap.set_bad("#f0f0f0")

    im = ax.imshow(
        np.ma.masked_invalid(A),
        aspect="auto",
        cmap=cmap,
        norm=norm,
        origin="lower",
        extent=(-0.5, ny - 0.5, -0.5, nx - 0.5),
        interpolation="nearest",
    )

    if annot:
        for r in range(nx):
            for c in range(ny):
                v = A[r, c]
                if not np.isfinite(v):
                    continue
                rgba = cmap(norm(v))
                lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                text_color = "white" if lum < 0.55 else "#222222"
                ax.text(c, r, format(float(v), fmt), ha="center", va="center", fontsize=fontsize, color=text_color)

    # 白色网格线（参照相关性图风格）
    ax.set_xticks(np.arange(-0.5, ny, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, nx, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.4)
    ax.tick_params(which="minor", length=0)
    ax.set_xlim(-0.5, ny - 0.5)
    ax.set_ylim(-0.5, nx - 0.5)
    setup_axis_style(ax, [axis_color])
    ax.tick_params(axis="both", colors=axis_color)
    return im


def _set_cross_heat_ticklabels(
    ax,
    nx: int,
    ny: int,
    *,
    xlabels: Optional[List] = None,
    ylabels: Optional[List] = None,
    x_top: bool = False,
    y_right: bool = False,
    axis_color: str = DEFAULT_COLORS[0],
    rotation: int = 35,
    fontsize: int = 9,
    max_len: int = 14,
):
    """设置交叉热力图的分箱刻度标签.

    :param xlabels: 特征2 分箱标签（按 bin 索引 0..ny-1 顺序），None 表示不显示
    :param ylabels: 特征1 分箱标签（按 bin 索引 0..nx-1 顺序），None 表示不显示
    :param x_top: 是否将 x 轴标签放到顶部
    :param y_right: 是否将 y 轴标签放到右侧
    """
    if xlabels is not None:
        ax.set_xticks(np.arange(ny))
        ax.set_xticklabels(
            [format_bin_label(str(lbl), max_len) for lbl in xlabels],
            rotation=rotation,
            ha="left" if x_top else "right",
            fontsize=fontsize,
            color=axis_color,
        )
        if x_top:
            ax.xaxis.set_ticks_position("top")
            ax.xaxis.set_label_position("top")
    else:
        ax.set_xticks([])

    if ylabels is not None:
        ax.set_yticks(np.arange(nx))
        # 刻度位置 p 对应 特征1 bin (nx-1-p)
        labels = [format_bin_label(str(ylabels[nx - 1 - p]), max_len) for p in range(nx)]
        ax.set_yticklabels(labels, fontsize=fontsize, color=axis_color)
        if y_right:
            ax.yaxis.set_ticks_position("right")
            ax.yaxis.set_label_position("right")
    else:
        ax.set_yticks([])


def _binned_ks_curve(bin_table: pd.DataFrame) -> pd.DataFrame:
    """按 WOE 风险方向从分箱统计重建累计好坏样本与 KS 曲线。"""
    required = ["样本总数", "好样本数", "坏样本数", "分档WOE值"]
    missing = [column for column in required if column not in bin_table.columns]
    if missing:
        raise ValueError(f"分箱表缺少 KS 曲线所需列: {missing}")

    ordered = bin_table.copy()
    for column in required:
        ordered[column] = pd.to_numeric(ordered[column], errors="coerce")
    ordered = ordered.dropna(subset=required).sort_values("分档WOE值", ascending=False, kind="stable").reset_index(drop=True)
    # 相同 WOE 对 transform 而言是同一评分阈值。先聚合再累计，避免箱内行序
    # 产生实际不可达到的中间阈值并高估 KS。
    ordered = ordered.groupby("分档WOE值", sort=False, as_index=False)[["样本总数", "好样本数", "坏样本数"]].sum()
    total = float(ordered["样本总数"].sum())
    total_good = float(ordered["好样本数"].sum())
    total_bad = float(ordered["坏样本数"].sum())
    if total <= 0 or total_good <= 0 or total_bad <= 0:
        return pd.DataFrame(columns=["累计样本占比", "累积好样本占比", "累积坏样本占比", "KS值"])

    curve = pd.DataFrame(
        {
            "累计样本占比": ordered["样本总数"].cumsum() / total,
            "累积好样本占比": ordered["好样本数"].cumsum() / total_good,
            "累积坏样本占比": ordered["坏样本数"].cumsum() / total_bad,
        }
    ).assign(KS值=lambda table: (table["累积坏样本占比"] - table["累积好样本占比"]).abs())
    origin = pd.DataFrame(
        {
            "累计样本占比": [0.0],
            "累积好样本占比": [0.0],
            "累积坏样本占比": [0.0],
            "KS值": [0.0],
        }
    )
    return pd.concat([origin, curve], ignore_index=True)


@binning_options
@analysis_inputs("data", roles=(), dimensions=2)
def bin_2d_plot(
    data,
    features: Optional[List[str]] = None,
    target: Optional[Union[str, pd.Series, np.ndarray]] = None,
    *,
    binner=None,
    method: str = "quantile",
    max_n_bins: int = 5,
    min_bin_size: Union[float, int] = 0.02,
    figsize: Optional[tuple] = None,
    colors: Optional[List[str]] = None,
    title: Optional[str] = None,
    annot: bool = True,
    fontsize: int = 10,
    save: Optional[str] = None,
    bin_params: Optional[Dict] = None,
    x1=None,
    x2=None,
    dpi: int = 240,
    **kwargs,
):
    """两个变量交叉分箱联合分析图（3×3 布局）.

    布局（特征1 为行维度，特征2 为列维度）：

    .. list-table::
       :widths: 1 1 1
       :header-rows: 0

       * - KS 曲线

         - 特征2分箱图

         - 风险拒绝比

       * - 样本占比

         - 坏样本率

         - 特征1分箱图

       * - LIFT

         - 坏账改善

         - KS 曲线

    - 两个单变量分箱图（复用  :func:`bin_plot` ，与交叉热力图共用坐标系）：特征2分箱图
      （纵向，bin 落在 x 轴）置于第1行中列，与同列热力图（坏样本率/坏账改善）按列对齐；
      特征1分箱图（横向，bin 落在 y 轴）置于第2行右列，与同行热力图（样本占比/坏样本率）
      按行对齐

    - 两个 KS 曲线按一维分箱 WOE 风险方向，由分箱好坏样本计数重建，分置左上、右下角。
      子图标题过宽时省略特征名中间部分，轴标签保留完整特征名，KS 数值标注始终在子图内显示。

    - 其余 5 格为两变量分箱交叉指标热力图（类似相关性图，均以百分数标注）：
      样本占比、坏样本率、LIFT、风险拒绝比、坏账改善

    支持两种输入方式：

    **方式1：原始数据**

    >>> bin_2d_plot(df, features=['特征1', '特征2'], target='target')

    **方式2：已拟合的 OptimalBinning2D**

    >>> from hscredit.core.binning import OptimalBinning2D
    >>> b = OptimalBinning2D(max_n_bins=5).fit(df, y=df['target'], features=['f1', 'f2'])
    >>> bin_2d_plot(b)

    :param dpi: 默认值为 ``240`` 。保存图片的分辨率（每英寸点数）；仅在保存图片时影响输出文件的像素尺寸
    :type dpi: int

    :param data: DataFrame（方式1）或已拟合的 OptimalBinning2D（方式2）
    :param features: 默认值为 ``None`` 。[特征1, 特征2]，特征1 为行维度，特征2 为列维度（方式1 需要）
    :type features: Optional[List[str]]
    :param target: 默认值为 ``None`` 。目标列名或数组（方式1 需要）
    :type target: Optional[Union[str, pd.Series, np.ndarray]]
    :param binner: 默认值为 ``None`` 。已拟合的 OptimalBinning2D（可选，优先级高于由 data 构造）
    :param method: 默认值为 ``'quantile'`` 。分箱方法（方式1 构造 OptimalBinning2D 时使用）
    :type method: str
    :param max_n_bins: 默认值为 ``5`` 。最大分箱数（方式1）
    :type max_n_bins: int
    :param min_bin_size: 默认值为 ``0.02`` 。每箱最小样本占比（方式1）
    :type min_bin_size: Union[float, int]
    :param figsize: 默认值为 ``None`` 。图像尺寸，None 时根据分箱数自动计算
    :type figsize: Optional[tuple]
    :param colors: 默认值为 ``None`` 。配色方案
    :type colors: Optional[List[str]]
    :param title: 默认值为 ``None`` 。图表总标题
    :type title: Optional[str]
    :param annot: 默认值为 ``True`` 。热力图是否标注数值
    :type annot: bool
    :param fontsize: 默认值为 ``10`` 。单元格字体大小
    :type fontsize: int
    :param save: 默认值为 ``None`` 。保存路径
    :type save: Optional[str]
    :param bin_params: 默认值为 ``None`` 。透传给 OptimalBinning2D 的其他参数（方式1）
    :type bin_params: Optional[Dict]
    :return: matplotlib Figure

    **参考样例**

    >>> from hscredit.core.viz import bin_2d_plot
    >>> # 方式1：原始数据，内部自动二维分箱
    >>> bin_2d_plot(df, features=['score', '多头数'], target='target', max_n_bins=5)
    >>> # 方式2：已拟合的 OptimalBinning2D
    >>> from hscredit.core.binning import OptimalBinning2D
    >>> b = OptimalBinning2D(max_n_bins=5).fit(df, y=df['target'], features=['f1', 'f2'])
    >>> bin_2d_plot(b)
    """
    from ..binning import OptimalBinning2D

    if colors is None:
        colors = DEFAULT_COLORS
    axis_color = colors[0]
    eps = 1e-10

    # ---------- 解析输入，获取已拟合的 OptimalBinning2D ----------
    if isinstance(data, OptimalBinning2D):
        b2d = data
    elif binner is not None and isinstance(binner, OptimalBinning2D):
        b2d = binner
    else:
        if not isinstance(data, pd.DataFrame):
            raise ValueError("方式1的 data 必须为 DataFrame，或直接传入已拟合的 OptimalBinning2D")
        if features is None or len(features) != 2:
            raise ValueError("方式1需提供两个特征名: features=['特征1', '特征2']")
        if target is None:
            raise ValueError("方式1需提供 target（目标列名或数组）")
        _kw = dict(kwargs)
        b2d = OptimalBinning2D(
            method=_kw.pop("method", method),
            max_n_bins=_kw.pop("max_n_bins", max_n_bins),
            min_bin_size=_kw.pop("min_bin_size", min_bin_size),
            **_kw,
        )
        if isinstance(target, str):
            y_series = data[target]
        else:
            y_series = pd.Series(np.asarray(target).reshape(-1), index=data.index, name="target")
        b2d.fit(data, y=y_series, features=list(features))

    if not getattr(b2d, "_is_fitted", False):
        raise NotFittedError("OptimalBinning2D 尚未拟合，请先调用 fit 方法")

    feat_x = b2d.feature_x_  # 特征1（行维度）
    feat_y = b2d.feature_y_  # 特征2（列维度）
    normal_nx = b2d.n_bins_x_
    normal_ny = b2d.n_bins_y_
    has_missing_x = bool(getattr(b2d, "_has_missing_x_", False))
    has_missing_y = bool(getattr(b2d, "_has_missing_y_", False))
    nx = normal_nx + int(has_missing_x)
    ny = normal_ny + int(has_missing_y)
    cross = b2d.cross_table_.copy()
    # cross_table_ 中 -1 表示缺失箱。二维联合图保留缺失行/列，
    # 并将其映射到普通箱之后，形成完整的笛卡尔积热力图。
    cross = cross[(cross["特征1分箱"] >= -1) & (cross["特征2分箱"] >= -1)].copy()
    # ---------- 计算交叉指标矩阵 M[i, j]（行=特征1 bin i, 列=特征2 bin j） ----------
    # 总体口径来自最终二维表，包含特殊值；特殊值不进入矩形网格，但不能从样本占比、
    # 拒绝后坏样本率等总体分母中消失。
    final_table = b2d.get_bin_table()
    total = float(final_table["样本总数"].sum())
    total_bad = float(final_table["坏样本数"].sum())
    total_good = total - total_bad
    overall_bad_rate = total_bad / total if total > 0 else 0.0

    work = cross.copy()
    work["_特征1绘图分箱"] = work["特征1分箱"].replace({-1: normal_nx} if has_missing_x else {}).astype(int)
    work["_特征2绘图分箱"] = work["特征2分箱"].replace({-1: normal_ny} if has_missing_y else {}).astype(int)
    # 坏账改善 = (全量坏样本率 - 拒绝该格后剩余样本坏样本率) / 全量坏样本率
    other_bad = total_bad - work["坏样本数"]
    other_total = total - work["样本总数"]
    other_bad_rate = np.where(other_total > 0, other_bad / other_total, 0.0)
    work["坏账改善"] = np.where(overall_bad_rate > 0, (overall_bad_rate - other_bad_rate) / overall_bad_rate, 0.0)
    # 风险拒绝比 = 坏账改善 / 当前格样本占比
    work["风险拒绝比"] = np.where(work["样本占比"] > eps, work["坏账改善"] / work["样本占比"], 0.0)

    def _matrix(col):
        M = np.full((nx, ny), np.nan)
        for _, r in work.iterrows():
            M[int(r["_特征1绘图分箱"]), int(r["_特征2绘图分箱"])] = r[col]
        return M

    M_prop = _matrix("样本占比")
    M_bad = _matrix("坏样本率")
    M_lift = _matrix("LIFT值")
    M_reject = _matrix("风险拒绝比")
    M_improve = _matrix("坏账改善")

    # ---------- 由交叉表聚合出单变量边缘分箱表（保证与热力图行/列严格对齐） ----------
    def _marginal(bin_col, is_x_axis):
        grp = work.groupby(bin_col, sort=True).agg(
            样本总数=("样本总数", "sum"),
            好样本数=("好样本数", "sum"),
            坏样本数=("坏样本数", "sum"),
        )
        expected_count = nx if is_x_axis else ny
        grp = grp.reindex(range(expected_count), fill_value=0)
        grp.index.name = "分箱"
        grp = grp.reset_index()
        grp["分箱标签"] = [b2d._get_grid_bin_label(bin_idx, is_x=is_x_axis) for bin_idx in range(expected_count)]
        grp["坏样本率"] = np.where(grp["样本总数"] > 0, grp["坏样本数"] / grp["样本总数"], 0.0)
        grp["样本占比"] = grp["样本总数"] / total if total > 0 else 0.0
        good_distr = grp["好样本数"] / total_good if total_good > 0 else 0.0
        bad_distr = grp["坏样本数"] / total_bad if total_bad > 0 else 0.0
        woe = np.log((bad_distr + eps) / (good_distr + eps))
        grp["分档WOE值"] = woe
        grp["分档IV值"] = (bad_distr - good_distr) * woe
        grp["指标IV值"] = grp["分档IV值"].sum()
        grp["LIFT值"] = np.where(grp["坏样本率"] > 0, grp["坏样本率"] / overall_bad_rate, 0.0)
        return grp

    marg_x = _marginal("_特征1绘图分箱", is_x_axis=True)  # 特征1
    marg_y = _marginal("_特征2绘图分箱", is_x_axis=False)  # 特征2
    xlabels = marg_y["分箱标签"].tolist()  # 特征2 (列, x), bin 索引 0..ny-1
    ylabels = marg_x["分箱标签"].tolist()  # 特征1 (行, y), bin 索引 0..nx-1

    # ---------- 构建画布 ----------
    if figsize is None:
        figsize = (max(15.0, 9.0 + 0.9 * ny), max(13.0, 8.0 + 0.8 * nx))
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(3, 3, left=0.105, right=0.975, top=0.910, bottom=0.180, hspace=0.18, wspace=0.03)

    ax_ks_y = fig.add_subplot(gs[0, 0])  # 特征2 KS 曲线
    ax_marg_y = fig.add_subplot(gs[0, 1])  # 特征2分箱图（纵向）
    ax_reject = fig.add_subplot(gs[0, 2])  # 风险拒绝比
    ax_prop = fig.add_subplot(gs[1, 0])  # 样本占比
    ax_bad = fig.add_subplot(gs[1, 1])  # 坏样本率
    ax_marg_x = fig.add_subplot(gs[1, 2])  # 特征1分箱图（横向）
    ax_lift = fig.add_subplot(gs[2, 0])  # LIFT
    ax_improve = fig.add_subplot(gs[2, 1])  # 坏账改善
    ax_ks_x = fig.add_subplot(gs[2, 2])  # 特征1 KS 曲线

    def _cell_title(ax, text):
        return ax.set_title(text, fontsize=fontsize + 2, color=axis_color, fontweight="semibold", pad=6)

    # ---------- 5 个交叉指标热力图 ----------
    _cross_heatmap_cell(ax_prop, M_prop, colors[0], fmt=".1%", annot=annot, fontsize=fontsize, axis_color=axis_color)
    _cell_title(ax_prop, "样本占比")
    _cross_heatmap_cell(ax_bad, M_bad, BAD_RATE_COLOR, fmt=".2%", annot=annot, fontsize=fontsize, axis_color=axis_color)
    _cell_title(ax_bad, "坏样本率")
    _cross_heatmap_cell(ax_lift, M_lift, colors[2], fmt=".1%", annot=annot, fontsize=fontsize, axis_color=axis_color)
    _cell_title(ax_lift, "LIFT")
    _cross_heatmap_cell(ax_reject, M_reject, colors[0], fmt=".1%", annot=annot, fontsize=fontsize, axis_color=axis_color)
    _cell_title(ax_reject, "风险拒绝比")
    _cross_heatmap_cell(
        ax_improve,
        M_improve,
        colors[0],
        fmt=".1%",
        annot=annot,
        diverging=True,
        fontsize=fontsize,
        axis_color=axis_color,
    )
    _cell_title(ax_improve, "坏账改善")

    # 最终二维箱使用高区分度类别色绘制内缩轮廓，共享边界两侧保留各自箱色。
    solution = np.asarray(b2d.solution_)
    bin_ids = sorted(int(bin_id) for bin_id in np.unique(solution) if bin_id >= 0)
    boundary_colors = dict(zip(bin_ids, get_series_colors(len(bin_ids))))
    for heatmap_ax in (ax_prop, ax_bad, ax_lift, ax_reject, ax_improve):
        _draw_2d_bin_boundaries(
            heatmap_ax,
            solution,
            bin_colors=boundary_colors,
            expected_shape=(nx, ny),
            index_fontsize=max(fontsize - 2, 7),
        )

    # 热力图刻度标签：左列(样本占比/LIFT)显示 特征1(y)，底行(LIFT/坏账改善)显示 特征2(x)；
    # 坏样本率、风险拒绝比不显示刻度标签
    _set_cross_heat_ticklabels(ax_prop, nx, ny, ylabels=ylabels, axis_color=axis_color)
    _set_cross_heat_ticklabels(ax_bad, nx, ny, axis_color=axis_color)
    _set_cross_heat_ticklabels(ax_lift, nx, ny, xlabels=xlabels, ylabels=ylabels, rotation=90, axis_color=axis_color)
    _set_cross_heat_ticklabels(ax_improve, nx, ny, xlabels=xlabels, rotation=90, axis_color=axis_color)
    _set_cross_heat_ticklabels(ax_reject, nx, ny, axis_color=axis_color)

    # ---------- 两个单变量分箱图（复用 bin_plot，与热力图共用坐标系） ----------
    # 去坏样本率坐标轴刻度；紧凑布局下样本数刻度也隐藏
    # （分布形态由柱高、坏样本率由数值标注体现）
    bin_plot(
        marg_y,
        ax=ax_marg_y,
        orientation="vertical",
        colors=colors,
        show_metric_summary=False,
        show_rate_axis=False,
        title="分箱图",
    )
    ax_marg_y_rate = fig.axes[-1]
    ax_marg_y.set_xlim(-0.5, ny - 0.5)
    # bin_2d_plot 内单独覆盖标题样式，不改变 bin_plot 的默认标题颜色
    _cell_title(ax_marg_y, "分箱图")
    # 特征2分箱标签统一由底行热力图垂直展示，边缘图关闭重复标签
    for marginal_ax in (ax_marg_y, ax_marg_y_rate):
        marginal_ax.tick_params(axis="x", bottom=False, labelbottom=False)
    ax_marg_y.tick_params(axis="y", left=False, labelleft=False)
    ax_marg_y.set_ylabel("")

    bin_plot(
        marg_x,
        ax=ax_marg_x,
        orientation="horizontal",
        colors=colors,
        show_metric_summary=False,
        show_rate_axis=False,
        title="分箱图",
    )
    ax_marg_x_rate = fig.axes[-1]
    ax_marg_x.set_ylim(-0.5, nx - 0.5)
    _cell_title(ax_marg_x, "分箱图")
    for marginal_ax in (ax_marg_x, ax_marg_x_rate):
        marginal_ax.tick_params(axis="y", left=False, labelleft=False)
    ax_marg_x.tick_params(axis="x", bottom=False, labelbottom=False)
    ax_marg_x.set_xlabel("")

    # ---------- 两个 KS 曲线（仅 KS 曲线，去掉 ROC；按特征方向保留单侧坐标） ----------
    if hasattr(fig.canvas, "get_renderer"):
        renderer = fig.canvas.get_renderer()
    else:
        # SVG、PDF 等画布不提供常驻渲染器，仅用 Agg 度量文字。
        from matplotlib.backends.backend_agg import RendererAgg

        renderer = RendererAgg(1, 1, fig.dpi)

    def _ks_title(ax, name):
        """按实际字宽省略字段名中段，保留可区分同前缀字段的末尾。"""
        suffix = " KS曲线"
        artist = _cell_title(ax, name + suffix)
        width = ax.get_window_extent(renderer).width - renderer.points_to_pixels(6)
        if artist.get_window_extent(renderer).width <= width:
            return

        best = suffix.strip()
        low, high = 0, len(name) - 1
        while low <= high:
            keep = (low + high) // 2
            start = name[: (keep + 1) // 2].rstrip("._ ")
            end = name[len(name) - keep // 2 :].lstrip("._ ")
            candidate = f"{start}…{end}{suffix}"
            artist.set_text(candidate)
            if artist.get_window_extent(renderer).width <= width:
                best = candidate
                low = keep + 1
            else:
                high = keep - 1
        artist.set_text(best)

    def _place_ks_label(ax, label):
        """优先标在最大差值上方，按文字的实际边界将整条标注留在框内。"""
        pad = renderer.points_to_pixels(4)
        bounds = ax.get_window_extent(renderer).padded(-pad)
        box = label.get_window_extent(renderer)
        fit = min(bounds.width / box.width, bounds.height / box.height)
        if fit < 1:
            label.set_fontsize(label.get_fontsize() * fit)
            box = label.get_window_extent(renderer)

        dx = 0
        dy = pad if box.y1 + pad <= bounds.y1 else -pad - box.height
        if dy < 0 or label.xy[0] == 0:
            # 顶边和原点附近，按子图宽高比横向错开标注，避免斜线穿字。
            offset = box.width / 2 + (box.height + 2 * pad) * ax.bbox.width / ax.bbox.height
            dx = offset if label.xy[0] <= 0.5 else -offset
        dx = np.clip(dx, bounds.x0 - box.x0, bounds.x1 - box.x1)
        dy = np.clip(dy, bounds.y0 - box.y0, bounds.y1 - box.y1)
        scale = renderer.points_to_pixels(1)
        label.set_position((dx / scale, dy / scale))

    def _draw_feature_ks(ax, binner_1d, feat, show_x=False, show_y=False):
        """由一维分箱统计按 WOE 风险方向绘制 KS，避免依赖训练原始数据。"""
        curve = _binned_ks_curve(binner_1d.get_bin_table(feat))
        if not curve.empty:
            positions = curve["累计样本占比"].to_numpy(dtype=float)
            ks_values = curve["KS值"].to_numpy(dtype=float)
            cumulative_good = curve["累积好样本占比"].to_numpy(dtype=float)
            cumulative_bad = curve["累积坏样本占比"].to_numpy(dtype=float)
            ax.plot(positions, ks_values, color=colors[0], linewidth=2, label="KS曲线")
            ax.plot(positions, cumulative_good, color=colors[1], linewidth=1.5, label="累积好客户占比")
            ax.plot(positions, cumulative_bad, color=colors[2], linewidth=1.5, label="累积坏客户占比")
            ax.fill_between(positions, cumulative_bad, cumulative_good, color=colors[0], alpha=0.18)
            max_index = int(np.argmax(ks_values))
            ax.scatter([positions[max_index]], [ks_values[max_index]], color=colors[1], s=28, zorder=3)
            gap_low = min(cumulative_good[max_index], cumulative_bad[max_index])
            gap_high = max(cumulative_good[max_index], cumulative_bad[max_index])
            ax.plot(
                [positions[max_index], positions[max_index]],
                [gap_low, gap_high],
                color=colors[0],
                linewidth=1.2,
                linestyle="--",
            )
            ks_label = ax.annotate(
                f"KS={ks_values[max_index]:.2%}",
                xy=(positions[max_index], gap_high),
                xytext=(0, 0),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=max(fontsize - 2, 7),
                color=axis_color,
            )
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            _place_ks_label(ax, ks_label)
        else:
            ax.text(0.5, 0.5, "KS 不可用", ha="center", va="center", transform=ax.transAxes)
        # 去图例；特征2保留纵坐标，特征1保留横坐标
        legend = ax.get_legend()
        if legend is not None:
            legend.remove()
        # 组合图只保留要求方向的数值刻度，去掉英文轴名以避免挤压相邻子图
        ax.set_xlabel("")
        ax.set_ylabel("")
        if not show_x:
            ax.set_xticks([])
        if not show_y:
            ax.set_yticks([])
        setup_axis_style(ax, [axis_color])
        ax.tick_params(axis="both", colors=axis_color, labelsize=max(fontsize - 2, 7))
        _ks_title(ax, str(feat))

    _draw_feature_ks(ax_ks_y, b2d.binner_y_, feat_y, show_y=True)
    _draw_feature_ks(ax_ks_x, b2d.binner_x_, feat_x, show_x=True)

    # ---------- 总标题与全局轴标签 ----------
    if title is None:
        title = f"{feat_x} × {feat_y} 二维交叉分箱分析"
    fig.suptitle(title, fontsize=fontsize + 6, fontweight="bold", y=0.965)
    ax_improve.set_xlabel(f"特征2：{feat_y}", fontsize=fontsize + 3, color=axis_color, fontweight="semibold", labelpad=12)
    # 使用轴标签的自动布局能力，将特征名称放到刻度标签外侧，避免固定位置造成重叠
    ax_prop.set_ylabel(f"特征1：{feat_x}", fontsize=fontsize + 3, color=axis_color, fontweight="semibold", labelpad=12)

    save_figure(fig, save, dpi=dpi)
    return fig
