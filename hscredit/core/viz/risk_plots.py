# -*- coding: utf-8 -*-
"""
金融风控数据可视化函数.

提供金融建模和风控策略分析专用的可视化功能，包括：
- ROC曲线图 (roc_plot)
- Lift提升图 (lift_plot)
- Gain增益图 (gain_plot)
- 评分分布对比图 (score_dist_plot)
- 坏样本率趋势图 (bad_rate_trend_plot)
- 特征重要性图 (feature_importance_plot)
- 混淆矩阵图 (confusion_matrix_plot)
- PR曲线图 (pr_plot)
- 校准曲线图 (calibration_plot)
- Vintage账龄曲线图 (vintage_plot)
- 决策阈值分析图 (threshold_analysis_plot)
- 策略效果对比图 (strategy_compare_plot)

采用函数式API设计，与hscredit.core.viz模块风格保持一致。
"""

from .style import apply_axis_grid
from collections.abc import Mapping

from hscredit.utils.dates import date_groups
from hscredit.utils.arguments import analysis_inputs, bind_column

from ...utils.targets import TargetInput, bind_targets, reject_legacy_target_keywords

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Union, Optional, List, Dict, Tuple, Any, Sequence
from sklearn.metrics import (
    precision_recall_curve,
    confusion_matrix,
    brier_score_loss,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from matplotlib.colors import to_hex
from matplotlib.ticker import PercentFormatter

from .utils import (
    DEFAULT_COLORS,
    setup_axis_style,
    save_figure,
    get_or_create_ax,
    BAD_RATE_COLOR,
    NEUTRAL_COLOR,
    get_series_colors,
    make_colormap,
    make_diverging_cmap,
    make_risk_cmap,
    _create_subplots,
    _layout_top_center_legend,
)
from ..._lazy import LazyModule
from ..metrics._ranking import _binary_roc_statistics

# 延迟加载 seaborn：仅在首次实际绘图（访问 sns 属性）时才导入，
# 避免 import hscredit 时即触发 seaborn（及其 ipywidgets/IPython 依赖）的加载。
sns = LazyModule("seaborn")


# ==================== 模型评估图表 ====================


def roc_plot(
    y_true: Union[pd.Series, np.ndarray],
    y_score: Union[pd.Series, np.ndarray],
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (8, 8),
    title: str = "ROC Curve",
    colors: Optional[List[str]] = None,
    show_auc: bool = True,
    show_diagonal: bool = True,
    label: Optional[str] = None,
    save: Optional[str] = None,
    pos_label=1,
    score_direction: str = "auto",
    sample_weight=None,
    dpi: int = 240,
    **kwargs,
) -> plt.Figure:
    """绘制ROC曲线.

    :param dpi: 默认值为 ``240`` 。保存图片的分辨率（每英寸点数）；仅在保存图片时影响输出文件的像素尺寸
    :type dpi: int

    :param y_true: 真实标签
    :type y_true: Union[pd.Series, np.ndarray]
    :param y_score: 预测概率分数
    :type y_score: Union[pd.Series, np.ndarray]
    :param ax: 默认值为 ``None`` 。matplotlib Axes对象，None时自动创建
    :type ax: Optional[plt.Axes]
    :param figsize: 图像尺寸，默认(8, 8)
    :type figsize: Tuple[float, float]
    :param title: 默认值为 ``'ROC Curve'`` 。图表标题
    :type title: str
    :param colors: 默认值为 ``None`` 。配色方案
    :type colors: Optional[List[str]]
    :param show_auc: 默认值为 ``True`` 。是否显示AUC值
    :type show_auc: bool
    :param show_diagonal: 默认值为 ``True`` 。是否显示对角线（随机猜测线）
    :type show_diagonal: bool
    :param label: 默认值为 ``None`` 。曲线标签（多模型对比时使用）
    :type label: Optional[str]
    :param save: 默认值为 ``None`` 。保存路径
    :type save: Optional[str]
    :param pos_label: 正样本标签，默认为1
    :param score_direction: 同 ``metrics.auc`` ，默认auto；higher_risk保留原始方向，higher_safe表示高分安全
    :type score_direction: str
    :param sample_weight: 默认值为 ``None`` 。可选非负样本权重，与 ``metrics.auc`` 和 ``ks_plot`` 使用相同口径
    :param kwargs: 其他参数传递给plt.plot
    :return: matplotlib Figure对象

    **参考样例**

    >>> fig = roc_plot(y_test, model.predict_proba(X_test)[:, 1])
    >>>
    >>> # 多模型对比
    >>> fig, ax = plt.subplots(figsize=(8, 8))
    >>> roc_plot(y_test, model1.predict_proba(X_test)[:, 1], ax=ax, label='Model A')
    >>> roc_plot(y_test, model2.predict_proba(X_test)[:, 1], ax=ax, label='Model B')
    """
    fig, ax = get_or_create_ax(figsize=figsize, ax=ax)

    if colors is None:
        colors = DEFAULT_COLORS

    # 计算ROC曲线
    result = _binary_roc_statistics(y_true, y_score, pos_label, score_direction, sample_weight)
    fpr, tpr, roc_auc = result.fpr, result.tpr, result.auc

    # 绘制对角线
    if show_diagonal:
        ax.plot([0, 1], [0, 1], color=NEUTRAL_COLOR, linestyle="--", lw=1, alpha=0.5, label="Random (AUC = 0.50)")

    # 绘制ROC曲线
    label_str = label if label else "Model"
    if show_auc:
        label_str += f" (AUC = {roc_auc:.4f})"

    ax.plot(fpr, tpr, color=colors[0], lw=2, label=label_str, **kwargs)

    # 设置图表属性
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=12)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", frameon=True)

    setup_axis_style(ax, colors, hide_top_right=True)
    apply_axis_grid(ax, alpha=0.3)

    if save:
        save_figure(fig, save, dpi=dpi)

    return fig


def pr_plot(
    y_true: Union[pd.Series, np.ndarray],
    y_score: Union[pd.Series, np.ndarray],
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (8, 8),
    title: str = "精确率与召回率曲线",
    colors: Optional[List[str]] = None,
    show_ap: bool = True,
    show_baseline: bool = True,
    label: Optional[str] = None,
    save: Optional[str] = None,
    dpi: int = 240,
    sample_weight=None,
    **kwargs,
) -> plt.Figure:
    """绘制Precision-Recall曲线.

    :param dpi: 默认值为 ``240`` 。保存图片的分辨率（每英寸点数）；仅在保存图片时影响输出文件的像素尺寸
    :type dpi: int

    :param y_true: 真实标签
    :type y_true: Union[pd.Series, np.ndarray]
    :param y_score: 预测概率分数
    :type y_score: Union[pd.Series, np.ndarray]
    :param ax: 默认值为 ``None`` 。matplotlib Axes对象
    :type ax: Optional[plt.Axes]
    :param figsize: 图像尺寸，默认(8, 8)
    :type figsize: Tuple[float, float]
    :param title: 默认值为 ``'精确率与召回率曲线'`` 。图表标题
    :type title: str
    :param colors: 默认值为 ``None`` 。配色方案
    :type colors: Optional[List[str]]
    :param show_ap: 默认值为 ``True`` 。是否显示Average Precision
    :type show_ap: bool
    :param show_baseline: 默认值为 ``True`` 。是否显示基线（随机猜测）
    :type show_baseline: bool
    :param label: 默认值为 ``None`` 。曲线标签
    :type label: Optional[str]
    :param save: 默认值为 ``None`` 。保存路径
    :type save: Optional[str]
    :param sample_weight: 可选非负样本权重，与样本按位置对应；默认等权。
    :param kwargs: 其他参数
    :return: matplotlib Figure对象

    **参考样例**

    >>> fig = pr_plot(y_test, model.predict_proba(X_test)[:, 1])
    """
    from ..metrics._ranking import _prepare_binary_scores

    y_true, y_score, sample_weight = _prepare_binary_scores(y_true, y_score, sample_weight=sample_weight)
    fig, ax = get_or_create_ax(figsize=figsize, ax=ax)

    if colors is None:
        colors = DEFAULT_COLORS

    # 计算PR曲线
    precision, recall, _ = precision_recall_curve(y_true, y_score, sample_weight=sample_weight)

    # 计算基线（正样本比例）
    if show_baseline:
        baseline = np.average(y_true, weights=sample_weight)
        ax.axhline(y=baseline, color=NEUTRAL_COLOR, linestyle="--", alpha=0.5, label=f"基准线 ({baseline:.2%})")

    # 绘制PR曲线
    label_str = label if label else "模型"
    if show_ap:
        from sklearn.metrics import average_precision_score

        ap_score = average_precision_score(y_true, y_score, sample_weight=sample_weight)
        label_str += f" (AP = {ap_score:.3f})"

    ax.plot(recall, precision, color=colors[0], lw=2, label=label_str, **kwargs)

    # 设置图表属性
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("召回率", fontsize=12)
    ax.set_ylabel("精确率", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(loc="lower left", frameon=True)

    setup_axis_style(ax, colors, hide_top_right=True)
    apply_axis_grid(ax, alpha=0.3)

    if save:
        save_figure(fig, save, dpi=dpi)

    return fig


def lift_plot(
    y_true: Union[pd.Series, np.ndarray],
    y_score: Union[pd.Series, np.ndarray],
    n_bins: int = 10,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (10, 6),
    title: str = "Lift 提升图",
    colors: Optional[List[str]] = None,
    show_baseline: bool = True,
    save: Optional[str] = None,
    dpi: int = 240,
    sample_weight=None,
    *,
    min_n_bins: int = 2,
    min_bin_size: Union[float, int] = 0.01,
    **kwargs,
) -> plt.Figure:
    """绘制Lift提升图.

    Lift = (该分箱坏样本率) / (整体坏样本率)

    :param dpi: 默认值为 ``240`` 。保存图片的分辨率（每英寸点数）；仅在保存图片时影响输出文件的像素尺寸
    :type dpi: int

    :param y_true: 真实标签
    :type y_true: Union[pd.Series, np.ndarray]
    :param y_score: 预测概率分数
    :type y_score: Union[pd.Series, np.ndarray]
    :param n_bins: 最大等频分箱数，默认10；同分样本放入同一箱，实际箱数可能更少。
    :type n_bins: int
    :param min_n_bins: 最少分箱数，默认 2。
    :param min_bin_size: 每箱最少样本，小于 1 按比例，达到 1 按件数。默认 0.01。
    :param sample_weight: 默认值为 ``None`` 。可选评估权重；样本深度仍按人数，箱内指标按权重统计
    :param ax: 默认值为 ``None`` 。matplotlib Axes对象
    :type ax: Optional[plt.Axes]
    :param figsize: 默认值为 ``(10, 6)`` 。图像尺寸
    :type figsize: Tuple[float, float]
    :param title: 默认值为 ``'Lift 提升图'`` 。图表标题
    :type title: str
    :param colors: 默认值为 ``None`` 。配色方案
    :type colors: Optional[List[str]]
    :param show_baseline: 默认值为 ``True`` 。是否显示基线（Lift=1）
    :type show_baseline: bool
    :param save: 默认值为 ``None`` 。保存路径
    :type save: Optional[str]
    :param kwargs: 其他参数
    :return: matplotlib Figure对象

    **参考样例**

    >>> fig = lift_plot(y_test, model.predict_proba(X_test)[:, 1], n_bins=10)
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.ndim != 1 or y_score.ndim != 1:
        raise ValueError("y_true 和 y_score 必须是一维数组")
    if len(y_true) != len(y_score):
        raise ValueError(f"y_true 与 y_score 长度不一致: {len(y_true)} != {len(y_score)}")
    valid_mask = ~pd.isna(y_true) & ~pd.isna(y_score)
    if sample_weight is not None:
        from ..models._contracts import validate_sample_weight

        weights = np.asarray(sample_weight)
        if weights.shape != y_true.shape:
            raise ValueError("sample_weight 必须是一维且与标签等长")
        sample_weight = validate_sample_weight(weights[valid_mask], int(valid_mask.sum()))
    y_true = y_true[valid_mask]
    y_score = y_score[valid_mask]
    if len(y_true) == 0:
        raise ValueError("y_true 和 y_score 没有可用的非缺失数据")
    unique_labels = np.unique(y_true)
    if len(unique_labels) != 2 or not set(unique_labels).issubset({0, 1, False, True}):
        raise ValueError("y_true 必须是包含 0/1 的二分类标签")
    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)) or n_bins <= 0:
        raise ValueError("分箱数 n_bins 必须是正整数")
    if n_bins > len(y_true):
        raise ValueError(f"分箱数 ({n_bins}) 不能大于有效样本数 ({len(y_true)})")

    fig, ax = get_or_create_ax(figsize=figsize, ax=ax)

    if colors is None:
        colors = DEFAULT_COLORS

    from ..binning import QuantileBinning
    from ..metrics import compute_bin_stats

    binner = QuantileBinning(min_n_bins=min_n_bins, max_n_bins=n_bins, min_bin_size=min_bin_size, force_numerical=True, n_jobs=1)
    codes = binner.fit_transform(pd.DataFrame({"风险分值": y_score}), y_true)["风险分值"].to_numpy()
    table = compute_bin_stats(
        codes,
        y_true,
        round_digits=False,
        target_type="binary" if sample_weight is None else "amount_weighted",
        amount=sample_weight,
    ).sort_values("分箱", ascending=False)
    lifts = table["LIFT值"].to_numpy()
    counts = np.array([np.count_nonzero(codes == value) for value in table["分箱"]])
    depths = np.cumsum(counts) / len(y_true) * 100

    # 绘制基线
    if show_baseline:
        ax.axhline(y=1, color=NEUTRAL_COLOR, linestyle="--", alpha=0.5, label="基准线（Lift=1）")

    # 绘制Lift曲线
    ax.plot(depths, lifts, color=colors[0], marker="o", lw=2, markersize=6, **kwargs)

    # 绘制柱状图
    ax.bar(depths, lifts, width=8, alpha=0.3, color=colors[0], edgecolor=colors[0])

    # 设置图表属性
    ax.set_xlabel("样本深度（累计占比）", fontsize=12)
    ax.set_ylabel("Lift 值", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlim([0, 105])

    setup_axis_style(ax, colors, hide_top_right=True)
    apply_axis_grid(ax, alpha=0.3, axis="y")

    if save:
        save_figure(fig, save, dpi=dpi)

    return fig


def gain_plot(
    y_true: Union[pd.Series, np.ndarray],
    y_score: Union[pd.Series, np.ndarray],
    n_bins: int = 10,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (10, 6),
    title: str = "累计增益曲线",
    colors: Optional[List[str]] = None,
    show_baseline: bool = True,
    save: Optional[str] = None,
    dpi: int = 240,
    sample_weight=None,
    **kwargs,
) -> plt.Figure:
    """绘制累积Gain增益图.

    Gain表示捕获的坏样本比例。

    :param dpi: 默认值为 ``240`` 。保存图片的分辨率（每英寸点数）；仅在保存图片时影响输出文件的像素尺寸
    :type dpi: int

    :param y_true: 真实标签
    :type y_true: Union[pd.Series, np.ndarray]
    :param y_score: 预测概率分数
    :type y_score: Union[pd.Series, np.ndarray]
    :param n_bins: 按人数取点，默认10等份，人数向上取整，同分边界按比例计入；权重只影响坏样本统计
    :type n_bins: int
    :param ax: 默认值为 ``None`` 。matplotlib Axes对象
    :type ax: Optional[plt.Axes]
    :param figsize: 默认值为 ``(10, 6)`` 。图像尺寸
    :type figsize: Tuple[float, float]
    :param title: 默认值为 ``'累计增益曲线'`` 。图表标题
    :type title: str
    :param colors: 默认值为 ``None`` 。配色方案
    :type colors: Optional[List[str]]
    :param show_baseline: 默认值为 ``True`` 。是否显示基线（随机模型）
    :type show_baseline: bool
    :param save: 默认值为 ``None`` 。保存路径
    :type save: Optional[str]
    :param sample_weight: 可选非负样本权重，与样本按位置对应；默认等权。
    :param kwargs: 其他参数
    :return: matplotlib Figure对象

    **参考样例**

    >>> fig = gain_plot(y_test, model.predict_proba(X_test)[:, 1], n_bins=10)
    """
    from ..models.losses.base import _validate_binary_inputs

    y_true, y_score, weights = _validate_binary_inputs(y_true, y_score, sample_weight, allow_scores=True)
    if isinstance(n_bins, (bool, np.bool_)) or not isinstance(n_bins, (int, np.integer)) or n_bins <= 0:
        raise ValueError("分箱数 n_bins 必须是正整数")
    n = len(y_true)
    n_bins = min(n_bins, n)
    bad = y_true if weights is None else y_true * weights
    if bad.sum() <= 0:
        raise ValueError("累计增益需要有效坏样本")
    # 只在完整同分组的末端累计。组内线性插值等价于按名额比例分摊同分样本。
    order = np.argsort(-y_score, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(y_score[order])) + 1, n]
    captured = np.r_[0.0, np.cumsum(bad[order])[ends - 1]]
    counts = (np.arange(n_bins + 1, dtype=np.int64) * n + n_bins - 1) // n_bins
    depths = counts / n * 100
    cumulative_gains = np.interp(counts, np.r_[0, ends], captured) / captured[-1] * 100
    fig, ax = get_or_create_ax(figsize=figsize, ax=ax)
    if colors is None:
        colors = DEFAULT_COLORS

    # 绘制基线（随机模型）
    if show_baseline:
        ax.plot([0, 100], [0, 100], color=NEUTRAL_COLOR, linestyle="--", alpha=0.5, label="随机基准")

    # 绘制Gain曲线
    ax.plot(depths, cumulative_gains, color=colors[0], marker="o", lw=2, markersize=6, label="模型", **kwargs)
    ax.fill_between(depths, cumulative_gains, alpha=0.2, color=colors[0])

    # 设置图表属性
    ax.set_xlabel("累计样本占比（%）", fontsize=12)
    ax.set_ylabel("累计坏样本捕获率（%）", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlim([0, 100])
    ax.set_ylim([0, 105])

    ax.legend(loc="lower right", frameon=True)
    setup_axis_style(ax, colors, hide_top_right=True)
    apply_axis_grid(ax, alpha=0.3)

    if save:
        save_figure(fig, save, dpi=dpi)

    return fig


def confusion_matrix_plot(
    y_true: Union[pd.Series, np.ndarray],
    y_pred: Union[pd.Series, np.ndarray],
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (8, 6),
    title: str = "混淆矩阵",
    cmap: Optional[Any] = None,
    normalize: Optional[str] = None,
    show_values: bool = True,
    show_metrics: bool = True,
    save: Optional[str] = None,
    dpi: int = 240,
    sample_weight=None,
    **kwargs,
) -> plt.Figure:
    """绘制混淆矩阵热力图.

    :param dpi: 默认值为 ``240`` 。保存图片的分辨率（每英寸点数）；仅在保存图片时影响输出文件的像素尺寸
    :type dpi: int

    :param y_true: 真实标签
    :type y_true: Union[pd.Series, np.ndarray]
    :param y_pred: 预测标签
    :type y_pred: Union[pd.Series, np.ndarray]
    :param ax: 默认值为 ``None`` 。matplotlib Axes对象
    :type ax: Optional[plt.Axes]
    :param figsize: 默认值为 ``(8, 6)`` 。图像尺寸
    :type figsize: Tuple[float, float]
    :param title: 默认值为 ``'混淆矩阵'`` 。图表标题
    :type title: str
    :param cmap: 默认值为 ``None`` 。颜色映射
    :type cmap: Optional[Any]
    :param normalize: 默认值为 ``None`` 。归一化方式，None/'true'/'pred'/'all'
    :type normalize: Optional[str]
    :param show_values: 默认值为 ``True`` 。是否显示数值
    :type show_values: bool
    :param show_metrics: 默认值为 ``True`` 。是否显示评估指标
    :type show_metrics: bool
    :param save: 默认值为 ``None`` 。保存路径
    :type save: Optional[str]
    :param sample_weight: 可选非负样本权重，与样本按位置对应；默认等权。
    :param kwargs: 其他参数
    :return: matplotlib Figure对象

    **参考样例**

    >>> fig = confusion_matrix_plot(y_test, y_pred)
    >>> fig = confusion_matrix_plot(y_test, y_pred, normalize='true')
    """
    from ..models._contracts import validate_sample_weight

    weights = validate_sample_weight(sample_weight, len(y_true))
    if normalize not in (None, "true", "pred", "all"):
        raise ValueError("normalize 仅支持 None/'true'/'pred'/'all'")
    labels = np.unique(np.concatenate([np.asarray(y_true), np.asarray(y_pred)]))
    if not len(labels):
        raise ValueError("混淆矩阵需要非空标签")
    cm_counts = confusion_matrix(y_true, y_pred, labels=labels, sample_weight=weights)
    cm = cm_counts
    if normalize is not None:
        axis = {"true": 1, "pred": 0, "all": None}[normalize]
        total = cm_counts.sum(axis=axis, keepdims=True)
        cm = np.divide(cm_counts, total, out=np.zeros_like(cm_counts, dtype=float), where=total != 0)
    fig, ax = get_or_create_ax(figsize=figsize, ax=ax)
    if cmap is None:
        cmap = make_colormap("hscredit_confusion", ["#F7F8FF", DEFAULT_COLORS[0]])

    # 绘制热力图
    sns.heatmap(
        cm,
        annot=show_values,
        fmt=".2f" if normalize or weights is not None else "d",
        cmap=cmap,
        square=True,
        ax=ax,
        xticklabels=[str(label) for label in labels],
        yticklabels=[str(label) for label in labels],
        **kwargs,
    )

    ax.set_xlabel("预测标签", fontsize=12)
    ax.set_ylabel("真实标签", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    # 显示评估指标
    if show_metrics:
        accuracy = accuracy_score(y_true, y_pred, sample_weight=weights)
        if len(labels) == 2:
            tn, fp, fn, tp = cm_counts.ravel()
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        else:
            precision = precision_score(y_true, y_pred, average="macro", zero_division=0, sample_weight=weights)
            recall = recall_score(y_true, y_pred, average="macro", zero_division=0, sample_weight=weights)
            f1 = f1_score(y_true, y_pred, average="macro", zero_division=0, sample_weight=weights)

        metrics_text = f"准确率: {accuracy:.3f} | 精确率: {precision:.3f} | " f"召回率: {recall:.3f} | F1: {f1:.3f}"
        ax.set_title(f"{title}\n{metrics_text}", fontsize=12, fontweight="bold")

    if save:
        save_figure(fig, save, dpi=dpi)

    return fig


def calibration_plot(
    y_true: Union[pd.Series, np.ndarray],
    y_score: Union[pd.Series, np.ndarray],
    n_bins: int = 10,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (8, 8),
    title: str = "校准曲线",
    colors: Optional[List[str]] = None,
    show_histogram: bool = True,
    save: Optional[str] = None,
    dpi: int = 240,
    sample_weight=None,
    **kwargs,
) -> plt.Figure:
    """绘制校准曲线（可靠性图）.

    评估模型预测概率的可靠性。

    :param dpi: 默认值为 ``240`` 。保存图片的分辨率（每英寸点数）；仅在保存图片时影响输出文件的像素尺寸
    :type dpi: int

    :param y_true: 真实标签
    :type y_true: Union[pd.Series, np.ndarray]
    :param y_score: 预测概率分数
    :type y_score: Union[pd.Series, np.ndarray]
    :param n_bins: 分箱数，默认10
    :type n_bins: int
    :param ax: 默认值为 ``None`` 。matplotlib Axes对象
    :type ax: Optional[plt.Axes]
    :param figsize: 默认值为 ``(8, 8)`` 。图像尺寸
    :type figsize: Tuple[float, float]
    :param title: 默认值为 ``'校准曲线'`` 。图表标题
    :type title: str
    :param colors: 默认值为 ``None`` 。配色方案
    :type colors: Optional[List[str]]
    :param show_histogram: 默认值为 ``True`` 。是否显示样本分布直方图
    :type show_histogram: bool
    :param save: 默认值为 ``None`` 。保存路径
    :type save: Optional[str]
    :param sample_weight: 可选非负样本权重，与样本按位置对应；默认等权。
    :param kwargs: 其他参数
    :return: matplotlib Figure对象

    **参考样例**

    >>> fig = calibration_plot(y_test, model.predict_proba(X_test)[:, 1])
    """
    if colors is None:
        colors = DEFAULT_COLORS

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.ndim != 1 or y_score.ndim != 1:
        raise ValueError("y_true 和 y_score 必须是一维数组")
    if len(y_true) != len(y_score):
        raise ValueError(f"y_true 与 y_score 长度不一致: {len(y_true)} != {len(y_score)}")
    valid_mask = ~pd.isna(y_true) & ~pd.isna(y_score)
    y_true = y_true[valid_mask]
    y_score = y_score[valid_mask]
    if len(y_true) == 0:
        raise ValueError("y_true 和 y_score 没有可用的非缺失数据")
    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)) or n_bins <= 0:
        raise ValueError("n_bins 必须是正整数")

    from ..binning import UniformBinning
    from ..metrics import compute_bin_stats
    from ..models.losses.base import _validate_binary_inputs

    if sample_weight is not None:
        sample_weight = np.asarray(sample_weight)
        if sample_weight.shape != valid_mask.shape:
            raise ValueError("sample_weight 必须是一维且与标签等长")
        sample_weight = sample_weight[valid_mask]
    y_true, y_score, weights = _validate_binary_inputs(y_true, y_score, sample_weight)
    # 曲线和柱状图共享 [0,1] 上的固定切点，内部分界值进入右侧箱，1 计入最后一箱。
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    binner = UniformBinning(force_numerical=True, n_jobs=1).load({"预测概率": bin_boundaries[1:-1].tolist()})
    codes = binner.transform(pd.DataFrame({"预测概率": y_score}))["预测概率"].to_numpy(dtype=int)
    table = compute_bin_stats(codes, y_true, round_digits=False, target_type="binary" if weights is None else "amount_weighted", amount=weights)
    table = table.loc[table["样本总数"] > 0].sort_values("分箱")
    indices = table["分箱"].to_numpy(dtype=int)
    bin_counts = np.bincount(codes, weights=weights, minlength=n_bins)
    mass = np.bincount(codes, weights=y_score if weights is None else weights * y_score, minlength=n_bins)
    bin_accuracies = table["坏样本率"].to_numpy()
    mean_probabilities = mass[indices] / bin_counts[indices]
    fig, ax = get_or_create_ax(figsize=figsize, ax=ax)
    ax_hist = ax.twinx() if show_histogram else None

    # 绘制完美校准线
    ax.plot([0, 1], [0, 1], color=NEUTRAL_COLOR, linestyle="--", label="完美校准")

    # 绘制校准曲线
    brier = brier_score_loss(y_true, y_score, sample_weight=weights)
    ax.plot(mean_probabilities, bin_accuracies, "s-", color=colors[0], label=f"模型（Brier={brier:.3f}）", **kwargs)

    # 绘制样本分布直方图
    if show_histogram and ax_hist is not None:
        ax_hist.set_zorder(ax.get_zorder() - 1)
        ax.patch.set_visible(False)
        bin_centers = (bin_boundaries[:-1] + bin_boundaries[1:]) / 2
        ax_hist.bar(bin_centers, bin_counts, width=1 / n_bins, alpha=0.3, color=colors[1], edgecolor=colors[1])
        ax_hist.set_ylabel("样本数" if weights is None else "样本权重合计", fontsize=10, color=colors[1])
        ax_hist.yaxis.set_major_formatter("{x:,.0f}" if weights is None else "{x:,.4g}")
        ax_hist.tick_params(axis="y", labelcolor=colors[1])

    ax.set_xlabel("平均预测概率", fontsize=12)
    ax.set_ylabel("实际正样本率", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.legend(loc="upper left", frameon=True)

    setup_axis_style(ax, colors, hide_top_right=True)
    apply_axis_grid(ax, alpha=0.3)

    if save:
        save_figure(fig, save, dpi=dpi)

    return fig


# ==================== 评分卡相关图表 ====================


def score_dist_plot(
    df: Union[pd.DataFrame, pd.Series],
    feature: Optional[str] = None,
    target: Optional[TargetInput] = None,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (12, 6),
    title: Optional[str] = None,
    colors: Optional[List[str]] = None,
    n_bins: int = 30,
    kde: bool = True,
    show_stats: bool = True,
    save: Optional[str] = None,
    dpi: int = 240,
    **kwargs,
) -> plt.Figure:
    """绘制评分分布对比图（好/坏样本分布对比）.

    :param dpi: 默认值为 ``240`` 。保存图片的分辨率（每英寸点数）；仅在保存图片时影响输出文件的像素尺寸
    :type dpi: int

    :param df: 数据DataFrame
    :type df: Union[pd.DataFrame, pd.Series]
    :param feature: 默认值为 ``None`` 。评分列名
    :type feature: Optional[str]
    :param target: 默认值为 ``None`` 。目标变量列名，None时不区分好坏
    :type target: Optional[TargetInput]
    :param ax: 默认值为 ``None`` 。matplotlib Axes对象
    :type ax: Optional[plt.Axes]
    :param figsize: 默认值为 ``(12, 6)`` 。图像尺寸
    :type figsize: Tuple[float, float]
    :param title: 默认值为 ``None`` 。图表标题
    :type title: Optional[str]
    :param colors: 默认值为 ``None`` 。配色方案
    :type colors: Optional[List[str]]
    :param n_bins: 默认值为 ``30`` 。直方图分箱数
    :type n_bins: int
    :param kde: 默认值为 ``True`` 。是否显示核密度估计曲线
    :type kde: bool
    :param show_stats: 默认值为 ``True`` 。是否显示统计信息
    :type show_stats: bool
    :param save: 默认值为 ``None`` 。保存路径
    :type save: Optional[str]
    :param kwargs: 其他参数
    :return: matplotlib Figure对象

    **参考样例**

    >>> fig = score_dist_plot(df, 'score', 'target')
    """
    reject_legacy_target_keywords(kwargs)
    created_ax = ax is None
    fig, ax = get_or_create_ax(figsize=figsize, ax=ax)

    fontsize = kwargs.pop("fontsize", 14)
    anchor = kwargs.pop("anchor", None)
    labels = kwargs.pop("labels", ["好样本", "坏样本"])

    # 支持两种调用方式：
    # 1. score_dist_plot(df, 'score', 'target')        # 原始：df + 列名
    # 2. score_dist_plot(scores_series, targets_series)  # 简化：直接传 Series
    if isinstance(df, pd.Series):
        score_series = df.dropna() if feature is None and target is None else df
        target_series = feature if isinstance(feature, pd.Series) else None
        feature = df.name or "评分"
    else:
        if target is not None:
            score_series = df[feature]
            target_series = df[target]
        else:
            score_series = df[feature]
            target_series = None
        feature = feature or "评分"

    # 对齐好/坏样本：复用 hist_plot 的 step + probability 风格
    has_target = target_series is not None
    if has_target:
        mask = score_series.notna() & target_series.notna()
        score_series = score_series[mask]
        target_series = target_series[mask]
        target_unique = len(np.unique(target_series))
        if isinstance(labels, dict):
            hue = target_series.map(labels)
            hue_order = list(labels.values())
        else:
            hue = target_series.map({i: v for i, v in enumerate(labels)})
            hue_order = labels
        hue_order_final = hue_order[::-1]
        palette = get_series_colors(target_unique)
        sns.histplot(
            x=score_series,
            hue=hue,
            element="step",
            stat="probability",
            bins=n_bins,
            common_bins=True,
            common_norm=True,
            ax=ax,
            kde=kde,
            palette=palette,
            hue_order=hue_order_final,
            **kwargs,
        )
    else:
        score_series = score_series.dropna()
        color = colors[0] if colors else DEFAULT_COLORS[0]
        sns.histplot(
            x=score_series,
            element="step",
            stat="probability",
            bins=n_bins,
            ax=ax,
            kde=kde,
            color=color,
            **kwargs,
        )

    # 坐标轴样式（与 hist_plot 一致）
    setup_axis_style(ax)
    ax.set_xlabel(f"{feature}区间", fontsize=fontsize)
    ax.set_ylabel("样本占比", fontsize=fontsize)
    ax.yaxis.set_major_formatter(PercentFormatter(1))

    # 标题
    if title is None:
        title = f"{feature}分布情况"
    if created_ax:
        title_artist = fig.suptitle(title, fontsize=fontsize)
    else:
        title_artist = ax.set_title(title, fontsize=fontsize)

    # KS 统计信息
    if has_target and show_stats:
        from ..metrics import ks_2samps as ks_metric

        good_scores = score_series[target_series == 0]
        bad_scores = score_series[target_series == 1]
        ks_val = ks_metric(good_scores, bad_scores)
        ax.text(
            0.98,
            0.98,
            f"KS: {ks_val:.3f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=fontsize - 2,
            bbox=dict(boxstyle="square", facecolor="white", alpha=0.8),
        )

    # 图例（顶部居中，与 hist_plot 一致）
    if has_target:
        legend_anchor = 1.15 if anchor is None else anchor
        handles, legend_labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(
                handles,
                hue_order_final[: len(handles)],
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

    if created_ax:
        fig.tight_layout()
    if created_ax and has_target and anchor is None:
        _layout_top_center_legend(fig, ax.get_legend(), title=title_artist, axes=[ax])

    if save:
        save_figure(fig, save, dpi=dpi)

    return fig


def calibration_bias_plot(
    data: pd.DataFrame,
    score,
    target: Optional[TargetInput] = None,
    *,
    calibrated=None,
    overdue=None,
    dpds=None,
    overdue_operator=">",
    del_grey=False,
    handle_missing_target="drop",
    n_bins: int = 10,
    hist_bins: int = 18,
    axes=None,
    figsize=(13, 4.6),
    title="概率校准",
    colors=None,
    save=None,
    dpi: int = 240,
    return_frame: bool = False,
):
    """绘制原始坏样本概率分布，以及同一风险档内各方法相对实测坏率的偏差。

    :param data: 评估样本，每行一笔订单。
    :param score: 未校准的坏样本概率，传列名或等长一维数据。Series 按索引对齐。
    :param target: 单个评估标签，支持列名、Series、ndarray、list 或 callable，与 overdue 和 dpds 生成的逾期标签互斥。
    :param calibrated: 校准概率列名列表，或方法名到概率列／一维数据的映射。
    :param overdue: 逾期天数字段，与 dpds 配对使用。
    :param dpds: 逾期天数阈值。
    :param overdue_operator: 逾期比较符，默认严格大于。
    :param del_grey: 是否按标签口径剔除灰样本。
    :param handle_missing_target: 缺失标签处理，默认 drop。
    :param n_bins: 按原始概率等频划分的档数；相同概率保持同档，重复边界合并。
    :param hist_bins: 左侧概率直方图的分箱数。
    :param axes: 可选的同一画布上的两个 Axes，依次绘制直方图、热力图。
    :param figsize: 独立画布的宽、高（英寸）。
    :param title: 图表标题。嵌入时用作右图标题，不覆盖外部画布标题。
    :param colors: 自定义热力图色阶，从低估到高估；默认使用品牌蓝、近白和副主题红。
    :param save: 图片保存路径，格式由后缀决定。
    :param dpi: 导出图片分辨率。
    :param return_frame: 为 True 时同时返回各档的样本数、实际坏率、平均预测概率与偏差明细。
    :return: Figure，或 (Figure, DataFrame)。所有面板只使用标签和各方法概率均有效的样本。

    >>> fig = calibration_bias_plot(df, "原始概率", target="坏样本", calibrated={"Platt": "校准概率"})  # doctest: +SKIP
    """
    for name, value in (("n_bins", n_bins), ("hist_bins", hist_bins)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} 必须是正整数")
    if calibrated is None:
        calibrated = {}
    elif not isinstance(calibrated, Mapping):
        columns = [calibrated] if isinstance(calibrated, str) else calibrated
        if not isinstance(columns, (list, tuple, pd.Index)) or not all(isinstance(c, str) for c in columns):
            raise TypeError("calibrated 必须是概率列名、列名列表或方法名到概率的映射")
        if len(set(columns)) != len(columns):
            raise ValueError("校准概率列名不能重复")
        calibrated = {name: name for name in columns}
    methods = {"未校准": score}
    for name, values in calibrated.items():
        if not isinstance(name, str) or not name.strip() or name == "未校准":
            raise ValueError("校准方法名必须为非空字符串，“未校准”保留给原始概率")
        methods[name] = values

    frame, labels = bind_targets(data, target, overdue, dpds, del_grey, overdue_operator, handle_missing_target=handle_missing_target)
    if len(labels) != 1:
        raise ValueError("每张校准偏差图需要一个标签口径")
    predictions = {}
    for name, values in methods.items():
        bound, column = bind_column(frame, values, name)
        if column is None:
            raise ValueError(f"{name}缺少预测概率")
        if pd.api.types.is_complex_dtype(bound[column]) or pd.api.types.is_datetime64_any_dtype(bound[column]):
            raise ValueError(f"{name}预测概率必须为实数")
        try:
            probabilities = pd.to_numeric(bound[column], errors="raise").astype(float)
        except (ValueError, TypeError):
            raise ValueError(f"{name}预测概率必须为数值") from None
        if not probabilities.dropna().between(0, 1).all():
            raise ValueError(f"{name}预测概率必须在 [0, 1] 范围内")
        predictions[name] = probabilities
    scores = pd.DataFrame(predictions, index=frame.index)
    observed = frame[labels.columns[0]]
    valid = observed.notna() & scores.notna().all(axis=1)
    if not valid.any():
        raise ValueError("没有标签和各方法概率均有效的样本")
    observed, scores = observed[valid], scores[valid]
    raw = scores["未校准"]
    bands = pd.qcut(raw, q=n_bins, labels=False, duplicates="drop") if raw.nunique() > 1 else np.zeros(len(raw), dtype=int)
    actual = observed.groupby(bands, observed=True)
    rates, counts = actual.mean(), actual.size()
    means = scores.groupby(bands, observed=True).mean()
    gap = means.sub(rates, axis=0).mul(100)
    gap.index = pd.RangeIndex(1, len(gap) + 1, name="风险档")

    if axes is None:
        fig, (hist, heat) = _create_subplots(1, 2, figsize=figsize, width_ratios=[1, 2.5])
    else:
        if len(axes) != 2 or not all(isinstance(axis, plt.Axes) for axis in axes) or axes[0] is axes[1] or axes[0].figure is not axes[1].figure:
            raise ValueError("axes 需要同一画布上的两个不同坐标轴")
        hist, heat = axes
        fig = hist.figure
    score_dist_plot(raw.rename("原始预测概率"), ax=hist, n_bins=hist_bins, kde=False, show_stats=False, title="原始预测概率分布", fontsize=11)
    hist.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    hist.axvline(observed.mean(), color=BAD_RATE_COLOR, linestyle="--", label=f"实际坏样本率 {observed.mean():.2%}")
    hist.legend(frameon=False, fontsize=9)

    cmap = make_diverging_cmap() if colors is None else make_colormap("calibration_bias", colors)
    limit = np.abs(gap.to_numpy()).max() or 1.0
    sns.heatmap(
        gap.T,
        ax=heat,
        cmap=cmap,
        vmin=-limit,
        vmax=limit,
        cbar=False,
        annot=True,
        fmt="+.2f",
        xticklabels=[f"{i}档\n{rate:.1%}" for i, rate in zip(gap.index, rates)],
        yticklabels=True,
    )
    heat.tick_params(axis="both", labelrotation=0)
    heat.set(xlabel="原始概率从低到高 · 各档实际坏样本率", ylabel="", title="平均预测概率 − 实际坏样本率（百分点）")
    setup_axis_style(heat)
    if axes is None:
        fig.suptitle(f"{title} · 有效样本 {len(raw):,} 笔" if title else f"有效样本 {len(raw):,} 笔", fontweight="bold")
        fig.tight_layout()
    elif title:
        heat.set_title(f"{title} · 预测偏差（百分点）")
    save_figure(fig, save, dpi=dpi)
    if return_frame:
        detail = pd.concat([pd.DataFrame({"风险档": gap.index, "方法": name, "样本数": counts.to_numpy(), "实际坏样本率": rates.to_numpy(), "平均预测概率": means[name].to_numpy(), "预测偏差(百分点)": gap[name].to_numpy()}) for name in methods], ignore_index=True)
        return fig, detail
    return fig


def score_bin_plot(
    df: pd.DataFrame,
    feature: str,
    target: str,
    max_n_bins: int = 10,
    method: str = "quantile",
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (12, 6),
    title: Optional[str] = None,
    colors: Optional[List[str]] = None,
    show_table: bool = True,
    save: Optional[str] = None,
    dpi: int = 240,
    **kwargs,
) -> plt.Figure:
    """绘制评分分箱效果图（分箱区间+坏样本率）.

    使用 bin_plot（横向） + dataframe_plot 实现。

    :param dpi: 默认值为 ``240`` 。保存图片的分辨率（每英寸点数）；仅在保存图片时影响输出文件的像素尺寸
    :type dpi: int

    :param df: 数据DataFrame
    :type df: pd.DataFrame
    :param feature: 评分列名
    :type feature: str
    :param target: 目标变量列名
    :type target: str
    :param max_n_bins: 分箱数，默认10
    :type max_n_bins: int
    :param method: 默认值为 ``'quantile'`` 。分箱方式，'quantile'(等频)或'uniform'(等宽)
    :type method: str
    :param ax: 默认值为 ``None`` 。matplotlib Axes对象
    :type ax: Optional[plt.Axes]
    :param figsize: 默认值为 ``(12, 6)`` 。图像尺寸
    :type figsize: Tuple[float, float]
    :param title: 默认值为 ``None`` 。图表标题
    :type title: Optional[str]
    :param colors: 默认值为 ``None`` 。配色方案
    :type colors: Optional[List[str]]
    :param show_table: 默认值为 ``True`` 。是否显示数据表格
    :type show_table: bool
    :param save: 默认值为 ``None`` 。保存路径
    :type save: Optional[str]
    :param kwargs: 其他参数
    :return: matplotlib Figure对象

    **参考样例**

    >>> fig = score_bin_plot(df, 'score', 'target', max_n_bins=10)
    """
    reject_legacy_target_keywords(kwargs)
    # 导入需要的函数
    from .binning_plots import bin_plot, dataframe_plot

    if colors is None:
        colors = DEFAULT_COLORS
    if method not in {"quantile", "uniform"}:
        raise ValueError("method 仅支持 'quantile' 或 'uniform'")

    # 提取数据
    score_series = df[feature]
    target_series = df[target]

    # 传入 ax 时复用调用方画布；未传 ax 时按是否展示表格创建一栏或两栏布局。
    if ax is not None:
        fig_charts = ax.figure
        ax_chart = ax
        if show_table:
            from mpl_toolkits.axes_grid1 import make_axes_locatable

            ax_table = make_axes_locatable(ax_chart).append_axes("right", size="42%", pad=0.6)
        else:
            ax_table = None
    elif show_table:
        fig_charts, axes = plt.subplots(
            1,
            2,
            figsize=figsize,
            gridspec_kw={"width_ratios": [2.5, 1]},
        )
        ax_chart, ax_table = axes
    else:
        fig_charts, ax_chart = plt.subplots(figsize=figsize)
        ax_table = None

    # 统一由推荐入口 bin_plot 同时生成图形和统计表，避免两套分箱口径漂移。
    _, bin_stats = bin_plot(
        score_series,
        target=target_series,
        desc=title or f"{feature}分箱",
        figsize=(figsize[0] * 0.65, figsize[1]),
        colors=colors,
        ax=ax_chart,
        orientation="horizontal",
        max_n_bins=max_n_bins,
        method=method,
        show_data_points=True,
        show_overall_bad_rate=True,
        result=True,
        save=None,
    )

    # 2) dataframe_plot 显示分箱统计表
    if show_table and ax_table is not None:
        label_col = "分箱标签" if "分箱标签" in bin_stats.columns else "分箱"
        table_df = bin_stats[[label_col, "样本总数", "坏样本数", "坏样本率"]].copy()
        table_df.columns = ["评分区间", "样本总数", "坏样本数", "坏样本率"]
        table_df["坏样本率"] = table_df["坏样本率"].apply(lambda x: f"{x:.2%}")

        ax_table.axis("off")
        dataframe_plot(
            table_df,
            row_height=0.35,
            fontsize=10,
            header_color=colors[0],
            ax=ax_table,
            save=None,
        )
    fig_charts.tight_layout()

    if save:
        save_figure(fig_charts, save, dpi=dpi)

    return fig_charts


# ==================== 风控策略相关图表 ====================


def threshold_analysis_plot(
    y_true: Union[pd.Series, np.ndarray],
    y_score: Union[pd.Series, np.ndarray],
    thresholds: Optional[np.ndarray] = None,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (12, 8),
    title: str = "决策阈值分析",
    colors: Optional[List[str]] = None,
    metrics: Sequence[str] = ("precision", "recall", "f1", "approval_rate"),
    save: Optional[str] = None,
    dpi: int = 240,
    sample_weight=None,
    **kwargs,
) -> plt.Figure:
    """绘制决策阈值分析图.

    展示不同阈值下的各项评估指标，帮助选择最优决策阈值。

    :param dpi: 默认值为 ``240`` 。保存图片的分辨率（每英寸点数）；仅在保存图片时影响输出文件的像素尺寸
    :type dpi: int

    :param y_true: 真实标签
    :type y_true: Union[pd.Series, np.ndarray]
    :param y_score: 预测概率分数
    :type y_score: Union[pd.Series, np.ndarray]
    :param thresholds: 默认值为 ``None`` 。阈值数组，None时自动生成
    :type thresholds: Optional[np.ndarray]
    :param ax: 默认值为 ``None`` 。matplotlib Axes对象
    :type ax: Optional[plt.Axes]
    :param figsize: 默认值为 ``(12, 8)`` 。图像尺寸
    :type figsize: Tuple[float, float]
    :param title: 默认值为 ``'决策阈值分析'`` 。图表标题
    :type title: str
    :param colors: 默认值为 ``None`` 。配色方案
    :type colors: Optional[List[str]]
    :param metrics: 默认值为 ``['precision', 'recall', 'f1', 'approval_rate']`` 。要显示的指标列表。坏样本概率小于阈值时通过，大于等于阈值时拒绝
    :type metrics: List[str]
    :param save: 默认值为 ``None`` 。保存路径
    :type save: Optional[str]
    :param sample_weight: 可选非负样本权重，与样本按位置对应；默认等权。
    :param kwargs: 其他参数
    :return: matplotlib Figure对象

    **参考样例**

    >>> fig = threshold_analysis_plot(y_test, y_score)
    """
    from ..models.losses.base import _validate_binary_inputs

    y_true, y_score, weights = _validate_binary_inputs(y_true, y_score, sample_weight)
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 99)
    thresholds = np.asarray(thresholds, dtype=float)
    if thresholds.ndim != 1 or not len(thresholds) or not np.isfinite(thresholds).all() or np.any((thresholds < 0) | (thresholds > 1)):
        raise ValueError("阈值必须是 [0, 1] 内非空的一维有限数组")
    metric_labels = {"precision": "精确率", "recall": "召回率", "f1": "F1", "approval_rate": "通过率", "specificity": "特异度", "accuracy": "准确率"}
    metrics = [metrics] if isinstance(metrics, str) else list(metrics)
    if not metrics or any(metric not in metric_labels for metric in metrics):
        raise ValueError(f"阈值分析指标不能为空且须属于 {list(metric_labels)}")

    # 坏样本概率达到阈值即拒绝。按类别一次排序，支持单类窗口和任意阈值顺序。
    weights = np.ones(len(y_true)) if weights is None else weights

    def split_mass(label):
        mask = y_true == label
        scores = y_score[mask]
        order = np.argsort(scores)
        cumulative = np.r_[0.0, np.cumsum(weights[mask][order])]
        passed = cumulative[np.searchsorted(scores[order], thresholds, side="left")]
        return passed, cumulative[-1] - passed

    def ratio(num, den):
        return np.divide(num, den, out=np.zeros_like(thresholds), where=den > 0)

    tn, fp = split_mass(0)
    fn, tp = split_mass(1)
    total = tn + fp + fn + tp
    results = {
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "approval_rate": (tn + fn) / total,
        "specificity": ratio(tn, tn + fp),
        "accuracy": (tp + tn) / total,
    }
    fig, ax = get_or_create_ax(figsize=figsize, ax=ax)
    if colors is None:
        colors = get_series_colors(len(metrics))
    for i, metric in enumerate(metrics):
        style = {"lw": 2, "color": colors[i % len(colors)], "label": metric_labels[metric]}
        if metric == "approval_rate":
            style["linestyle"] = "--"
        ax.plot(thresholds, results[metric], **{**style, **kwargs})

    ax.set_xlabel("坏样本概率阈值", fontsize=12)
    ax.set_ylabel("指标值", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])

    ax.legend(loc="best", frameon=True)
    setup_axis_style(ax, colors, hide_top_right=True)
    apply_axis_grid(ax, alpha=0.3)

    if save:
        save_figure(fig, save, dpi=dpi)

    return fig


def strategy_compare_plot(
    strategies: List[Dict[str, Any]],
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (12, 8),
    title: str = "Strategy Comparison",
    colors: Optional[List[str]] = None,
    metrics: List[str] = ["approval_rate", "bad_rate", "ks"],
    save: Optional[str] = None,
    dpi: int = 240,
    **kwargs,
) -> plt.Figure:
    """绘制多策略效果对比图.

    :param dpi: 默认值为 ``240`` 。保存图片的分辨率（每英寸点数）；仅在保存图片时影响输出文件的像素尺寸
    :type dpi: int

    :param strategies: 策略列表，每项为包含策略指标的字典
        例如: [{'name': '策略A', 'approval_rate': 0.8, 'bad_rate': 0.05, 'ks': 0.45}, ...]

    :type strategies: List[Dict[str, Any]]
    :param ax: 默认值为 ``None`` 。matplotlib Axes对象
    :type ax: Optional[plt.Axes]
    :param figsize: 默认值为 ``(12, 8)`` 。图像尺寸
    :type figsize: Tuple[float, float]
    :param title: 默认值为 ``'Strategy Comparison'`` 。图表标题
    :type title: str
    :param colors: 默认值为 ``None`` 。配色方案
    :type colors: Optional[List[str]]
    :param metrics: 默认值为 ``['approval_rate', 'bad_rate', 'ks']`` 。要对比的指标
    :type metrics: List[str]
    :param save: 默认值为 ``None`` 。保存路径
    :type save: Optional[str]
    :param kwargs: 其他参数
    :return: matplotlib Figure对象

    **参考样例**

    >>> strategies = [
    ...     {'name': 'Current', 'approval_rate': 0.75, 'bad_rate': 0.08, 'ks': 0.40},
    ...     {'name': 'New', 'approval_rate': 0.80, 'bad_rate': 0.06, 'ks': 0.50}
    ... ]
    >>> fig = strategy_compare_plot(strategies)
    """
    fig, ax = get_or_create_ax(figsize=figsize, ax=ax)

    strategy_names = [s["name"] for s in strategies]
    n_strategies = len(strategy_names)
    n_metrics = len(metrics)
    if colors is None:
        colors = get_series_colors(n_strategies)

    # 设置柱状图位置
    x = np.arange(n_metrics)
    width = 0.8 / n_strategies

    # 绘制每组策略的柱状图
    for i, strategy in enumerate(strategies):
        values = [strategy.get(m, 0) for m in metrics]
        offset = (i - n_strategies / 2 + 0.5) * width
        ax.bar(x + offset, values, width, label=strategy["name"], color=colors[i % len(colors)], alpha=0.8)

    # 设置标签
    metric_labels = {
        "approval_rate": "Approval Rate",
        "bad_rate": "Bad Rate",
        "ks": "KS Statistic",
        "auc": "AUC",
        "iv": "IV",
        "precision": "Precision",
        "recall": "Recall",
    }

    ax.set_ylabel("Value", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([metric_labels.get(m, m) for m in metrics], rotation=45, ha="right")
    ax.legend(loc="best", frameon=True)

    setup_axis_style(ax, colors, hide_top_right=True)
    apply_axis_grid(ax, alpha=0.3, axis="y")

    # 添加数值标签
    for i, strategy in enumerate(strategies):
        values = [strategy.get(m, 0) for m in metrics]
        offset = (i - n_strategies / 2 + 0.5) * width
        for j, v in enumerate(values):
            ax.text(j + offset, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    if save:
        save_figure(fig, save, dpi=dpi)

    return fig


def vintage_plot(
    df: pd.DataFrame,
    mob_col: str,
    target: str,
    vintage_col: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (14, 8),
    title: Optional[str] = None,
    colors: Optional[List[str]] = None,
    max_mob: Optional[int] = None,
    show_heatmap: bool = False,
    save: Optional[str] = None,
    dpi: int = 240,
    **kwargs,
) -> plt.Figure:
    """绘制Vintage账龄曲线图.

    展示不同放款月份的资产在不同账龄(MOB)时的逾期率表现。

    :param dpi: 默认值为 ``240`` 。保存图片的分辨率（每英寸点数）；仅在保存图片时影响输出文件的像素尺寸
    :type dpi: int

    :param df: 数据DataFrame
    :type df: pd.DataFrame
    :param mob_col: MOB（账龄）列名
    :type mob_col: str
    :param target: 目标变量列名（逾期标识）
    :type target: str
    :param vintage_col: 默认值为 ``None`` 。放款月份/批次列名，None时不区分批次
    :type vintage_col: Optional[str]
    :param ax: 默认值为 ``None`` 。matplotlib Axes对象
    :type ax: Optional[plt.Axes]
    :param figsize: 默认值为 ``(14, 8)`` 。图像尺寸
    :type figsize: Tuple[float, float]
    :param title: 默认值为 ``None`` 。图表标题
    :type title: Optional[str]
    :param colors: 默认值为 ``None`` 。配色方案
    :type colors: Optional[List[str]]
    :param max_mob: 默认值为 ``None`` 。最大MOB显示值
    :type max_mob: Optional[int]
    :param show_heatmap: 默认值为 ``False`` 。是否同时显示热力图
    :type show_heatmap: bool
    :param save: 默认值为 ``None`` 。保存路径
    :type save: Optional[str]
    :param kwargs: 其他参数
    :return: matplotlib Figure对象

    **参考样例**

    >>> fig = vintage_plot(df, 'mob', 'ever_dpd30', 'issue_month')
    """
    reject_legacy_target_keywords(kwargs)
    # 创建透视表
    if vintage_col:
        vintage_data = df.groupby([vintage_col, mob_col])[target].mean().reset_index()
        vintage_pivot = vintage_data.pivot(index=vintage_col, columns=mob_col, values=target)
    else:
        # 不区分批次，计算整体
        vintage_overall = df.groupby(mob_col)[target].mean()
        vintage_pivot = vintage_overall.to_frame().T
        vintage_pivot.index = ["Overall"]
    if colors is None:
        colors = get_series_colors(len(vintage_pivot))

    # 限制最大MOB
    if max_mob:
        mob_cols = [c for c in vintage_pivot.columns if c <= max_mob]
        vintage_pivot = vintage_pivot[mob_cols]

    # 创建图表：传入ax时复用该ax绘制曲线，热力图作为附加面板挂载在同一figure上，
    # 而不是整体重新plt.subplots()丢弃调用方传入的ax
    if ax is not None:
        ax_line = ax
        fig = ax_line.get_figure()
        if show_heatmap:
            from mpl_toolkits.axes_grid1 import make_axes_locatable

            ax_heat = make_axes_locatable(ax_line).append_axes("right", size="40%", pad=0.8)
    elif show_heatmap:
        fig, (ax_line, ax_heat) = plt.subplots(1, 2, figsize=figsize, gridspec_kw={"width_ratios": [2, 1]})
    else:
        fig, ax_line = get_or_create_ax(figsize=figsize, ax=ax)

    # 绘制曲线
    mob_values = vintage_pivot.columns.values

    for i, (vintage, row) in enumerate(vintage_pivot.iterrows()):
        color = colors[i % len(colors)]
        ax_line.plot(mob_values, row.values * 100, "o-", label=str(vintage), color=color, lw=2, markersize=4)

    ax_line.set_xlabel("Month on Book (MOB)", fontsize=12)
    ax_line.set_ylabel("Bad Rate (%)", fontsize=12)

    if title is None:
        title = "Vintage Analysis"
    ax_line.set_title(title, fontsize=14, fontweight="bold")

    ax_line.legend(loc="upper left", frameon=True, title="Vintage")
    setup_axis_style(ax_line, colors, hide_top_right=True)
    apply_axis_grid(ax_line, alpha=0.3)

    # 绘制热力图
    if show_heatmap:
        sns.heatmap(
            vintage_pivot * 100,
            annot=True,
            fmt=".2f",
            cmap=make_risk_cmap("hscredit_vintage"),
            ax=ax_heat,
            cbar_kws={"label": "Bad Rate (%)"},
        )
        ax_heat.set_title("Vintage Heatmap", fontsize=12, fontweight="bold")
        ax_heat.set_xlabel("MOB", fontsize=10)
        ax_heat.set_ylabel("Vintage", fontsize=10)

    if save:
        save_figure(fig, save, dpi=dpi)

    return fig


def feature_importance_plot(
    features: List[str],
    importance: Union[List[float], np.ndarray],
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (10, 8),
    title: str = "Feature Importance",
    colors: Optional[List[str]] = None,
    top_n: Optional[int] = 20,
    orientation: str = "horizontal",
    show_values: bool = True,
    save: Optional[str] = None,
    dpi: int = 240,
    **kwargs,
) -> plt.Figure:
    """绘制特征重要性图.

    :param dpi: 默认值为 ``240`` 。保存图片的分辨率（每英寸点数）；仅在保存图片时影响输出文件的像素尺寸
    :type dpi: int

    :param features: 特征名称列表
    :type features: List[str]
    :param importance: 特征重要性值列表
    :type importance: Union[List[float], np.ndarray]
    :param ax: 默认值为 ``None`` 。matplotlib Axes对象
    :type ax: Optional[plt.Axes]
    :param figsize: 默认值为 ``(10, 8)`` 。图像尺寸
    :type figsize: Tuple[float, float]
    :param title: 默认值为 ``'Feature Importance'`` 。图表标题
    :type title: str
    :param colors: 默认值为 ``None`` 。配色方案
    :type colors: Optional[List[str]]
    :param top_n: 默认值为 ``20`` 。显示前N个特征，None时显示全部
    :type top_n: Optional[int]
    :param orientation: 默认值为 ``'horizontal'`` 。是否水平显示
    :type orientation: str
    :param show_values: 默认值为 ``True`` 。是否显示数值
    :type show_values: bool
    :param save: 默认值为 ``None`` 。保存路径
    :type save: Optional[str]
    :param kwargs: 其他参数
    :return: matplotlib Figure对象

    **参考样例**

    >>> features = ['age', 'income', 'score', ...]
    >>> importance = model.feature_importances_
    >>> fig = feature_importance_plot(features, importance, top_n=15)
    """
    if orientation not in ("horizontal", "vertical"):
        raise ValueError("orientation 必须是 horizontal 或 vertical")
    fig, ax = get_or_create_ax(figsize=figsize, ax=ax)

    if colors is None:
        colors = DEFAULT_COLORS

    # 排序并选择Top N
    sorted_indices = np.argsort(importance)[::-1]
    if top_n:
        sorted_indices = sorted_indices[:top_n]

    sorted_features = [features[i] for i in sorted_indices]
    sorted_importance = [importance[i] for i in sorted_indices]

    # 绘制
    if orientation == "horizontal":
        y_pos = np.arange(len(sorted_features))
        bars = ax.barh(y_pos, sorted_importance, color=colors[0], alpha=0.8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sorted_features)
        ax.invert_yaxis()  # 最高重要性在顶部
        ax.set_xlabel("Importance", fontsize=12)
    else:
        x_pos = np.arange(len(sorted_features))
        bars = ax.bar(x_pos, sorted_importance, color=colors[0], alpha=0.8)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(sorted_features, rotation=45, ha="right")
        ax.set_ylabel("Importance", fontsize=12)

    ax.set_title(title, fontsize=14, fontweight="bold")

    # 添加数值标签
    if show_values:
        for bar, val in zip(bars, sorted_importance):
            if orientation == "horizontal":
                ax.text(
                    val + 0.01 * max(sorted_importance),
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:.3f}",
                    va="center",
                    fontsize=9,
                )
            else:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 0.01 * max(sorted_importance),
                    f"{val:.3f}",
                    ha="center",
                    fontsize=9,
                )

    setup_axis_style(ax, colors, hide_top_right=True)
    apply_axis_grid(ax, alpha=0.3, axis="x" if orientation == "horizontal" else "y")

    if save:
        save_figure(fig, save, dpi=dpi)

    return fig


@analysis_inputs("df", roles=("date",))
def approval_rate_trend_plot(
    df: pd.DataFrame,
    date: str,
    decision_col: Optional[str] = None,
    score_col: Optional[str] = None,
    threshold: Optional[float] = None,
    freq: str = "M",
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (14, 6),
    title: Optional[str] = None,
    colors: Optional[List[str]] = None,
    show_bad_rate: bool = True,
    target: Optional[TargetInput] = None,
    save: Optional[str] = None,
    dpi: int = 240,
    **kwargs,
) -> plt.Figure:
    """绘制审批通过率趋势图.

    :param dpi: 默认值为 ``240`` 。保存图片的分辨率（每英寸点数）；仅在保存图片时影响输出文件的像素尺寸
    :type dpi: int

    :param df: 数据DataFrame
    :type df: pd.DataFrame
    :param date: 日期列名
    :type date: str
    :param decision_col: 默认值为 ``None`` 。决策结果列名（通过/拒绝），None时使用score_col+threshold
    :type decision_col: Optional[str]
    :param score_col: 默认值为 ``None`` 。评分列名（用于计算通过/拒绝）
    :type score_col: Optional[str]
    :param threshold: 默认值为 ``None`` 。通过阈值（分数>=threshold为通过）
    :type threshold: Optional[float]
    :param freq: 默认值为 ``'M'`` 。时间频率，'D'/'W'/'M'/'Q'
    :type freq: str
    :param ax: 默认值为 ``None`` 。matplotlib Axes对象
    :type ax: Optional[plt.Axes]
    :param figsize: 默认值为 ``(14, 6)`` 。图像尺寸
    :type figsize: Tuple[float, float]
    :param title: 默认值为 ``None`` 。图表标题
    :type title: Optional[str]
    :param colors: 默认值为 ``None`` 。配色方案
    :type colors: Optional[List[str]]
    :param show_bad_rate: 默认值为 ``True`` 。是否同时显示逾期率趋势
    :type show_bad_rate: bool
    :param target: 默认值为 ``None`` 。目标变量列名（show_bad_rate=True时需要）
    :type target: Optional[TargetInput]
    :param save: 默认值为 ``None`` 。保存路径
    :type save: Optional[str]
    :param kwargs: 其他参数
    :return: matplotlib Figure对象

    **参考样例**

    >>> fig = approval_rate_trend_plot(df, 'apply_date', decision_col='is_approved')
    >>> fig = approval_rate_trend_plot(df, 'apply_date', score_col='score', threshold=500)
    """
    reject_legacy_target_keywords(kwargs)
    df = df.copy()
    fig, ax = get_or_create_ax(figsize=figsize, ax=ax)

    if colors is None:
        colors = DEFAULT_COLORS

    # 确保日期格式正确
    df[date] = pd.to_datetime(df[date])

    # 计算通过标识
    if decision_col:
        df["_approved"] = df[decision_col]
    elif score_col and threshold is not None:
        df["_approved"] = (df[score_col] >= threshold).astype(int)
    else:
        raise ValueError("必须提供decision_col或(score_col+threshold)")

    # 按时间聚合
    df["_period"] = date_groups(df[date], freq, timestamps=True)

    # 仅当提供 target 时才聚合逾期率，避免对 None 列聚合导致 KeyError
    agg_spec = {"_approved": ["count", "sum", "mean"]}
    if target:
        agg_spec[target] = "mean"
    trend_data = df.groupby("_period").agg(agg_spec).reset_index()

    if target:
        trend_data.columns = ["period", "total", "approved_count", "approval_rate", "bad_rate"]
    else:
        trend_data.columns = ["period", "total", "approved_count", "approval_rate"]
    trend_data["period"] = pd.to_datetime(trend_data["period"])

    # 绘制审批率
    ax.plot(
        trend_data["period"],
        trend_data["approval_rate"] * 100,
        "o-",
        color=colors[0],
        lw=2,
        markersize=4,
        label="Approval Rate",
    )
    ax.fill_between(trend_data["period"], trend_data["approval_rate"] * 100, alpha=0.2, color=colors[0])

    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Approval Rate (%)", fontsize=12, color=colors[0])
    ax.tick_params(axis="y", labelcolor=colors[0])
    ax.yaxis.set_major_formatter(PercentFormatter())

    # 绘制逾期率（双轴）
    if show_bad_rate and target:
        ax2 = ax.twinx()
        ax2.plot(
            trend_data["period"],
            trend_data["bad_rate"] * 100,
            "s-",
            color=BAD_RATE_COLOR,
            lw=2,
            markersize=4,
            label="Bad Rate",
        )
        ax2.set_ylabel("Bad Rate (%)", fontsize=12, color=BAD_RATE_COLOR)
        ax2.tick_params(axis="y", labelcolor=BAD_RATE_COLOR)
        ax2.yaxis.set_major_formatter(PercentFormatter())

    if title is None:
        title = "Approval Rate Trend"
    ax.set_title(title, fontsize=14, fontweight="bold")

    # 合并图例
    lines1, labels1 = ax.get_legend_handles_labels()
    if show_bad_rate and target:
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="best", frameon=True)
    else:
        ax.legend(loc="best", frameon=True)

    setup_axis_style(ax, colors)
    apply_axis_grid(ax, alpha=0.3)

    # 清理临时列
    df.drop(columns=["_approved", "_period"], inplace=True, errors="ignore")

    if save:
        save_figure(fig, save, dpi=dpi)

    return fig


@analysis_inputs("df", roles=("date", "group"))
def bad_rate_trend_plot(
    df: pd.DataFrame,
    date: str,
    target: Optional[TargetInput] = None,
    overdue: Optional[Union[str, List[str]]] = None,
    dpds: Optional[Union[int, List[int]]] = None,
    del_grey: bool = False,
    group: Optional[str] = None,
    freq: str = "M",
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (14, 6),
    title: Optional[str] = None,
    colors: Optional[List[str]] = None,
    show_sample_count: bool = True,
    save: Optional[str] = None,
    *,
    overdue_operator: str = ">",
    dpi: int = 240,
    handle_missing_target="drop",
    **kwargs,
) -> plt.Figure:
    """绘制坏样本率趋势图（支持分维度和多逾期标签展示）.

    :param dpi: 默认值为 ``240`` 。保存图片的分辨率（每英寸点数）；仅在保存图片时影响输出文件的像素尺寸
    :type dpi: int

    :param df: 数据DataFrame
    :type df: pd.DataFrame
    :param date: 日期列名
    :type date: str
    :param target: 默认值为 ``None`` 。支持列名、一维 Series/ndarray/list、callable，
        或 ``{标签名: 标签数据或 callable}``；与 ``overdue+dpds`` 互斥。
        callable 接收当前完整 DataFrame；Series 按索引对齐，数组和列表按行位置对应。
    :type target: Optional[TargetInput]
    :param overdue: 默认值为 ``None`` 。逾期天数字段名或字段名序列；与 ``dpds`` 必须同时传入，
        与 ``target`` 互斥，标签方向由 ``overdue_operator`` 控制。
    :type overdue: Optional[Union[str, List[str]]]
    :param dpds: 默认值为 ``None`` 。逾期阈值标量或非空序列，支持整数或小数；
        必须与 ``overdue`` 同时传入。按 ``overdue × dpds`` 组合生成标签。
    :type dpds: Optional[Union[int, List[int]]]
    :param del_grey: 是否逐标签剔除灰客户。``target`` 模式剔除非 0/1 的非缺失值；缺失由 handle_missing_target 独立处理；
        逾期模式下 ``>`` 剔除 ``(0, DPD]``，``>=`` 剔除 ``(0, DPD)``，
        ``<``、``<=`` 不设置灰区。各标签独立计算有效样本分母。
        默认 False；显式标签中非 0/1 值按 0 计算，逾期标签按比较结果计算。
    :type del_grey: bool
    :param group: 默认值为 ``None`` 。维度列名（如客户等级），None时不分维度
    :type group: Optional[str]
    :param freq: 默认值为 ``'M'`` 。时间频率，'D'/'W'/'M'/'Q'
    :type freq: str
    :param ax: 默认值为 ``None`` 。matplotlib Axes对象
    :type ax: Optional[plt.Axes]
    :param figsize: 默认值为 ``(14, 6)`` 。图像尺寸
    :type figsize: Tuple[float, float]
    :param title: 默认值为 ``None`` 。图表标题
    :type title: Optional[str]
    :param colors: 默认值为 ``None`` 。配色方案
    :type colors: Optional[List[str]]
    :param show_sample_count: 默认值为 ``True`` 。是否显示样本数柱状图
    :type show_sample_count: bool
    :param save: 默认值为 ``None`` 。保存路径
    :type save: Optional[str]
    :param kwargs: 其他参数
    :return: matplotlib Figure对象

    **参考样例**

    >>> fig = bad_rate_trend_plot(df, 'apply_date', target='target')
    >>> fig = bad_rate_trend_plot(df, 'apply_date', overdue='MOB1', dpds=[7, 30])

    :param overdue_operator: 逾期标签比较符，支持 ``>`` 、 ``>=`` 、 ``<`` 、 ``<=`` ，默认 ``>`` 。
        满足比较条件记为坏样本(1)，否则为好样本(0)。
        ``del_grey=True`` 时， ``>`` 剔除 ``(0, dpd]`` ， ``>=`` 剔除 ``(0, dpd)`` ；
        ``<`` 和 ``<=`` 暂无灰客户，保留参数但不剔除样本。

    :type overdue_operator: str

    :param handle_missing_target: 缺失标签策略，默认 drop 剔除；positive 归为正样本，negative 归为负样本，raise 报错。与 del_grey 独立。
    """
    reject_legacy_target_keywords(kwargs)
    df, targets = bind_targets(
        df,
        target,
        overdue,
        dpds,
        del_grey,
        overdue_operator,
        handle_missing_target=handle_missing_target,
    )
    using_overdue = targets.mode == "overdue"
    target_groups = {}
    for name, definition in zip(targets.names(), targets.labels):
        partition_data = definition.overdue if using_overdue else "标签"
        target_groups.setdefault(partition_data, []).append((name, df[definition.column]))

    all_targets = [(target_label, target_values) for grouped_targets in target_groups.values() for target_label, target_values in grouped_targets]

    # 传入ax时复用该ax绘制主曲线，样本数柱状图作为附加面板挂载在同一figure上，
    # 而不是整体重新plt.subplots()丢弃调用方传入的ax
    if ax is not None:
        ax_line = ax
        fig = ax_line.get_figure()
        if show_sample_count:
            panel_position = ax_line.get_position().frozen()
            panel_gap = min(0.02, panel_position.height * 0.05)
            available_height = panel_position.height - panel_gap
            bar_height = available_height / 4.0
            line_height = available_height * 3.0 / 4.0
            ax_bar = fig.add_axes(
                [panel_position.x0, panel_position.y0, panel_position.width, bar_height],
                sharex=ax_line,
            )
            ax_line.set_position(
                [
                    panel_position.x0,
                    panel_position.y0 + bar_height + panel_gap,
                    panel_position.width,
                    line_height,
                ]
            )
    elif show_sample_count:
        fig, (ax_line, ax_bar) = plt.subplots(2, 1, figsize=figsize, sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.1})
    else:
        fig, ax_line = get_or_create_ax(figsize=figsize, ax=ax)

    # 日期先转为周期，再用离散位置绘制；刻度只来自真实分组，不交给日期定位器补点。
    if date not in df.columns:
        raise ValueError(f"数据集缺少日期列: {date}")
    df[date] = pd.to_datetime(df[date])
    df["_period"] = date_groups(df[date], freq)
    periods = sorted(df["_period"].dropna().unique())
    positions = np.arange(len(periods))

    if colors is not None and not colors:
        raise ValueError("colors 至少需要包含一种颜色")

    def _unique_series_palette(requested_colors, required_count):
        palette = []
        normalized_colors = set()
        fallback_colors = [BAD_RATE_COLOR, *get_series_colors(required_count + 1)]
        for color in [*requested_colors, *fallback_colors]:
            normalized = to_hex(color).lower()
            if normalized in normalized_colors:
                continue
            palette.append(color)
            normalized_colors.add(normalized)
            if len(palette) >= required_count:
                return palette

        risk_cmap = make_risk_cmap()
        for position in np.linspace(0.0, 1.0, max(required_count * 2, 2)):
            color = to_hex(risk_cmap(position))
            normalized = color.lower()
            if normalized in normalized_colors:
                continue
            palette.append(color)
            normalized_colors.add(normalized)
            if len(palette) >= required_count:
                break
        return palette

    requested_series_colors = [BAD_RATE_COLOR, *get_series_colors(len(all_targets) + 1)] if colors is None else list(colors)
    series_colors = _unique_series_palette(requested_series_colors, len(all_targets))

    dimensions = None
    dimension_series_colors = None
    if group:
        if group not in df.columns:
            raise ValueError(f"数据集缺少维度列: {group}")
        dimensions = list(pd.unique(df[group].dropna()))
        required_dimension_colors = len(all_targets) * len(dimensions)
        requested_dimension_colors = get_series_colors(required_dimension_colors) if colors is None else list(colors)
        dimension_series_colors = _unique_series_palette(
            requested_dimension_colors,
            required_dimension_colors,
        )

    rate_axes = []
    line_handles = []
    line_labels = []
    line_styles = ["-", "--", "-.", ":"]
    target_index = 0
    for axis_index, (axis_label, grouped_targets) in enumerate(target_groups.items()):
        rate_ax = ax_line if axis_index == 0 else ax_line.twinx()
        if axis_index > 0:
            rate_ax.spines["right"].set_position(("outward", 52 * (axis_index - 1)))
        rate_axes.append(rate_ax)
        axis_color = series_colors[target_index % len(series_colors)]

        for target_label, target_values in grouped_targets:
            color = series_colors[target_index % len(series_colors)]
            working = pd.DataFrame(
                {
                    "_period": df["_period"],
                    "_target": target_values,
                },
                index=df.index,
            )
            if group:
                working["_dimension"] = df[group]
                for dimension_index, dimension in enumerate(dimensions):
                    dimension_rates = working[working["_dimension"] == dimension].groupby("_period", observed=False)["_target"].mean().reindex(periods)
                    legend_label = str(dimension) if not using_overdue and len(all_targets) == 1 else f"{target_label} · {dimension}"
                    color_index = target_index * len(dimensions) + dimension_index
                    line_color = dimension_series_colors[color_index % len(dimension_series_colors)]
                    (line,) = rate_ax.plot(
                        positions,
                        dimension_rates.to_numpy(dtype=float),
                        marker="o",
                        linestyle=line_styles[dimension_index % len(line_styles)],
                        color=line_color,
                        lw=2,
                        markersize=4,
                        label=legend_label,
                    )
                    line_handles.append(line)
                    line_labels.append(legend_label)
            else:
                bad_rates = working.groupby("_period", observed=False)["_target"].mean().reindex(periods)
                (line,) = rate_ax.plot(
                    positions,
                    bad_rates.to_numpy(dtype=float),
                    "o-",
                    color=color,
                    lw=2,
                    markersize=4,
                    label=(target_label if using_overdue or len(all_targets) > 1 else "坏样本率"),
                )
                line_handles.append(line)
                line_labels.append(line.get_label())
                if len(all_targets) == 1:
                    rate_ax.fill_between(
                        positions,
                        bad_rates.to_numpy(dtype=float),
                        alpha=0.12,
                        color=color,
                    )
            target_index += 1

        rate_ax.set_ylabel(
            f"{axis_label} 坏样本率" if using_overdue else "坏样本率",
            fontsize=12,
            color=axis_color,
        )
        rate_ax.tick_params(axis="y", colors=axis_color)
        rate_ax.yaxis.set_major_formatter(PercentFormatter(1.0))

        if axis_index == 0:
            setup_axis_style(rate_ax, [axis_color], hide_top_right=True)
        else:
            rate_ax.spines["top"].set_visible(False)
            rate_ax.spines["bottom"].set_visible(False)
            rate_ax.spines["left"].set_visible(False)
            rate_ax.spines["right"].set_color(axis_color)
            rate_ax.tick_params(axis="x", bottom=False, labelbottom=False)
        rate_ax.set_axisbelow(True)
        rate_ax.grid(False)

    # 多坐标轴必须共享同一自适应百分比范围，否则成比例的序列会被各自缩放成完全重合的像素轨迹。
    if len(rate_axes) > 1:
        plotted_rates = np.concatenate([np.asarray(line.get_ydata(), dtype=float) for rate_ax in rate_axes for line in rate_ax.lines])
        finite_rates = plotted_rates[np.isfinite(plotted_rates)]
        if finite_rates.size:
            rate_min = float(finite_rates.min())
            rate_max = float(finite_rates.max())
            rate_span = rate_max - rate_min
            padding = max(rate_span * 0.08, 0.01)
            lower_limit = max(0.0, rate_min - padding)
            upper_limit = min(1.0, rate_max + padding)
            if upper_limit <= lower_limit:
                upper_limit = min(1.0, lower_limit + 0.05)
                lower_limit = max(0.0, upper_limit - 0.05)
            for rate_ax in rate_axes:
                rate_ax.set_ylim(lower_limit, upper_limit)

    if title is None:
        title = "坏样本率趋势" + (f"（按{group}）" if group else "")
    title_artist = fig.suptitle(title, fontsize=14, fontweight="bold")
    max_legend_columns = max(1, int(fig.get_figwidth() // 2.2))
    legend = fig.legend(
        line_handles,
        line_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=min(len(line_labels), max_legend_columns),
        frameon=False,
    )
    apply_axis_grid(ax_line, axis="y", alpha=0.3, linestyle="--")

    # 绘制样本数柱状图
    if show_sample_count:
        sample_counts = df.groupby("_period", observed=False).size().reindex(periods, fill_value=0)
        bar_color = DEFAULT_COLORS[0]
        ax_bar.bar(positions, sample_counts.to_numpy(), width=0.65, alpha=0.6, color=bar_color)
        ax_bar.set_ylabel("样本数", fontsize=10)
        ax_bar.set_xlabel("日期", fontsize=12)
        setup_axis_style(ax_bar, [bar_color], hide_top_right=True)
        ax_bar.set_axisbelow(True)
        apply_axis_grid(ax_bar, axis="y", alpha=0.3, linestyle="--")
    else:
        ax_line.set_xlabel("日期", fontsize=12)

    tick_axis = ax_bar if show_sample_count else ax_line
    tick_axis.set_xticks(positions)
    tick_axis.set_xticklabels([str(period) for period in periods])
    tick_axis.tick_params(axis="x", labelrotation=30)
    for label in tick_axis.get_xticklabels():
        label.set_horizontalalignment("right")
    if show_sample_count:
        for rate_ax in rate_axes:
            rate_ax.tick_params(axis="x", bottom=False, labelbottom=False)

    x_limits = (-0.5, len(periods) - 0.5) if periods else (-0.5, 0.5)
    for rate_ax in rate_axes:
        rate_ax.set_xlim(x_limits)
    if show_sample_count:
        ax_bar.set_xlim(x_limits)

    # 多个右侧坏率轴按实际渲染宽度收缩内容区，避免外移轴及标签被画布裁切。
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    right_artists = []
    for rate_ax in rate_axes[1:]:
        right_artists.extend([rate_ax.yaxis.label, *rate_ax.get_yticklabels()])
    right_edges = [artist.get_window_extent(renderer).x1 for artist in right_artists if artist.get_visible() and artist.get_text()]
    padding_pixels = 6.0 * fig.dpi / 72.0
    if right_edges:
        overflow = max(right_edges) - (fig.bbox.x1 - padding_pixels)
    else:
        overflow = 0.0

    # twinx 轴共享位置；公共几何只计算一次并原样赋给上下所有面板，避免逐轴重复收窄。
    rate_position = ax_line.get_position().frozen()
    shrink_fraction = max(0.0, overflow) / float(fig.bbox.width) + (0.01 if overflow > 0 else 0.0)
    common_width = max(0.2, rate_position.width - shrink_fraction)
    common_x0 = rate_position.x0
    common_rate_position = (common_x0, rate_position.y0, common_width, rate_position.height)
    for rate_ax in rate_axes:
        rate_ax.set_position(common_rate_position)
    if show_sample_count:
        bar_position = ax_bar.get_position().frozen()
        ax_bar.set_position((common_x0, bar_position.y0, common_width, bar_position.height))

    _layout_top_center_legend(fig, legend, title=title_artist, axes=[ax_line])
    final_rate_position = ax_line.get_position().frozen()
    for rate_ax in rate_axes[1:]:
        rate_ax.set_position(final_rate_position.bounds)
    if show_sample_count:
        final_bar_position = ax_bar.get_position().frozen()
        ax_bar.set_position(
            (
                final_rate_position.x0,
                final_bar_position.y0,
                final_rate_position.width,
                final_bar_position.height,
            )
        )

    if save:
        save_figure(fig, save, dpi=dpi)

    return fig
