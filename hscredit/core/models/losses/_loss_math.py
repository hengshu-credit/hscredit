"""二分类损失的概率输入校验和解析导数。"""

from decimal import Decimal
from math import ceil
from numbers import Real

import numpy as np
from scipy.special import expit


def selection_count(size, ratio, *, round_up=True):
    """按用户输入的十进制比例取名额，避免 100 × 7% 的浮点结果向上取整为 8。"""
    quota = size * Decimal(str(ratio))
    return min(size, max(1, ceil(quota) if round_up else int(quota)))


def rank_fractions(rank_value, count):
    """按值从小到大取 count 个名额，边界同分样本均摊剩余份额。"""
    threshold = np.partition(rank_value, count - 1)[count - 1]
    selected = rank_value < threshold
    tied = rank_value == threshold
    fractions = selected.astype(float)
    fractions[tied] = (count - np.count_nonzero(selected)) / np.count_nonzero(tied)
    return fractions


def binary_inputs(y_true, y_pred, *, clip=True):
    """校验一维二分类标签及概率；端点仅用于数值稳定性截断。"""
    try:
        y = np.asarray(y_true, dtype=float)
        p = np.asarray(y_pred, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("标签与预测概率必须是可转换为数值的数组。") from exc
    if y.ndim != 1 or p.ndim != 1 or y.shape != p.shape or not y.size:
        raise ValueError("标签与预测概率必须是长度相同的非空一维数组。")
    if not np.all(np.isfinite(y)) or not np.all(np.isin(y, [0, 1])):
        raise ValueError("标签必须为 0（好样本）或 1（坏样本）。")
    if not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("预测值必须是 [0, 1] 内的有限坏样本概率。")
    return y, np.clip(p, 1e-7, 1 - 1e-7) if clip else p


def nonnegative(**parameters):
    """校验非负有限标量参数。"""
    for name, value in parameters.items():
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ValueError(f"参数 {name} 必须是非负有限实数，不能使用布尔值。")
        try:
            valid = bool(np.isfinite(value)) and value >= 0
        except (TypeError, ValueError, OverflowError):
            valid = False
        if not valid:
            raise ValueError(f"参数 {name} 必须是非负有限数值。")


def unit_interval(**parameters):
    """校验 [0, 1] 内有限参数。"""
    nonnegative(**parameters)
    for name, value in parameters.items():
        if value > 1:
            raise ValueError(f"参数 {name} 必须在 [0, 1] 范围内。")


def positive(**parameters):
    """校验正有限参数。"""
    nonnegative(**parameters)
    for name, value in parameters.items():
        if value == 0:
            raise ValueError(f"参数 {name} 必须大于 0。")


def bce_terms(y, p):
    """返回逐样本 BCE、相对概率的一阶导和二阶导（不除以样本数）。"""
    value = -y * np.log(p) - (1 - y) * np.log1p(-p)
    grad = -y / p + (1 - y) / (1 - p)
    hess = y / p**2 + (1 - y) / (1 - p) ** 2
    return value, grad, hess


def focal_terms(pt, gamma):
    """返回 - (1-pt)^gamma log(pt) 及其相对 pt 的精确导数。"""
    q = 1 - pt
    log_pt = np.log(pt)
    value = -(q**gamma) * log_pt
    grad = gamma * q ** (gamma - 1) * log_pt - q**gamma / pt
    hess = -gamma * (gamma - 1) * q ** (gamma - 2) * log_pt + 2 * gamma * q ** (gamma - 1) / pt + q**gamma / pt**2
    return value, grad, hess


def _logsigmoid(value):
    return -np.logaddexp(0.0, -value)


def logit_values(loss, logits, target, *, backend=np):
    """内置损失直接用设备上的 logits 计算，避免 sigmoid 饱和后误分类样本梯度消失。"""
    from .amount_weighted_loss import AmountWeightedLoss
    from .asymmetric_focal_loss import AsymmetricFocalLoss
    from .balanced_focal_loss import BalancedFocalLoss
    from .brier_loss import BrierLoss
    from .expected_profit_loss import ExpectedProfitLoss
    from .focal_loss import FocalLoss
    from .risk_loss import ProfitMaxLoss
    from .weighted_loss import CostSensitiveLoss, WeightedBCELoss

    sigmoid = expit if backend is np else backend.sigmoid
    logsigmoid = _logsigmoid if backend is np else backend.nn.functional.logsigmoid

    # 只接管内置类型。覆盖了公式的子类仍使用自身的 loss_values 和 gradient。
    kind = type(loss)
    if kind is BrierLoss:
        return (sigmoid(logits) - target) ** 2
    signed = logits * (2 * target - 1)
    log_pt = logsigmoid(signed)
    if kind is AmountWeightedLoss:  # 只有未绑定金额时可逐行分解。
        return -log_pt
    if kind is WeightedBCELoss:
        return -log_pt * (target * loss.pos_weight + (1 - target) * loss.neg_weight)
    if kind is CostSensitiveLoss:
        return -log_pt * (target * loss.fn_cost + (1 - target) * loss.fp_cost)
    if kind is ProfitMaxLoss:
        return -log_pt * (target * loss.bad_debt_loss + (1 - target) * loss.interest_income)
    if kind is ExpectedProfitLoss:
        gate = sigmoid((loss.cutoff - sigmoid(logits)) / loss.temperature)
        return gate * (target * loss.default_cost - (1 - target) * loss.revenue) - loss.bce_weight * log_pt
    if kind in (FocalLoss, AsymmetricFocalLoss, BalancedFocalLoss):
        log_error = logsigmoid(-signed)
        alpha = target * loss.alpha + (1 - target) * (1 - loss.alpha)
        if kind is AsymmetricFocalLoss:
            gamma = target * loss.gamma_pos + (1 - target) * loss.gamma_neg
            if loss.clip_value:
                negative_p = backend.clip(sigmoid(logits) - loss.clip_value, 1e-7, 1 - 1e-7)
                log_pt = backend.where(target == 1, log_pt, backend.log1p(-negative_p))
                log_error = backend.where(target == 1, log_error, backend.log(negative_p))
        else:
            gamma = loss.gamma
            if kind is BalancedFocalLoss and loss.label_smoothing:
                # 平滑后真实类别概率与错误概率仍互补。
                error = sigmoid(-signed) * (1 - loss.label_smoothing) + loss.label_smoothing / 2
                log_pt = backend.log(sigmoid(signed) * (1 - loss.label_smoothing) + loss.label_smoothing / 2)
                log_error = backend.log(error)
        return -alpha * backend.exp(gamma * log_error) * log_pt
    return None
