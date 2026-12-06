"""以二分类概率误差训练模型，提供树提升和 PyTorch 所需的解析导数。"""

import numpy as np

from ._loss_math import binary_inputs
from .base import BaseLoss


class BrierLoss(BaseLoss):
    """用坏样本概率与观测结果的均方误差衡量概率预报质量。

    **参数**

    :param name: 损失名称，默认为 brier_loss。

    **属性**

    :ivar is_additive: True，支持逐目标计算以及样本权重。

    **输出结果**

    对象可直接接收标签和概率，也可交由提升树、net 和图模型的损失适配器训练。

    **参考引用**

    Brier (1950), `Verification of Forecasts Expressed in Terms of Probability
    <https://doi.org/10.1175/1520-0493(1950)078%3C0001:VOFEIT%3E2.0.CO;2>`_。

    **参考样例**

    >>> from hscredit import get_loss
    >>> get_loss("brier_loss")([0, 1], [0.25, 0.75])
    0.0625
    """

    def __init__(self, name="brier_loss"):
        super().__init__(name)
        self.is_additive = True

    def __call__(self, y_true, y_pred):
        """返回 0/1 标签和正类概率的平均平方误差，越小越好。

        **参数**

        :param y_true: 一维 0/1 标签，1 为正类。
        :param y_pred: 与标签等长的正类概率，取值范围 [0, 1]。

        **输出结果**

        :return: 平均概率平方误差，以 float 返回。

        **参考引用**

        :class:`~hscredit.core.models.losses.BrierLoss`。

        **参考样例**

        >>> from hscredit import BrierLoss
        >>> loss = BrierLoss()
        >>> loss([0, 1], [0.25, 0.75])
        0.0625
        """
        return float(self.loss_values(y_true, y_pred).mean())

    def loss_values(self, y_true, y_pred):
        """接收等长的标签和概率，返回每个目标的平方误差。

        **参数**

        :param y_true: 一维 0/1 标签，1 为正类。
        :param y_pred: 与标签等长的正类概率，取值范围 [0, 1]。

        **输出结果**

        :return: 与监督目标等长的一维数值数组。

        **参考引用**

        :class:`~hscredit.core.models.losses.BrierLoss`。

        **参考样例**

        >>> from hscredit import BrierLoss
        >>> loss = BrierLoss()
        >>> loss.loss_values([0, 1], [0.25, 0.75]).tolist()
        [0.0625, 0.0625]
        """
        y, p = binary_inputs(y_true, y_pred, clip=False)
        return (p - y) ** 2

    def gradient(self, y_true, y_pred):
        """返回逐目标损失对正类概率的一阶导数 2(p-y)。

        **参数**

        :param y_true: 一维 0/1 标签，1 为正类。
        :param y_pred: 与标签等长的正类概率，取值范围 [0, 1]。

        **输出结果**

        :return: 与监督目标等长的一维数值数组。

        **参考引用**

        :class:`~hscredit.core.models.losses.BrierLoss`。

        **参考样例**

        >>> from hscredit import BrierLoss
        >>> loss = BrierLoss()
        >>> loss.gradient([0, 1], [0.25, 0.75]).tolist()
        [0.5, -0.5]
        """
        y, p = binary_inputs(y_true, y_pred, clip=False)
        return 2 * (p - y)

    def hessian(self, y_true, y_pred):
        """返回逐目标损失对正类概率的二阶导数，所有目标均为 2。

        **参数**

        :param y_true: 一维 0/1 标签，1 为正类。
        :param y_pred: 与标签等长的正类概率，取值范围 [0, 1]。

        **输出结果**

        :return: 与监督目标等长的一维数值数组。

        **参考引用**

        :class:`~hscredit.core.models.losses.BrierLoss`。

        **参考样例**

        >>> from hscredit import BrierLoss
        >>> loss = BrierLoss()
        >>> loss.hessian([0, 1], [0.25, 0.75]).tolist()
        [2.0, 2.0]
        """
        _, p = binary_inputs(y_true, y_pred, clip=False)
        return np.full_like(p, 2.0)
