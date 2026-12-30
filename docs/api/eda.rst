数据探索 ``hscredit.core.eda``
==============================

57 种数据探索与策略分析能力：数据质量、目标分布、坏率趋势、客群画像与迁移、
Vintage、Roll Rate、策略仿真、稳定性（PSI/CSI）等。

.. rubric:: 特征摘要的标签与缺失值口径

一个标签返回单层表头。多个标签共用统计详情、分布详情和 PSI，各标签独立计算 IV、KS、AUC 与趋势。
可直接提供 ``target``，或用 ``overdue``、``dpds`` 和 ``overdue_operator`` 生成标签。
原始标签缺失由 ``handle_missing_target`` 处理，``del_grey=True`` 逐标签剔除灰样本。
完整示例见 :ref:`feature-summary-labels`。

``DataFrame.summary``、``Series.summary`` 与 ``feature_summary`` 均支持
``fillna``。默认情况下，数值特征的 KS 和 AUC 使用特征与标签都有值的样本。
指定有限数值后，先用它填补特征，再与有效标签配对计算 KS 和 AUC。
AUC 沿用 ``hscredit.core.metrics.auc`` 的自动方向口径。
IV、趋势、PSI、缺失率和分布统计始终使用原始特征。

.. code-block:: python

   observed = X.summary(y=y)
   filled = X.summary(y=y, fillna=-999)

.. rubric:: 分位值与样本占比

摘要先列出各分位值，再按相同顺序列出每个值在该字段非缺失样本中的占比。
例如，``[1, 1, 2, 4, None]`` 的四个非缺失样本中有两个 1，因而 ``25%`` 为 1，
``25%样本占比`` 为 0.5。中位数 1.5 由插值得到，原样本中没有这个值，
因此 ``50%样本占比`` 为 0。

类别字段按分位点对应的类别计算占比。多个分位点命中同一取值时，各列显示相同的占比，
不应将这些占比相加。全缺失字段的各分位值占比均为 0。

.. automodule:: hscredit.core.eda
   :members:
   :imported-members:
   :show-inheritance:
