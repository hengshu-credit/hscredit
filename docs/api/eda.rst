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

摘要先列出分位值，再列出各区间的样本占比。以 ``[1, 1, 2, 4, None]`` 为例，
指定 ``percentiles=[0.25, 0.5, 0.75]`` 时，四条非缺失记录的摘要如下。

.. list-table::
   :header-rows: 1

   * - Q25
     - Q50
     - Q75
     - 25%
     - 50%
     - 75%
     - 100%
   * - 1
     - 1.5
     - 2.5
     - 0.5
     - 0
     - 0.25
     - 0.25

``Q25`` 是第 25 分位值。``25%`` 对应首段中不超过 1 的两条记录。
``50%`` 对应区间 (1, 1.5]，其中没有记录。``100%`` 对应大于 2.5 的尾段。

分位值保留请求顺序。占比列按区间上界升序排列，首段包含最小值，其余各段左开右闭。
类别按频数从高到低排列，同一类别始终归入同一段。相邻分位值相同时，两者之间的区间占比为 0。
区间占比以非缺失样本数为分母，合计为 1。全缺失字段的占比均为 0。

传入 ``percentile_share="point"`` 可改为统计恰好等于各分位值的比例，此时 ``25%``
对应取值等于 ``Q25`` 的样本，占比列与分位值逐一对应。传入 ``percentiles=[]`` 可省略两组列。

.. automodule:: hscredit.core.eda
   :members:
   :imported-members:
   :show-inheritance:
