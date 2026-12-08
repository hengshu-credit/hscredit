---
description: 用 Python 对比现金贷订单两个月的授信额度，按基准月冻结分箱，从 PSI 贡献、订单数和两期占比定位变化最大的额度档。
---

# 用 Python 计算 PSI：找出跨月变化最大的分箱

两个月的平均授信额度接近，订单也可能从中间额度档移向两端。群体稳定性指标（PSI）比较各档的样本占比。用 hscredit 的现金贷数据，你可以算出总 PSI，再指出哪些额度区间发生了什么变化。

## 选择基准月与比较月

下面比较 2024 年 4 月与 5 月授信且最终形成放款订单的样本，按订单计数。`loan_amt` 是审批额度；这里用它监控已放款客群的额度分布。这个问题只需要两个字段，在[基础安装](../installation.md)后即可运行。

```python
import pandas as pd
from hscredit import hscredit_dataset
from hscredit.core.metrics import psi_table

orders = hscredit_dataset(columns=["授信时间", "loan_amt"])
month = pd.to_datetime(orders["授信时间"]).dt.to_period("M")
april = orders.loc[month == "2024-04", "loan_amt"]
may = orders.loc[month == "2024-05", "loan_amt"]
detail = psi_table(april, may, method="quantile", max_n_bins=5)
print(f"4 月 {len(april):,} 笔，5 月 {len(may):,} 笔")
print(f"额度 PSI = {detail['PSI贡献'].sum():.4f}")
print(detail.sort_values("PSI贡献", ascending=False).to_string(index=False))
```

等频切点由 4 月样本决定，5 月沿用同一组边界。额度相同的订单可能很多，实际箱数可以少于指定的上限。按月监控时，保持基准样本和边界固定，才能追踪同一档额度占比如何变化。

## 从 PSI 贡献读回业务变化

每箱贡献由两期占比之差乘以占比比值的自然对数得到。两期占比相同的箱贡献为零。先读贡献最大一行的“分箱”，再比较“期望占比”（4 月）和“实际占比”（5 月）；后者较大表示该额度档订单占比上升。两个方向的变化都可以推高 PSI。

这组数据中，4 月有 17,852 笔订单，5 月有 41,222 笔，额度 PSI 为 **0.3064**。变化最大的区间是 5,000 元（含）到 6,000 元（不含）。该档从 7,615 笔增加到 7,812 笔，占比却由 **42.66% 降至 18.95%**，单档贡献约 0.1923。只看订单数，会错过这次额度结构变化。

如果某个额度档变化集中，可以按流量渠道重算两期分布，检查渠道构成和渠道内的变化。要进一步判断风险排序是否变差，需要等待标签成熟，再比较同期 KS；评分卡教程展示了如何从逾期天数构造标签并计算 KS。

继续阅读[现金贷字段与观察时点](../datasets.md)、[评分卡与 KS 实例](scorecard-quickstart.md)或[稳定性指标 API](../api/metrics.rst)。
