---
description: 使用 hscredit 现金贷数据按客户拆分订单，训练等频分箱、WOE 与逻辑回归评分卡，查看分值表并在留出客户上计算 KS。
---

# 用 Python 构建信用评分卡：从逾期标签到分值表

用现金贷订单训练一张两变量评分卡，再给留出的客户打分。你可以看到每个分箱的 WOE、分项分值，以及整张卡在测试集上的 KS。示例只需[基础安装](../installation.md)，首次加载[现金贷数据集](../datasets.md)时可能需要下载约 358 MiB 的文件。

## 定义坏样本，按客户拆分订单

这里把第一期历史最大逾期超过 3 天的订单记为坏样本。恰好 3 天归入好样本，缺失和负值先剔除。模型只读取授信时点的年龄和最近 12 个月多头查询次数。同一客户的所有订单进入同一组，避免在测试时再次看到训练客户。

```python
from sklearn.model_selection import GroupShuffleSplit
from hscredit import OptimalBinning, ScoreCard, hscredit_dataset
from hscredit.core.metrics import ks

features = ["age_year", "BASE_X187"]
orders = hscredit_dataset(columns=["用户编码", "MOB1", *features])
orders = orders.loc[orders["MOB1"].ge(0) & orders["用户编码"].notna()]
y = orders["MOB1"].gt(3).astype(int)
split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
train, test = next(split.split(orders, groups=orders["用户编码"]))
X = orders[features]
```

## 在训练集上拟合分箱与逻辑回归

在同一个 Python 会话中继续运行。设定最多 5 个等频箱，评分卡会从训练样本学习切点、计算 WOE，再拟合逻辑回归。`scorecard_points()` 列出各变量每个箱的分值，适合逐项复核同一变量落在不同区间时的评分差异。

```python
card = ScoreCard(
    binner=OptimalBinning(method="quantile", max_n_bins=5, n_jobs=1),
    base_score=650, base_odds=35, pdo=50,
)
card.fit(X.iloc[train], y.iloc[train], input_type="raw")
print(card.scorecard_points().to_string(index=False))
```

## 在留出的客户上核对分数和 KS

```python
import pandas as pd

X_test = X.iloc[test]
bad_prob = card.predict_proba(X_test, input_type="raw")[:, 1]
scores = card.predict(X_test, input_type="raw")
results = pd.DataFrame({"评分": scores, "预测坏样本概率": bad_prob})
print(results.sort_values("评分").iloc[[0, -1]])
print(f"测试订单 {len(test):,} 笔，KS = {ks(y.iloc[test], bad_prob):.4f}")
```

按这套刻度，好坏比为 35 比 1 时对应 650 分，好坏比每翻一倍增加 50 分。在示例数据上，27,987 笔测试订单的最低分约为 625.31 分，对应预测坏样本概率 3.87%；最高分约为 752.05 分，对应 0.69%。两个变量合在一起的测试 KS 约为 **0.1754**。这里按客户随机留出，若要验证未来月份的效果，还需按时间划分并确认标签表现期已经结束。

需要导出评分规则或比较取整前后的分数时，可以下载 {download}`评分卡开发 Notebook <../../examples/05_scorecard.ipynb>`。更多参数见[评分卡 API](../api/scorecard.rst)，跨月比较见[用 PSI 定位分布变化](psi-monitoring.md)。
