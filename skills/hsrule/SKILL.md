---
name: hsrule
description: 使用 HSCredit 评估单条或多条信贷规则、分析规则集和规则置换，按时间或客群输出串行、并行规则流报告。
---

# HSCredit 规则

`rule_report` 为每条规则生成独立工作表，`ruleset_analysis` 计算规则集效果，`rule_swap_analysis` 按评分评估规则换入与换出。三者支持二分类目标、多逾期阈值及金额分析。

`rule_flow_report` 统计规则的流转和命中，可按时间、客群分组，无需目标。规则表达式交给 `Rule` 解析，使用多个字段时按原始列名组合条件。四项操作都产出 Excel。参数与示例见[操作参考](references/operations.md)。
