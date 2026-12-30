---
name: hsrule
description: 使用 HSCredit 评估单条或多条信贷规则、分析规则集和规则置换，按时间或客群输出串行、并行规则流报告。
---

# HSCredit 规则

`rule_report` 为每条规则生成独立工作表，`ruleset_analysis` 计算规则集效果，`rule_swap_analysis` 按评分评估规则换入与换出。三者支持二分类目标、多逾期阈值及金额分析。

`rule_flow_report` 统计规则的流转和命中，可按时间、客群分组，无需目标。规则表达式交给 `Rule` 解析，使用多个字段时按原始列名组合条件。四项操作都产出 Excel。参数与示例见[操作参考](references/operations.md)。

使用本技能的 [scripts/run.py](scripts/run.py) 运行 UTF-8 [JSON 请求](schemas/request.schema.json)。在数据目录执行 `python <技能目录>/scripts/run.py 请求.json`，默认自动准备隔离环境，无需本地源码。命令行使用文件输入，`object_ref` 仅适用于同进程的 `execute_skill`。

Excel 写入、编辑、另存及跨表编排默认交给 `hsexcel`，使用 HSCredit 的 Excel 写入方法。本技能生成的 Excel 默认用主题蓝 `#2639E9`，可用 `parameters.theme_color` 选择衡枢色卡实色。
