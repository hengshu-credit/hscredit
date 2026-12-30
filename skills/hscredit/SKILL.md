---
name: hscredit
description: 查询 HSCredit 的技能、可用操作、模型、筛选器和绘图类型。用户需要跨技能分析或尚未选择具体技能时，按目标和预期交付物选择入口。
---

# hscredit Skills 总入口

独立版用 `capabilities` 查看实际登记的操作，指定 `parameters.skill` 可查看单项能力。工作台用 `hscredit_skills` 查询可直接调用的工具，也可查询画布 `hsflow` 和指南 `hsguide`。平台数据集清单由 `hscredit_datasets` 提供。

- 分箱、分箱统计和分箱器：`hsbin`
- 完整特征/模型/策略 Excel 报告：`hsreport`
- 模型训练、调参、Loss、评分卡、校准和解释：`hsmodel`
- 表达式规则、RuleFlow、规则报告和 Swap：`hsrule`
- 特征筛选：`hsselect`
- 模型、评分、策略和稳定性图表：`hsviz`
- 将目录、字段明细和分析结果分表或同表写入 Excel 时用 `hsexcel`

查询目录的示例见[操作参考](references/operations.md)。每个领域 Skill 使用同一版本化请求信封、文件/object_ref 输入和原子制品 manifest。需要具体参数时读取目标 Skill 的 `references/operations.md`。

以 `capabilities` 返回的操作为执行边界。`hscredit dashboard` 是独立的主题看板命令，Excel 原生透视表是 Python API；不要把它们误报为 Skill JSON operation。

使用本技能的 [scripts/run.py](scripts/run.py) 运行 UTF-8 [JSON 请求](schemas/request.schema.json)。在数据目录执行 `python <技能目录>/scripts/run.py 请求.json`，默认自动准备隔离环境，无需本地源码。
