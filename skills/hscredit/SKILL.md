---
name: hscredit
description: 查询 HSCredit 的技能、可用操作、模型、筛选器和绘图类型。跨技能任务按目标路由，风控公众号写作交给 hswriter，所有 Excel 写入、编辑和保存默认交给 hsexcel。
---

# hscredit Skills 总入口

用户要研究公众号风格、整理选题、写作、改稿或按 Article Studio 排版时，直接加载 `hswriter`。这是由对话模型完成的写作技能，不依赖 Python 操作或数据集。只给已有材料写稿时不要重跑分析。用户要求先分析再写稿时，先用相应技能取得可披露的汇总，再交给 `hswriter`。只要研究或提纲时不写正文。

凡是创建、修改、追加、保存、另存或导出 Excel 工作簿的任务，默认直接调用 `hsexcel`。任何行业、任意表格内容均适用，无需先查询能力、选择数据集或提供标签。主题默认 `#2639E9`，指定主题时只使用衡枢色卡。已有专业报告由原技能生成并经共用 Excel 出口交付，保留报告格式和配图。

独立版用 `capabilities` 查看八个 Python 技能的操作，指定 `parameters.skill` 可查看单项能力。工作台用 `hscredit_skills` 查询可直接调用的工具，也可查询画布 `hsflow` 和指南 `hsguide`。平台数据集清单由 `hscredit_datasets` 提供。

- 分箱、分箱统计和分箱器：`hsbin`
- 完整特征/模型/策略 Excel 报告：`hsreport`
- 模型训练、调参、Loss、评分卡、校准和解释：`hsmodel`
- 表达式规则、RuleFlow、规则报告和 Swap：`hsrule`
- 特征筛选：`hsselect`
- 模型、评分、策略和稳定性图表：`hsviz`
- 将目录、字段明细和分析结果分表或同表写入 Excel 时用 `hsexcel`

查询目录的示例见[操作参考](references/operations.md)。各 Python 技能使用同一版本化请求信封、文件/object_ref 输入和原子制品 manifest。需要具体参数时读取目标 Skill 的 `references/operations.md`。

以 `capabilities` 返回的操作为执行边界。`hscredit dashboard` 是独立的主题看板命令，Excel 原生透视表是 Python API；不要把它们误报为 Skill JSON operation。

使用本技能的 [scripts/run.py](scripts/run.py) 运行 UTF-8 [JSON 请求](schemas/request.schema.json)。在数据目录执行 `python <技能目录>/scripts/run.py 请求.json`，默认自动准备隔离环境，无需本地源码。
