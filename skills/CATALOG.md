# hscredit Skills 目录

当前已实现并可安装：

| Skill | 能力 | 调用 |
|---|---|---|
| `hsbin` | 分箱统计、效率评估、方法对比、可复用一维/二维分箱器和分箱图 | `$hsbin` |
| `hsreport` | 特征分析、模型评估和策略迭代完整 Excel 报告 | `$hsreport` |
| `hscredit` | 查询已登记的操作、模型、筛选器和绘图类型 | `$hscredit` |
| `hsmodel` | 训练、推理、评估、比较、调参、校准、解释及创建模型组件和损失 | `$hsmodel` |
| `hsrule` | 单规则和多规则报告、规则集、规则流与置换分析 | `$hsrule` |
| `hsselect` | 无标签或监督筛选、单一逾期口径、组合筛选及中文报告 | `$hsselect` |
| `hsviz` | 模型、评分、稳定性及图数据可视化，支持批量趋势图及交互图 | `$hsviz` |
| `hsexcel` | 默认承接各行业 Excel 写入与保存，支持内联表、模板追加、单元格、公式、图片和多工作表 | `$hsexcel` |
| `hswriter` | 风控公众号研究、提纲、撰稿、改稿与审校，支持 Article Studio 楷体红 Markdown | `$hswriter` |

整套安装包含以上九个独立技能。八个 Python 技能可用 `capabilities` 查询操作。写作技能由当前模型直接使用，单独安装 `hswriter` 时无需准备计算环境。各目录下的 `references/operations.md` 提供可执行示例或调用说明。平台另有 `hsflow` 和 `hsguide`，工作台使用 `hscredit_skills` 查询对应工具及其支持范围。

Excel 工作簿默认使用主题蓝 `#2639E9`，可选衡枢色卡中的其他主题色。需要在其他 AI 宿主里设置默认写入器时，参阅[通用宿主规则](hsexcel/references/host-instructions.md)。
