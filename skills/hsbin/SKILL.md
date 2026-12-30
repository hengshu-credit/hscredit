---
name: hsbin
description: 使用 HSCredit 对单个或多个数值、类别字段分箱，生成二维交叉统计、逾期多标签、按时间或分组的多工作表对比，导出可复用分箱器、规则及图表。完整特征、模型或策略报告用 hsreport，已有表格组合导出用 hsexcel。
---

# HSCredit 分箱分析

调用 hscredit 的真实分箱、统计和绘图 API，并将完整结果保存为 Excel、图片、JSON 或 hscredit artifact。

## 选择操作

先根据任务选择一个 `operation`。需要了解操作输入、参数和产物时读取 [operations.md](references/operations.md)。不要把未登记的 hscredit 函数名或 Python import 路径作为操作。

常用选择：

- 单个或多个变量的分箱统计用 `feature_bin_stats`，两个字段的交叉分箱用 `feature_bin_stats_2d`。需要复用时设置 `return_binner=true`，一维统计还可设置 `return_rules=true`。
- 手工与自动分箱效率对比：`feature_efficiency_analysis`
- 单字段方法对比用 `benchmark_binning_methods`。多字段、多方法的摘要与明细分表导出用 `feature_binning_summary`，按日期或分组再拆分用 `feature_group_binning_summary`。
- 分箱器拟合与复用支持 `optimal_binning_fit`、`optimal_binning_fit_transform`、`optimal_binning_transform`、`optimal_binning_2d_fit`、`optimal_binning_2d_transform`。
- 分箱图片：`bin_plot`、`bin_trend_plot`、`bin_overdues_plot`、`bin_2d_plot`

## 组装请求

请求必须符合 [request.schema.json](schemas/request.schema.json)。数据使用以下一种来源：

- `{"kind":"file","path":"..."}`：CSV、XLSX 或 Parquet。
- `{"kind":"object_ref","ref":"..."}`：仅限调用方提供同进程对象注册表的 Python/Notebook 调用。

文件请求默认在自动准备的隔离环境中执行，无需源码仓库。实时 `object_ref` 只用于同一进程的 `execute_skill`，不能传给命令行。仅在用户明确要求时才修改当前 Python 环境。

输出路径只放在 `output` 中。不要在 `parameters` 中传 `save`、`output_dir` 或任意 shell、包名、索引 URL、Git URL。

## 执行

将请求保存为 UTF-8 JSON，运行本技能目录内的启动器。下例以技能目录为当前目录。也可使用启动器的绝对路径，数据相对路径从调用目录解析。

```powershell
python scripts/run.py request.json
```

脚本输出一个 JSON 信封。向用户交付 `artifacts` 中的绝对路径，并简要说明 `summary` 和 `warnings`。表格预览默认最多 10 行，完整箱数看 `summary.rows`，核对完整结果时读取工作簿。不要把完整明细表复制进 Chat。

## 约束

- 支持组合式逾期标签的表格分析把所有逾期字段放入同一个 `overdue` 列表、所有阈值放入同一个 `dpds` 列表，只提交一个请求并生成一个 Excel；字段与阈值的全部组合由 hscredit 展开。
- 这些表格分析的运行摘要保留原有行列和受限预览，并追加实际标签组合。
- 显式参数优先于 hscredit 默认值；不得自行改写 `anchor`、分箱规则、WOE/indices 指标或并行参数。
- Binner artifact 只有在输入显式声明 `trusted=true` 时才反序列化。
- 失败不自动重试训练、分箱或绘图；先报告稳定错误码和中文原因。
- 不重新实现 bin statistics；以 hscredit 当前 API 为唯一计算口径。

Excel 写入、编辑、另存及跨表编排默认交给 `hsexcel`，使用 HSCredit 的 Excel 写入方法。本技能生成的 Excel 默认用主题蓝 `#2639E9`，可用 `parameters.theme_color` 选择衡枢色卡实色。
