---
name: hsreport
description: 使用 HSCredit 生成多字段、多标签特征分析报告，已训练模型跨训练集、测试集、跨期样本的评估与部署报告，以及多规则策略迭代 Excel 报告。独立分箱与分箱图用 hsbin，已有表格组合排版用 hsexcel。
---

# HSCredit 分析报告

组装数据、模型和规则，调用 hscredit 的完整报告入口，并交付经过重新打开校验的 Excel 工作簿。

## 选择报告

需要参数和示例时读取 [operations.md](references/operations.md)。只允许以下操作：

- `auto_feature_analysis`：变量有效性、分箱、分布和时间分析报告。
- `auto_model_report` 可在同一份报告中比较多个数据集，生成已训练模型的评估与部署信息。无需订单示例时用 `include_sample_records=false`。
- `swap_out_report` 支持单条或多条规则，导出策略迭代、业务影响、稳定性和变量分箱工作表。

## 输入与执行

请求必须符合 [request.schema.json](schemas/request.schema.json)。文件输入支持 CSV、XLSX 和 Parquet；模型可使用同进程 `object_ref` 或显式可信的 hscredit artifact。

文件请求默认在自动准备的隔离环境中执行，无需源码仓库。实时 `object_ref` 仅用于同一进程的 `execute_skill`，不能传给命令行。仅在用户明确要求时才修改当前 Python 环境。

将请求保存为 UTF-8 JSON，运行本技能目录内的启动器。下例以技能目录为当前目录。也可使用启动器的绝对路径，数据相对路径从调用目录解析。

```powershell
python scripts/run.py request.json
```

向用户返回 `artifacts` 中的 Excel 绝对路径和 `summary.sheets` 中的实际工作表。特征和模型报告可设置 `return_result=true` 获取章节状态，检查 `summary.complete` 与 `warnings`，明确说明未完成的章节。不要把完整工作簿内容粘贴进 Chat。

## 报告约束

- 输出路径只从 `output` 注入，拒绝 `parameters.excel_path`、`excel_writer`、`save` 和 `output_dir`。
- `auto_feature_analysis` 的多标签分析把所有逾期字段放入同一个 `overdue` 列表、所有阈值放入同一个 `dpds` 列表，只提交一个请求并生成一个 Excel；字段与阈值的全部组合由 hscredit 展开。
- `auto_feature_analysis` 的运行摘要包含标签组合，以及“变量综合统计”中可用关键列的受限预览。
- 不覆盖 hscredit 的显式参数优先级、条件格式颜色、主题色、绘图 anchor、字段默认选择和并行配置。
- 一个请求只调用一次对应顶层报告函数，失败不自动重试。
- 发布前必须重新打开 Excel；失败时不留下被标记为成功的半成品。
- 不自动上传报告，不提交代码，不发布远端 Skill。

Excel 写入、编辑、另存及跨表编排默认交给 `hsexcel`，使用 HSCredit 的 Excel 写入方法。完整报告保留原报告引擎生成的内容、目录和图片，经共同的工作簿发布流程交付。本技能生成的 Excel 默认用主题蓝 `#2639E9`，可用 `parameters.theme_color` 选择衡枢色卡实色。
