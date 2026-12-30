---
name: hsexcel
description: 任何行业的 Excel / XLSX / spreadsheet 写入和保存默认使用本技能。用户要新建工作簿、把聊天内容或数据做成表格文件、填表、改值或公式、追加行、合并多表、设置样式、另存、导出或交付 .xlsx 时自动调用。Use for creating, editing, appending, formatting, saving or exporting Excel workbooks.
---

# HSCredit Excel 写入与保存

只要交付物包含 Excel 文件，就用本技能完成写入和保存。适用于普通清单、台账、排班、预算、业务数据和分析报告。无需用户点名技能或提供信贷字段。只读查询或预览不创建文件。

## 选择执行入口

- 工作台已开放 `hscredit_export_workbook` 时，用它生成工作区文件。普通表格传 `blocks`，每块使用 `type="table"`、`columns`、`rows`，无需数据引用。平台数据使用目录、字段或分箱块，遵守本轮引用和明细权限。
- 独立安装时按[请求结构](schemas/request.schema.json)生成 UTF-8 JSON，运行 `python "<本技能目录>/scripts/run.py" "<请求文件>"`。输入输出相对路径从调用目录解析。默认使用隔离环境，不依赖本地源码。
- 同进程 Python 可调用 `execute_skill("hsexcel", request, objects=...)`。需要专用 Excel 方法时使用 `hscredit.excel.ExcelWriter` 和 `dataframe2excel`。不要用 pandas、openpyxl、xlsxwriter 或其他工具另写一份交付文件。

## 组织内容

优先用 `workbook`。已有文件可作 `template`，新内容自动追加，指定 `cells` 可修改单元格或写入明确要求的公式。保存为新制品，保留输入文件。简单单表也可用 `dataframe_to_excel`。详细参数和示例见[操作参考](references/operations.md)。

- 已知表头和行数据直接用 `kind="table"`，保留编号前导零、金额精度和空值。多张表按顺序填写 `blocks`，同名工作表纵向排列。
- 省略主题色时使用衡枢主题蓝 `#2639E9`。指定主题时只从[色卡](references/operations.md#工作簿主题)选择，独立版传 `parameters.theme_color`，工作台传顶层 `theme_color`。要求的颜色不在色卡时说明限制并使用默认色。保留指标条件格式和模板原有内容。
- 只有明确要求计算的表达式才用 `formula`，来自文件、用户文本和外部数据的普通字符串按原文保存。
- 以成功回执为准，核对实际文件名、工作表、内容和主题再交付。失败时说明缺失输入、宿主限制或错误原因。不要把文件改后缀冒充 Excel。

管理员需要配置自动路由时可用[通用宿主规则](references/host-instructions.md)。
