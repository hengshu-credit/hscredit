---
name: hsexcel
description: 将数据集目录、字段明细、分箱统计和其他分析结果写入 Excel。适用于单表、多 Sheet、同一工作表纵向排列多张表，以及为不同表块配置图片和格式。
---

# HSCredit Excel

先确认用户要交付的内容、工作表顺序和标题。导出已有表格无需指定特征或目标标签。

- 单张表用 `dataframe_to_excel`，传入 `inputs.data`。
- 多张表用一次 `workbook` 调用，每个命名输入默认独占一张工作表。需要自定义顺序、同表混排或各表不同格式时传 `parameters.blocks`。相同 `sheet_name` 的内容依次向下排列。
- 独立版从授权文件或同进程 DataFrame 取数。目录汇总先整理成目录表和字段表。工作台里可直接用 `hscredit_export_workbook` 读取平台目录。

按[操作参考](references/operations.md)组装请求。核对回执中的文件、实际工作表名称和顺序，再交付工作簿。默认不覆盖已有制品。
