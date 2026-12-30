# hsexcel 操作

| operation | 输入 | 产物 |
|---|---|---|
| `dataframe_to_excel` | `inputs.data`，可选已有工作簿 | 写入指定工作表的 `.xlsx` |
| `workbook` | 命名表格、已有工作簿、指定单元格，可组合 | 一个 `.xlsx`，可分表或同表混排 |

输出配置中的 `overwrite`、`name` 和 `directory` 由运行时管理；不要把绝对文件路径作为 `parameters.save` 传给适配器。

## 编排同一个工作簿

省略 `blocks` 时按 `inputs` 的顺序为每张表建一个工作表。指定后只写入列出的内容，可以重复使用同一个输入。示例把目录和统计写在总览页，字段明细单独放在第二页。

```json
{
  "version": "1",
  "operation": "workbook",
  "inputs": {
    "目录": {"kind": "file", "path": "目录.csv"},
    "指标": {"kind": "file", "path": "分析结果.xlsx", "sheet_name": "统计"},
    "字段": {"kind": "file", "path": "分析结果.xlsx", "sheet_name": "字段"}
  },
  "parameters": {
    "index": false, "decimal": null, "auto_width": true,
    "blocks": [
      {"input": "目录", "sheet_name": "总览", "title": "数据集目录"},
      {"input": "指标", "sheet_name": "总览", "title": "质量统计", "options": {"percent_cols": ["缺失率"]}},
      {"input": "字段", "sheet_name": "字段明细", "title": "字段类型与用途"}
    ]
  },
  "output": {"directory": "outputs", "name": "数据集总览", "overwrite": false},
  "environment": {"mode": "isolated", "reuse": true}
}
```

使用已安装技能目录中的 `scripts/run.py` 执行请求，默认隔离环境直接支持 `blocks` 和冻结窗格。输入输出相对路径以执行命令时的目录为准。同进程调用可把文件输入换成 `{"kind":"object_ref","ref":"目录"}`，向 `execute_skill` 传入相应 DataFrame。

- `input` 必须是已声明的命名输入。省略 `sheet_name` 时使用输入名。完全相同的表名在同页顺序追加，自动保留一行空白。非法字符会被替换，长名称会截短，重名会自动编号，以 `summary.sheets` 为准。
- 各块继承顶层参数。用 `title` 指定标题，`options` 可覆盖 `index`、`percent_cols`、`figures` 等。只在顶层指定 `writer_params` 和第一块的 `start_row`。用 `decimal: null` 保持数值精度。
- 冻结窗格用 `freeze_panes` 指定首个可滚动单元格，如 `"C5"`。单表放在 `parameters` 下，分表时可放在每块的 `options` 中。同一工作表只设一个冻结位置。
- 平台的 `hscredit_export_workbook` 直接接收 `blocks`。目录总览可用 `{"blocks":[{"type":"catalog"},{"type":"catalog_fields"}]}`。指定表格的 `fields` 和 `binning` 需要本轮引用。Web 工具不接受文件路径或独立版的 `options`。

## 工作簿主题

独立请求使用 `parameters.theme_color`，工作台工具直接传 `theme_color`。省略、传 `null` 或 `default` 时使用主题蓝。也可传六位十六进制色值，允许省略井号，忽略字母大小写。色卡外的值或冲突的主题会在写入前被拒绝。实际色值见独立版回执 `summary.theme_color`。

| 颜色 | 色值 | 颜色 | 色值 | 颜色 | 色值 |
|---|---|---|---|---|---|
| 主题蓝（默认） | `#2639E9` | 珊瑚红 | `#F76E6C` | 黄绿 | `#BADC58` |
| 亮洋红 | `#E52DD0` | 指标玫红 | `#E52B88` | 朱红 | `#EF4638` |
| 莓红 | `#D4145A` | 深红 | `#C00000` | 樱桃红 | `#EC2D59` |
| 亮莓粉 | `#FF8BCE` | 淡紫 | `#C56CF0` | 柔粉 | `#FD79A8` |
| 活力橙 | `#FE7715` | 砖橙 | `#E15F41` | 强调玫红 | `#ED4C67` |

## 直接把内容写入 Excel

无需中间文件。内联表的列名须非空且唯一，各行长度与列数一致。默认不额外写索引，不对数字预先舍入。下例以 B2 为表头起点，数据在第 3 和第 4 行。

```json
{
  "version": "1",
  "operation": "workbook",
  "inputs": {
    "采购": {"kind": "table", "columns": ["编号", "品名", "金额"], "rows": [["001", "文件夹", 36.5], ["002", "笔记本", 58]]}
  },
  "parameters": {
    "theme_color": "#D4145A",
    "auto_width": true,
    "cells": [
      {"sheet_name": "采购", "cell": "C5", "value": "合计"},
      {"sheet_name": "采购", "cell": "D5", "formula": "=SUM(D3:D4)"}
    ]
  },
  "output": {"directory": "outputs", "name": "采购清单"}
}
```

## 编辑并另存已有工作簿

用 `parameters.template` 引用声明为文件的 .xlsx 工作簿。默认在已有同名工作表末尾留一行追加，新名称创建新表。仅改指定单元格时可省略所有数据表。表块先写，`cells` 后写，修改合并区域时使用左上角坐标。每项只能提供 `value` 或以等号开头的 `formula`。公式由 Excel 打开后计算。新工作簿发布到回执路径，原件保持不变。含宏的工作簿和外部扩展功能不属于此入口，复杂模板需核对另存后的兼容性。

```json
{
  "version": "1",
  "operation": "workbook",
  "inputs": {
    "原件": {"kind": "file", "path": "采购清单.xlsx"},
    "交付": {"kind": "table", "columns": ["编号", "状态"], "rows": [["001", "已签收"]]}
  },
  "parameters": {
    "template": "原件",
    "cells": [{"sheet_name": "采购", "cell": "C3", "value": "蓝色文件夹"}]
  },
  "output": {"directory": "outputs", "name": "采购清单更新版"}
}
```

## 条件格式

常规指标使用 `color_cols` 色阶，低值接近白色，高值接近指标色；`centered_bar_cols` 用于坏账改善等有符号指标，`condition_cols` 用于显式选择数据条。显式 `condition_color` 优先，Writer 配置放入 `writer_params`。

默认样本占比、金额占比、通过率为黄绿 `#BADC58`；规则命中率和坏样本率为珊瑚红 `#F76E6C`；好样本相关指标为浅主题蓝 `#A3ABF5`。保留指标原值与百分比格式，不把颜色深浅解释为业务好坏。

当前操作支持 DataFrame/多表导出以及 `dataframe2excel` 接受的图像与样式参数；没有创建原生透视表的 Skill operation。需要透视表时使用 Python/Notebook 中的 `ExcelWriter.insert_pivot_table2sheet`。
