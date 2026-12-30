---
name: hsviz
description: 使用 HSCredit 生成分箱、模型、评分、策略、稳定性和图结构可视化，支持多特征趋势图批量导出、PNG、SVG 和 Pyecharts 交互式 HTML。
---

# HSCredit 可视化

使用 `plot` 操作，`parameters.plot` 选择图形，`parameters.kwargs` 传递绘图参数。按图形签名传入 `inputs.data`、`inputs.df`、`inputs.model`、`inputs.X` 或独立向量。多特征趋势使用 `batch_bin_trend_plot`，按特征逐张交付。需要分箱统计表及图时可用 `hsbin`。

静态图输出 PNG 或 SVG。Pyecharts 交互图输出 HTML。路径由 `output` 统一管理。沿用 HSCredit 字体和主题配色，坏样本与好样本标签按实际目标口径解读。

参阅[操作参考](references/operations.md)选择输入、批量参数和模型解释图。

使用本技能的 [scripts/run.py](scripts/run.py) 运行 UTF-8 [JSON 请求](schemas/request.schema.json)。在数据目录执行 `python <技能目录>/scripts/run.py 请求.json`，默认自动准备隔离环境，无需本地源码。命令行使用文件输入，`object_ref` 仅适用于同进程的 `execute_skill`。

Excel 写入、编辑、另存及跨表编排默认交给 `hsexcel`，使用 HSCredit 的 Excel 写入方法。需在 Excel 中插图时，把图片制品路径交给该技能。
