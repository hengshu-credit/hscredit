---
name: hsselect
description: 用 HSCredit 从多个字段中筛选特征，支持无标签的缺失率、方差筛选，有监督的 IV、KS 筛选和复合筛选，导出结果表和中文筛选报告。
---

# HSCredit 特征筛选

使用 `selector_fit`。`inputs.data` 接收文件或同进程表，`parameters.features` 可选多个候选字段，省略时使用目标列之外的全部字段。通过 `selector` 选择筛选器，构造参数放在 `selector_params`。

缺失率或方差筛选可以只给特征。IV、KS 等监督筛选可指定 `target` 字段、外部 `inputs.y`，或一组 `overdue` 和 `dpds`，例如按 MOB6 > 30 定义坏样本。顺序筛选、交集筛选用 `CompositeFeatureSelector`，各步骤可独立配置。详见[操作参考](references/operations.md)。

交付所选特征 Excel 与中文筛选报告 JSON。

使用本技能的 [scripts/run.py](scripts/run.py) 运行 UTF-8 [JSON 请求](schemas/request.schema.json)。在数据目录执行 `python <技能目录>/scripts/run.py 请求.json`，默认自动准备隔离环境，无需本地源码。命令行使用文件输入，`object_ref` 仅适用于同进程的 `execute_skill`。

Excel 写入、编辑、另存及跨表编排默认交给 `hsexcel`，使用 HSCredit 的 Excel 写入方法。本技能生成的 Excel 默认用主题蓝 `#2639E9`，可用 `parameters.theme_color` 选择衡枢色卡实色。
