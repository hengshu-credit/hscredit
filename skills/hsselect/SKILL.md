---
name: hsselect
description: 用 HSCredit 从多个字段中筛选特征，支持无标签的缺失率、方差筛选，有监督的 IV、KS 筛选和复合筛选，导出结果表和中文筛选报告。
---

# HSCredit 特征筛选

使用 `selector_fit`。`inputs.data` 接收文件或同进程表，`parameters.features` 可选多个候选字段，省略时使用目标列之外的全部字段。通过 `selector` 选择筛选器，构造参数放在 `selector_params`。

缺失率或方差筛选可以只给特征。IV、KS 等监督筛选可指定 `target` 字段、外部 `inputs.y`，或一组 `overdue` 和 `dpds`，例如按 MOB6 > 30 定义坏样本。顺序筛选、交集筛选用 `CompositeFeatureSelector`，各步骤可独立配置。详见[操作参考](references/operations.md)。

交付所选特征 Excel 与中文筛选报告 JSON。
