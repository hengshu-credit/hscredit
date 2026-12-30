---
name: hsmodel
description: 使用 HSCredit 训练、预测、评估、比较多个信贷模型，执行调参、概率校准、模型解释或创建组件与损失制品。
---

# HSCredit 模型

模型生命周期使用 `model_fit`、`model_predict`、`model_evaluate`、`compare_models`、`model_tune`、`model_calibrate` 和 `model_explain`。组件和损失使用 `component_create`、`loss_info`。

`inputs.data` 接收训练或推理表，`parameters.features` 可指定多个特征。训练、评估和校准要提供目标列名 `target` 或外部 `inputs.y`。预测及解释可以只给特征。多模型对比使用 `parameters.models` 引用多个已训练模型。

模型文件只在用户确认来源可信后声明 `trusted=true`，同进程对象用 `object_ref`。查阅[操作参考](references/operations.md)核对输入、模型名、制品及调参范围。完整建模报告交给 `hsreport`，SHAP 图交给 `hsviz`。

使用本技能的 [scripts/run.py](scripts/run.py) 运行 UTF-8 [JSON 请求](schemas/request.schema.json)。在数据目录执行 `python <技能目录>/scripts/run.py 请求.json`，默认自动准备隔离环境，无需本地源码。命令行使用文件输入，`object_ref` 仅适用于同进程的 `execute_skill`。

Excel 写入、编辑、另存及跨表编排默认交给 `hsexcel`，使用 HSCredit 的 Excel 写入方法。本技能生成的 Excel 默认用主题蓝 `#2639E9`，可用 `parameters.theme_color` 选择衡枢色卡实色。
