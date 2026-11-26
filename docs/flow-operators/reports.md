# 分析报告算子

[算子目录与公共示例环境](index.md)

各段代码独立使用公共示例变量。可选算法的可用状态和完整构造参数见本机节点属性。

## 分类与规则评估 `evaluate_report`

分别统计分类模型或规则策略在训练集和评估集上的表现。

- 输入　`in` → `artifact`。接收 分类模型或规则制品
- 输出　评估表

bins 和 method 控制评分分箱。输出 Excel 工作簿及含原始行号、真实标签和概率的评估预测 CSV。

底层 API　`hscredit.report.auto_model_report`、`hscredit.report.swap_out_report`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `bins` | `5` | 评估时对模型输出划分的箱数。 |
| `method` | `'quantile'` | 报告分箱方法 可选 uniform、quantile、tree、chi、best_ks、best_iv、mdlp、or_tools、cp_sat、cart、kmeans、monotonic、genetic、smooth、kernel_density、best_lift、target_bad_rate。 |

**调用示例**

```python
evaluation = flow.evaluate_report(classifier, output, 'classification', bins=5)
```

## 回归评估 `regression_report`

评估连续目标预测误差，按已配置的时间或分组维度拆解结果。

- 输入　`in` → `artifact`。接收 回归模型制品
- 输出　评估表

metrics 选择 MAE、MSE、RMSE 或 R²。预测明细和工作簿写入 directory。

底层 API　`hscredit.report._regression_model.error_values`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `metrics` | 见节点初始配置 | 回归评估指标 |

**调用示例**

```python
evaluation = flow.regression_report(regressor, output, 'regression', metrics=['MAE', 'RMSE'])
```

## 自定义分析报告 `custom_report`

接入分类、回归或规则制品。返回 {表名: [行字典, ...]}，平台将表格展示在任务结果并生成 Excel。

- 输入　`artifact` 待评估制品（分类模型或规则制品 / 回归模型制品）
- 输出　`out` 报告表格（评估表）

在右栏保留入口签名 def run(artifact):，按端口返回约定的 Python 对象。

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `code` | 见节点编辑器 | 使用本类别预定义的 run 签名，完整示例见下方。 |

**调用示例**

```python
code = """def run(artifact):
    samples = artifact.samples
    return {"样本概况": [{"训练行数": len(samples.train), "评估行数": len(samples.test)}]}
"""
result = custom.run_operator('custom_report', code, artifact=classifier)
```
