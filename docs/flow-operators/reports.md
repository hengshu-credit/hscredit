# 分析报告算子

[算子目录与公共示例环境](index.md)

各段代码独立使用公共示例变量。可选算法的可用状态和完整构造参数见本机节点属性。

## 分类与规则评估 `evaluate_report`

分别统计分类模型或规则策略在训练集和评估集上的表现。

- 输入　`in` 评估制品（分类模型或规则制品）。`sample` 追加评估样本（数据表，可多接）
- 输出　评估表

一个制品可追加多份带标签的评估表。模型按相同标签口径生成原生报告，策略按样本在同一工作簿输出置换报告，并保留预测 CSV。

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

- 输入　`in` 评估制品（回归模型制品）。`sample` 追加评估样本（数据表，可多接）
- 输出　评估表

同一追加评估样本端口可接多份带连续目标的表。metrics 选择 MAE、MSE、RMSE 或 R²。

底层 API　`hscredit.report._regression_model.error_values`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `metrics` | 见节点初始配置 | 回归评估指标 |

**调用示例**

```python
evaluation = flow.regression_report(regressor, output, 'regression', metrics=['MAE', 'RMSE'])
```

## 变量探索 `exploration_report`

汇总字段概况、分布与交叉统计。

- 输入　`in` 分析数据（数据表）。`reference` PSI 对照表（可选）（数据表）
- 输出　评估表

连接数据，可先定义标签，再选一至三个探索字段。

底层 API　`hscredit.web.analysis.explore_summary`、`hscredit.web.interactions.interactions`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `group_col` | `''` | 同一取值的记录整组分配。 |
| `bins` | `10` | 评估时对模型输出划分的箱数。 |
| `freq` | `'M'` | 日期频率 可选 D、W、M。 |

**调用示例**

```python
result = flow.exploration_report(labeled_data, directory=output, name='explore', features=['age_year'])
```

## 三方变量评估 `feature_batch_report`

每份数据和每个客群分别分析，在同一工作簿中分别成页。

- 输入　`sample` 分析样本（数据表，可多接）
- 输出　评估表

同一分析样本锚点可接多张带分类标签的数据表。设置客群字段可逐组独立分箱。

底层 API　`hscredit.report.auto_feature_analysis`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `group_col` | `''` | 同一取值的记录整组分配。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `bins` | `5` | 评估时对模型输出划分的箱数。 |
| `method` | `'quantile'` | 分箱方法 可选 uniform、quantile、tree、chi、best_ks、best_iv、mdlp、or_tools、cp_sat、cart、kmeans、monotonic、genetic、smooth、kernel_density、best_lift、target_bad_rate。 |
| `pictures` | 见节点初始配置 | 报告图表 |
| `corr` | `False` | 相关性分析 |
| `margins` | `False` | 合计行 |
| `dropna` | `False` | 剔除特征缺失样本 |
| `long_format` | `False` | 长表输出 |
| `freq` | `'M'` | 日期频率 可选 D、W、M。 |

**调用示例**

```python
result = flow.feature_batch_report(train, test, directory=output, name='features', features=['age_year'])
```

## 跨样本多标签对比 `comparison_report`

对已拟合制品和树规则在多份样本上逐标签评估。

- 输入　`model` 评估对象（分类模型或规则制品 / 候选规则集，可多接）。`sample` 评估样本（数据表，可多接）
- 输出　评估表

评估对象和评估样本分别使用一个可多接的锚点。各表沿用自己的标签定义，有效样本数逐标签计算。

底层 API　`hscredit.core.metrics.classification.auc`、`hscredit.core.metrics.classification.ks`

**调用示例**

```python
result = flow.comparison_report(classifier, train, test, directory=output, name='comparison')
```

## 图模型报告 `graph_report`

使用与 ML 和 net 相同的模型报告。

- 输入　`in` → `trained`。接收 图学习器及保留的划分
- 输出　评估表

对比各分区的 KS、AUC、分箱、Lift 和稳定性。图任务附页提供分类效果与交互图，每个分区可查看负类概率最高的 5 个漏判和正类概率最高的 5 个误报。

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `with_plots` | `True` | 导出评估图与交互图 |
| `bins` | `10` | 评估时对模型输出划分的箱数。 |
| `method` | `'quantile'` | 报告分箱方法 |
| `report_class` | `None` | 报告正类编号 |
| `include_sample_records` | `True` | 输出部署样例与难样本 |
| `feature_view` | `'auto'` | 图报告变量视图 可选 auto、embedding。 |
| `features` | `None` | 显式选择本步骤使用的候选列。 |
| `amount` | `None` | 目标金额字段 |
| `date` | `None` | 目标日期字段 |
| `group` | `None` | 目标分组字段 |
| `weight_col` | `None` | 加权指标对照字段 |

**调用示例**

```python
result = flow.graph_report(trained, directory=output, name='model', bins=5, with_plots=True)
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
