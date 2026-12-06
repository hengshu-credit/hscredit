# 流程画布算子手册

在左侧节点库单击算子，展开右栏的「使用说明与示例」，即可查看对应条目。此处按画布分类收录全部算子，也包含旧画布回放使用的历史节点。

| 分类 | 算子数 |
| --- | ---: |
| [数据获取](sources.md) | 7 |
| [样本划分](splits.md) | 10 |
| [数据合并](joins.md) | 3 |
| [特征工程](features.md) | 7 |
| [数据挖掘](mining.md) | 3 |
| [特征筛选](selection.md) | 28 |
| [分箱器](binning.md) | 19 |
| [编码器](encoding.md) | 13 |
| [模型调参](search.md) | 3 |
| [分类模型](classification.md) | 28 |
| [回归模型](regression.md) | 25 |
| [概率校准](calibration.md) | 6 |
| [评分转换](scores.md) | 6 |
| [规则](rules.md) | 3 |
| [分析报告](reports.md) | 7 |

## 示例环境

先运行 {download}`流程画布算子 Notebook <../../examples/flow_canvas_operators.ipynb>`。其中的分类、回归、规则和输出目录可复用于各页的示例。[在仓库中查看 Notebook](../../examples/flow_canvas_operators.ipynb)。

| 变量 | 准备方式与用途 |
| --- | --- |
| `flow`、`sources`、`selection`、`custom` | 分别为 `hscredit.web` 下的 `flow_operators`、`flow_sources`、`flow_selectors`、`custom_operators` 模块。 |
| `workspace`、`asset`、`output` | 临时工作空间、已注册数据的元信息、制品输出目录。 |
| `data`、`labeled_data`、`model_data` | 原始贷款记录、带坏样本标签的表、仅保留候选特征与上下文的表。 |
| `parts`、`cutoff` | 训练与评估分区的名称、比例及固定 id。时间拆分示例使用的日期边界。 |
| `samples`、`train`、`test` | 分类样本对象及其训练、评估两张表。 |
| `calibration`、`reference`、`unlabeled` | 单独预留的校准表、稳定性对照表、无标签预训练表。 |
| `reg_samples`、`reg_train`、`reg_test` | 目标为贷款金额的回归样本及两个分区。 |
| `selected`、`classifier`、`regressor`、`business_rule`、`model_source` | Notebook 已拟合的筛选结果、分类/回归制品、年龄规则及兼容旧流程的分类数据。 |

## 阅读生成的脚本

每个节点对应一个 Python 调用。普通数据参数沿用上游变量。具名端口明确区分左表与右表、模型与校准集、筛后数据与筛选器。多个分支分别计算，汇合时引用对应产物。制品调用中的 `n1`、`n2` 等编号与任务下载文件对应。

```{toctree}
:hidden:

sources
splits
joins
features
mining
selection
binning
encoding
search
classification
regression
calibration
scores
rules
reports
```
