# 特征工程算子

[算子目录与公共示例环境](index.md)

各段代码独立使用公共示例变量。可选算法的可用状态和完整构造参数见本机节点属性。

## 数据集字段（历史节点） `read_source`

旧流程从任务快照选择目标和特征，构造拆分节点所需的建模数据。

- 输入　`in` → `frame`。接收 数据表
- 输出　旧版建模数据

排除目标列及其衍生来源。positive_label 设置坏样本取值。新流程用取数、标签定义和字段集筛选表达这三步。

底层 API　`hscredit.utils.targets.bind_targets`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `target` | `''` | 目标字段 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `positive_label` | `1` | 分类标签中识别为坏样本的原始取值。 |

**调用示例**

```python
model_source = flow.read_source(workspace, asset['id'], asset['revision'], target='坏样本', features=['age_year'])
```

## 应用标签（旧版） `define_labels`

在旧流程中为数据表或独立的训练与评估分区应用同一标签。

- 输入　`in` → `frame`。`test` → `test`。接收 数据表
- 输出　单输入输出标签表，接入独立评估表时输出建模样本

传入一张表时返回带标签的数据。传入两张表时按共同候选字段组成样本。新画布使用标签定义节点。

底层 API　`hscredit.utils.targets.bind_targets`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `label_mode` | `'target'` | 选择已有标签、逾期口径或原生 Python 字典。 可选 target、overdue、python。 |
| `overdue` | `[]` | 用于计算逾期标签的天数字段，可指定多列。 |
| `dpds` | `[]` | 与每个逾期字段组合的天数阈值，例如 [7, 30]。 |
| `overdue_operator` | `'>'` | 真实逾期天数与阈值的比较符。 可选 >、>=、<、<=。 |
| `del_grey` | `False` | 在相应口径中将灰样本置为缺失。 |
| `handle_missing_target` | `'drop'` | drop 保留为缺失，positive 或 negative 归类，raise 报错。 可选 drop、positive、negative、raise。 |
| `target_order` | `[]` | 字典中各口径的顺序，primary_index 据此选择主标签。 |
| `target_code` | 见节点编辑器 | 各输入表分别执行这段 Python 并绑定返回的标签字典。 |
| `source_fields` | `[]` | Python 方法动态读取的输入范围，标签来源从训练特征中排除。 |
| `task_type` | `'classification'` | 任务类型 可选 classification、regression。 |
| `target` | `None` | 标签定义 |
| `primary_index` | `0` | 主标签位置 |
| `positive_label` | `1` | 分类标签中识别为坏样本的原始取值。 |
| `evaluation_targets` | `[]` | 主标签外要参与评估的其他标签列。 |
| `positive_labels` | `{}` | 按评估标签分别指定坏样本原值。 |
| `drop_missing` | `True` | 删除主标签缺失的行 |

**调用示例**

```python
labeled_data = flow.define_labels(data, overdue=['MOB6'], dpds=[30])
```

## 标签定义 `label_definition`

在每份输入表上生成分类或回归主标签，也可以单独输出可复用的标签规则。

- 输入　`in` → `frame`。接收 数据表。每多接一张数据表，就有一个对应的数据输出
- 输出　`out` 标签规则。对应输入的 `data`、`data_2` 等端口输出标签数据表

分类可用已有二元字段、原生 Python 标签字典或逾期口径。回归选择连续目标。将规则输出接到下游 labels，或从同编号数据端口取得带标签的数据表。

底层 API　`hscredit.utils.targets.bind_targets`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `label_mode` | `'target'` | 选择已有标签、逾期口径或原生 Python 字典。 可选 target、dict、overdue、python。 |
| `overdue` | `[]` | 用于计算逾期标签的天数字段，可指定多列。 |
| `dpds` | `[]` | 与每个逾期字段组合的天数阈值，例如 [7, 30]。 |
| `overdue_operator` | `'>'` | 真实逾期天数与阈值的比较符。 可选 >、>=、<、<=。 |
| `del_grey` | `False` | 在相应口径中将灰样本置为缺失。 |
| `handle_missing_target` | `'drop'` | drop 保留为缺失，positive 或 negative 归类，raise 报错。 可选 drop、positive、negative、raise。 |
| `target_order` | `[]` | 字典中各口径的顺序，primary_index 据此选择主标签。 |
| `target_code` | 见节点编辑器 | 各输入表分别执行这段 Python 并绑定返回的标签字典。 |
| `source_fields` | `[]` | Python 方法动态读取的输入范围，标签来源从训练特征中排除。 |
| `task_type` | `'classification'` | 任务类型 可选 classification、regression。 |
| `target` | `None` | 标签逻辑 |
| `primary_index` | `0` | 主标签位置 |
| `positive_label` | `1` | 分类标签中识别为坏样本的原始取值。 |
| `evaluation_targets` | `[]` | 主标签外要参与评估的其他标签列。 |
| `positive_labels` | `{}` | 按评估标签分别指定坏样本原值。 |
| `drop_missing` | `True` | 删除主标签缺失的行 |

**调用示例**

```python
label_rules = flow.label_definition(overdue=['MOB6'], dpds=[30])
labeled_data = flow.label_definition(data, **label_rules)
```

## 字段集筛选 `field_set`

规定哪些列用于训练，以及哪些列随样本保留用于报告。

- 输入　`in` 上游数据（数据表 / 分类样本 / 回归样本 / 待绑定标签的双分区）。`labels` 标签定义（可选）（标签规则）。每多接一张数据表，就有一个对应的数据输出
- 输出　每路输出保留对应输入的数据表、建模样本或分区类型

keep 按指定顺序保留候选字段，exclude 剔除指定字段。日期、分组、金额和标签来源默认排除出候选特征。train_roles 可显式加入选定报告维度。

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `mode` | `'exclude'` | 字段筛选方式 可选 exclude、keep。 |
| `fields` | `[]` | 字段集 |
| `date` | `''` | 报告时间字段 |
| `group` | `[]` | 报告分组字段 |
| `amount` | `''` | 报告金额字段 |
| `report_fields` | `[]` | 其他保留字段（不参与训练） |
| `train_roles` | `[]` | 允许指定的报告角色字段同时作为候选训练特征。 |

**调用示例**

```python
model_data = flow.field_set(labeled_data, mode='keep', fields=['age_year', 'loan_amt'], date='授信时间')
```

## 绑定训练与评估集（历史节点） `pair_samples`

旧流程将两份已有分区按同一二分类目标组合为建模样本。

- 输入　`train` → `train`。`test` → `test`。接收 数据表
- 输出　分类样本

训练表与评估表均需包含指定特征及目标。用独立数据验证泛化表现。

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `target` | `''` | 目标字段 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `positive_label` | `1` | 分类标签中识别为坏样本的原始取值。 |
| `all_features` | `False` | 使用两侧全部共有非目标字段 |

**调用示例**

```python
paired = flow.pair_samples(train, test, target='坏样本', features=['age_year'])
```

## 表达式衍生特征 `derive_feature`

按表达式给每张输入表增加一列，保留既有标签与字段角色。

- 输入　`in` → `frame`。接收 数据表。每多接一张数据表，就有一个对应的数据输出
- 输出　数据表

field_name 使用新的字段名，expression 使用当前输入表已有列。多个输入分支各自求值。

底层 API　`hscredit.core.feature_engineering.NumExprDerive`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `field_name` | `'衍生特征'` | 新增字段名 |
| `expression` | `''` | 衍生表达式 |

**调用示例**

```python
derived_data = flow.derive_feature(data, field_name='金额平方', expression='loan_amt * loan_amt')
```

## 表格转时序图 `temporal_graph`

将订单表转为带时间权重的样本图或用户图，支持分类与回归。

- 输入　`in` 上游节点（数据表）
- 输出　带任务的图数据集

放款时间须早于全局快照。每笔仅接收早于其放款时间及回溯时点的历史消息，权重为时间间隔的倒数。留空用户字段时逐订单预测。选择用户字段时，每人一图，取最后一笔可见订单的标签，按目标订单时间连接用户。依次连接「图目标划分」→ GCN →「图模型报告」。

底层 API　`hscredit.core.models.TemporalGraphBuilder`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `objective` | `'classification'` | 预测任务 可选 classification、regression。 |
| `target` | `''` | 分类标签从 0 连续编号，回归使用连续数值。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `user_col` | `None` | 留空逐笔预测。选定后每人一图，目标取最后一笔可见订单的标签。 |
| `time_col` | `'放款时间'` | 用于排序及判断窗口归属的日期列。 |
| `cutoff` | `None` | 只保留在此之前放款的订单。留空使用整张表。 |
| `cutoff_col` | `None` | 仅连接早于目标放款和回溯时点的历史订单。 |
| `freq` | `'D'` | 按 pandas 频率计算，如 D、6h、W、M。间隔最低为 1，边权为间隔的倒数。 |
| `max_neighbors` | `None` | 留空保留全部历史。大表可只连接最近的若干邻居。 |
| `report_fields` | `[]` | 按目标订单对齐金额、分群、权重等字段，供报告选用。 |

**调用示例**

```python
graph = flow.temporal_graph(data, features=['age_year'], target='坏样本',
                            time_col='授信时间', user_col='用户编码', freq='D')
```

## 自定义特征工程 `custom_feature`

可接在数据获取或数据集拆分之后，输出可继续连接字段选择、拆分或筛选。

- 输入　`frame` 数据表（数据表）
- 输出　`out` 衍生数据表（数据表）

在右栏保留入口签名 def run(frame):，按端口返回约定的 Python 对象。 改变表结构时，在节点中填写完整输出字段。

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `code` | 见节点编辑器 | 使用本类别预定义的 run 签名，完整示例见下方。 |
| `output_columns` | `[]` | 输出字段 |

**调用示例**

```python
code = """def run(frame):
    return frame.drop_duplicates().copy()
"""
result = custom.run_operator('custom_feature', code, frame=data)
```
