# 样本划分算子

[算子目录与公共示例环境](index.md)

各段代码独立使用公共示例变量。可选算法的可用状态和完整构造参数见本机节点属性。

## 数据集拆分（历史节点） `split_dataset`

随机打乱并按比例划分记录。

- 输入　`in` → `frame`。接收 数据表
- 输出　`partitions[id]` 取得对应数据分区

用 seed 复现实验。同一客户的多条记录如需一起分配，可改用分组拆分。 分区按 parts 中的 id 取表。两个有标签的分区按顺序构成训练、评估样本。

底层 API　`hscredit.core.model_selection.partition_frame`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `parts` | 见节点初始配置 | 按输出顺序填写 id、名称及比例或条件。id 决定下游接线。 |
| `time_col` | `''` | 用于排序及判断窗口归属的日期列。 |
| `gap` | `0` | 相邻时间分区之间跳过的记录数。 |
| `oot_start` | `''` | 时间外评估窗口的起始日期。 |
| `oot_end` | `''` | 可选的评估窗口终点。 |
| `time_mode` | `'ratio'` | ratio 按时间排序后分配比例，cutoff 按给定日期边界切分。 可选 ratio、cutoff。 |
| `cutoffs` | `[]` | 相邻分区之间的日期边界，按时间递增。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `group_col` | `''` | 同一取值的记录整组分配。 |
| `stratify` | `''` | 分层字段 |
| `method` | `'random'` | 拆分方法 可选 random、time、group、oot、condition。 |

**调用示例**

```python
partitions = flow.split_dataset(labeled_data, parts=parts, method='random', seed=42)
```

## 随机拆分 `split_random`

随机打乱并按比例划分记录。

- 输入　`in` 上游数据（数据表 / 旧版建模数据）。`labels` 标签定义（可选）（标签规则）
- 输出　`partitions[id]` 取得对应数据分区。双分区的 `@samples` 在 Python 中为 `partitions.samples`

用 seed 复现实验。同一客户的多条记录如需一起分配，可改用分组拆分。 分区按 parts 中的 id 取表。两个有标签的分区按顺序构成训练、评估样本。

底层 API　`hscredit.core.model_selection.partition_frame`

固定算法　`method='random'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `parts` | 见节点初始配置 | 按输出顺序填写 id、名称及比例或条件。id 决定下游接线。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |

**调用示例**

```python
partitions = flow.split_dataset(labeled_data, parts=parts, method='random', seed=42)
```

## 分层抽样 `split_stratified`

按指定分层字段划分，尽量维持各分区的类别比例。

- 输入　`in` 上游数据（数据表 / 旧版建模数据）。`labels` 标签定义（可选）（标签规则）
- 输出　`partitions[id]` 取得对应数据分区。双分区的 `@samples` 在 Python 中为 `partitions.samples`

stratify 可以直接选择标签定义产生的列。每层样本数应足以分入各分区。 分区按 parts 中的 id 取表。两个有标签的分区按顺序构成训练、评估样本。

底层 API　`hscredit.core.model_selection.partition_frame`

固定算法　`method='stratified'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `parts` | 见节点初始配置 | 按输出顺序填写 id、名称及比例或条件。id 决定下游接线。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `stratify` | `''` | 分层字段 |

**调用示例**

```python
partitions = flow.split_dataset(labeled_data, parts=parts, method='stratified', stratify='坏样本')
```

## 时间拆分 `split_time`

按时间先后分配训练与后续验证样本。

- 输入　`in` 上游数据（数据表 / 旧版建模数据）。`labels` 标签定义（可选）（标签规则）
- 输出　`partitions[id]` 取得对应数据分区。双分区的 `@samples` 在 Python 中为 `partitions.samples`

按比例时可用 gap 留出行间隔。按边界时设置 time_mode='cutoff' 及相邻分区的 cutoffs。 分区按 parts 中的 id 取表。两个有标签的分区按顺序构成训练、评估样本。

底层 API　`hscredit.core.model_selection.partition_frame`

固定算法　`method='time'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `parts` | 见节点初始配置 | 按输出顺序填写 id、名称及比例或条件。id 决定下游接线。 |
| `time_col` | `''` | 用于排序及判断窗口归属的日期列。 |
| `gap` | `0` | 相邻时间分区之间跳过的记录数。 |
| `time_mode` | `'ratio'` | ratio 按时间排序后分配比例，cutoff 按给定日期边界切分。 可选 ratio、cutoff。 |
| `cutoffs` | `[]` | 相邻分区之间的日期边界，按时间递增。 |

**调用示例**

```python
partitions = flow.split_dataset(labeled_data, parts=parts, method='time', time_col='授信时间')
```

## 分组拆分 `split_group`

把同一个客户或业务组的记录分配到同一分区。

- 输入　`in` 上游数据（数据表 / 旧版建模数据）。`labels` 标签定义（可选）（标签规则）
- 输出　`partitions[id]` 取得对应数据分区。双分区的 `@samples` 在 Python 中为 `partitions.samples`

group_col 选择稳定的组标识，比例控制组的分配。各组大小不同会影响最终行数比例。 分区按 parts 中的 id 取表。两个有标签的分区按顺序构成训练、评估样本。

底层 API　`hscredit.core.model_selection.partition_frame`

固定算法　`method='group'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `parts` | 见节点初始配置 | 按输出顺序填写 id、名称及比例或条件。id 决定下游接线。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `group_col` | `''` | 同一取值的记录整组分配。 |

**调用示例**

```python
partitions = flow.split_dataset(labeled_data, parts=parts, method='group', group_col='用户编码', seed=42)
```

## 时间外拆分（OOT） `split_oot`

用时间外窗口检验模型在后续时期的表现。

- 输入　`in` 上游数据（数据表 / 旧版建模数据）。`labels` 标签定义（可选）（标签规则）
- 输出　`partitions[id]` 取得对应数据分区。双分区的 `@samples` 在 Python 中为 `partitions.samples`

oot_start 是评估窗口起点，oot_end 可限定终点。需要两个分区及可解析的日期。 分区按 parts 中的 id 取表。两个有标签的分区按顺序构成训练、评估样本。

底层 API　`hscredit.core.model_selection.partition_frame`

固定算法　`method='oot'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `parts` | 见节点初始配置 | 按输出顺序填写 id、名称及比例或条件。id 决定下游接线。 |
| `time_col` | `''` | 用于排序及判断窗口归属的日期列。 |
| `gap` | `0` | 相邻时间分区之间跳过的记录数。 |
| `oot_start` | `''` | 时间外评估窗口的起始日期。 |
| `oot_end` | `''` | 可选的评估窗口终点。 |

**调用示例**

```python
partitions = flow.split_dataset(labeled_data, parts=parts, method='oot', time_col='授信时间', oot_start=cutoff)
```

## 条件拆分 `split_condition`

按分区顺序逐条匹配条件，将余下记录交给最后一份。

- 输入　`in` 上游数据（数据表 / 旧版建模数据）。`labels` 标签定义（可选）（标签规则）
- 输出　`partitions[id]` 取得对应数据分区。双分区的 `@samples` 在 Python 中为 `partitions.samples`

前面分区的 condition 使用 AND/OR 条件树。最后一个分区承接剩余记录。 分区按 parts 中的 id 取表。两个有标签的分区按顺序构成训练、评估样本。

固定算法　`method='condition'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `parts` | 见节点初始配置 | 按输出顺序填写 id、名称及比例或条件。id 决定下游接线。 |

**调用示例**

```python
condition = {'type': 'leaf', 'field': 'age_year', 'operator': 'lt', 'value': 30}
parts_by_age = [dict(parts[0], condition=condition), parts[1]]
partitions = flow.split_dataset(labeled_data, parts=parts_by_age, method='condition')
```

## 样本划分（历史节点） `split_samples`

按旧版 Source 中的分类目标执行随机分层留出或时间外验证。

- 输入　`in` → `source`。接收 旧版建模数据
- 输出　分类样本

随机方式设置 test_ratio 和 seed。OOT 方式设置 time_col 和 cutoff。train、test 输出可单独接到下游。

底层 API　`hscredit.core.model_selection.partition_frame`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `method` | `'random'` | 验证方式 可选 random、oot。 |
| `test_ratio` | `0.25` | 留出比例 |
| `time_col` | `''` | 用于排序及判断窗口归属的日期列。 |
| `cutoff` | `''` | 时间外起始日期 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |

**调用示例**

```python
samples = flow.split_samples(model_source, test_ratio=0.25, seed=42)
```

## 图目标划分 `split_graph`

按监督目标固定划分训练、验证和测试集。

- 输入　`in` 上游节点（带任务的图数据集）
- 输出　训练、验证与测试图目标

时序图按目标时间先后留出，同一时点归入同一分区，保留历史消息边。普通图直推模式保留母图，归纳模式按独立图重排拓扑，数据自带掩码优先。

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `mode` | `'auto'` | 图划分模式 可选 auto、inductive、transductive。 |
| `validation_ratio` | `0.2` | 验证比例 |
| `test_ratio` | `0.2` | 测试比例 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |

**调用示例**

```python
parts = flow.split_graph(graph, validation_ratio=0.2, test_ratio=0.2, seed=42)
```

## 自定义样本划分 `custom_split`

连接上游数据表，将 train、test 分别接到模型的训练集和评估集端口，另接标签定义。

- 输入　`frame` 数据表（数据表）
- 输出　`train` 训练集（数据表）。`test` 评估集（数据表）

在右栏保留入口签名 def run(frame):，按端口返回约定的 Python 对象。 改变表结构时，在节点中填写完整输出字段。

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `code` | 见节点编辑器 | 使用本类别预定义的 run 签名，完整示例见下方。 |
| `output_columns` | `[]` | 输出字段 |

**调用示例**

```python
code = """def run(frame):
    rows = frame.sample(frac=1, random_state=42)
    cut = int(len(rows) * 0.75)
    return {"train": rows.iloc[:cut].copy(), "test": rows.iloc[cut:].copy()}
"""
result = custom.run_operator('custom_split', code, frame=data)
```
