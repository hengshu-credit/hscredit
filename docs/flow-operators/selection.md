# 特征筛选算子

[算子目录与公共示例环境](index.md)

各段代码独立使用公共示例变量。可选算法的可用状态和完整构造参数见本机节点属性。

## 流水线缺失率筛选（历史节点） `null_filter`

旧版流水线在训练分区拟合缺失率筛选。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

threshold 控制缺失率上限。该节点把步骤加入流水线，下游模型拟合时执行。

底层 API　`hscredit.core.selectors.NullSelector`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `threshold` | `0.95` | 缺失率上限 |

**调用示例**

```python
filtered_samples = flow.null_filter(samples, threshold=0.9)
```

## 流水线 IV 筛选（历史节点） `iv_filter`

旧版流水线按单变量信息价值筛选分类特征。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

在训练分区计算 IV，threshold 控制保留门槛。新流程可用 IVSelector 的 fitted 端口单独复用。

底层 API　`hscredit.core.selectors.IVSelector`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `threshold` | `0.02` | 最小 IV |

**调用示例**

```python
filtered_samples = flow.iv_filter(samples, threshold=0.02)
```

## 应用筛选结果 `apply_selection`

将训练时学到的筛选结果应用到另一张表。

- 输入　`fitted` → `fitted`。`data` → `data`。接收 已拟合筛选器 / 数据表
- 输出　数据表

将上游 fitted 输出接入同名端口，再将待转换分区接到 data。结果包含原有标签和报告上下文。

**调用示例**

```python
filtered_test = selection.apply_selection(selected.fitted, test)
```

## 自定义特征筛选 `custom_selection`

接入训练与评估样本或特征流水线，筛选步骤的输出可接到编码器或分类模型。

- 输入　`samples` 训练与评估样本（分类样本 / 特征流水线）
- 输出　`out` 特征流水线（特征流水线）

在右栏保留入口签名 def run(samples):，按端口返回约定的 Python 对象。

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `code` | 见节点编辑器 | 使用本类别预定义的 run 签名，完整示例见下方。 |

**调用示例**

```python
code = """def run(samples):
    from hscredit.web import flow_operators as flow
    return flow.null_filter(samples, threshold=0.95)
"""
result = custom.run_operator('custom_selection', code, samples=samples)
```

## 类型筛选 `TypeSelector`

按 pandas 数据类型选择候选字段。

- 输入　`in` → `data`。接收 数据表 / 分类样本 / 特征流水线
- 输出　筛后数据 out 与已拟合筛选器 fitted

将建模样本接到 in，在训练分区拟合并对评估分区复用。也可单接一张表，此时在整张输入表上拟合。out 接后续训练，fitted 可接「应用筛选结果」。

底层 API　`hscredit.core.selectors.TypeSelector`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.dtype_include` | `None` | 包含的数据类型，默认为None |
| `options.dtype_exclude` | `None` | 排除的数据类型，默认为None |
| `options.include` | `None` | 默认值为 None 。强制保留的特征列表，这些特征无论如何都会被保留 |
| `options.exclude` | `None` | 默认值为 None 。强制剔除的特征列表，这些特征无论如何都会被剔除 |
| `options.force_drop` | `None` | 默认值为 None 。强制剔除的特征列表，效果与 exclude 合并 |
| `options.n_jobs` | `1` | 并行总预算，默认 -1 自动按物理核与工作量调度； 1 或 None 为串行， |

**调用示例**

```python
selected = selection.fit_selector(samples, method='TypeSelector',
                                  options={'dtype_include': 'number'})
```

## 正则筛选 `RegexSelector`

用正则表达式匹配列名。invert 可反转匹配结果。

- 输入　`in` → `data`。接收 数据表 / 分类样本 / 特征流水线
- 输出　筛后数据 out 与已拟合筛选器 fitted

将建模样本接到 in，在训练分区拟合并对评估分区复用。也可单接一张表，此时在整张输入表上拟合。out 接后续训练，fitted 可接「应用筛选结果」。

底层 API　`hscredit.core.selectors.RegexSelector`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.pattern` | `'.*'` | 用于匹配字段名称的正则表达式 |
| `options.invert` | `False` | 是否反转匹配（True 表示排除匹配的特征，保留不匹配的），默认为 False |
| `options.flags` | `0` | 正则表达式标志，默认为 0 |
| `options.include` | `None` | 默认值为 None 。强制保留的特征列表，这些特征无论如何都会被保留 |
| `options.exclude` | `None` | 默认值为 None 。强制剔除的特征列表，这些特征无论如何都会被剔除 |
| `options.force_drop` | `None` | 默认值为 None 。强制剔除的特征列表，效果与 exclude 合并 |

**调用示例**

```python
selected = selection.fit_selector(samples, method='RegexSelector',
                                  options={'pattern': '^(age_|loan_)'})
```

## 缺失率筛选 `NullSelector`

删除缺失率达到阈值的字段。

- 输入　`in` → `data`。接收 数据表 / 分类样本 / 特征流水线
- 输出　筛后数据 out 与已拟合筛选器 fitted

将建模样本接到 in，在训练分区拟合并对评估分区复用。也可单接一张表，此时在整张输入表上拟合。out 接后续训练，fitted 可接「应用筛选结果」。

底层 API　`hscredit.core.selectors.NullSelector`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.threshold` | `0.95` | 缺失率阈值，默认为0.95 |
| `options.include` | `None` | 默认值为 None 。强制保留的特征列表，这些特征无论如何都会被保留 |
| `options.exclude` | `None` | 默认值为 None 。强制剔除的特征列表，这些特征无论如何都会被剔除 |
| `options.force_drop` | `None` | 默认值为 None 。强制剔除的特征列表，效果与 exclude 合并 |
| `options.n_jobs` | `1` | 并行总预算，默认 -1 自动按物理核与工作量调度； 1 或 None 为串行， |
| `options.bin_params` | `None` | 默认值为 None 。可选的 OptimalBinning 构造参数字典。未传入 binner 时 |

**调用示例**

```python
selected = selection.fit_selector(samples, method='NullSelector',
                                  options={'threshold': 0.9})
```

## 单一值筛选 `ModeSelector`

删除单一取值占比达到阈值的字段。dropna 决定是否排除缺失值计算占比。

- 输入　`in` → `data`。接收 数据表 / 分类样本 / 特征流水线
- 输出　筛后数据 out 与已拟合筛选器 fitted

将建模样本接到 in，在训练分区拟合并对评估分区复用。也可单接一张表，此时在整张输入表上拟合。out 接后续训练，fitted 可接「应用筛选结果」。

底层 API　`hscredit.core.selectors.ModeSelector`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.threshold` | `0.95` | 单一值占比阈值，默认为0.95 |
| `options.dropna` | `True` | 是否在计算众数占比时排除NaN，默认为True |
| `options.include` | `None` | 默认值为 None 。强制保留的特征列表，这些特征无论如何都会被保留 |
| `options.exclude` | `None` | 默认值为 None 。强制剔除的特征列表，这些特征无论如何都会被剔除 |
| `options.force_drop` | `None` | 默认值为 None 。强制剔除的特征列表，效果与 exclude 合并 |
| `options.n_jobs` | `1` | 并行总预算，默认 -1 自动按物理核与工作量调度； 1 或 None 为串行， |

**调用示例**

```python
selected = selection.fit_selector(samples, method='ModeSelector',
                                  options={'threshold': 0.98})
```

## 基数筛选 `CardinalitySelector`

限制类别字段的不同取值数，控制高基数类别进入模型。

- 输入　`in` → `data`。接收 数据表 / 分类样本 / 特征流水线
- 输出　筛后数据 out 与已拟合筛选器 fitted

将建模样本接到 in，在训练分区拟合并对评估分区复用。也可单接一张表，此时在整张输入表上拟合。out 接后续训练，fitted 可接「应用筛选结果」。

底层 API　`hscredit.core.selectors.CardinalitySelector`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.threshold` | `10` | 基数阈值，默认为10 |
| `options.dropna` | `True` | 是否在统计唯一值数量时排除NaN，默认为True |
| `options.include` | `None` | 默认值为 None 。强制保留的特征列表，这些特征无论如何都会被保留 |
| `options.exclude` | `None` | 默认值为 None 。强制剔除的特征列表，这些特征无论如何都会被剔除 |
| `options.force_drop` | `None` | 默认值为 None 。强制剔除的特征列表，效果与 exclude 合并 |
| `options.n_jobs` | `1` | 并行总预算，默认 -1 自动按物理核与工作量调度； 1 或 None 为串行， |

**调用示例**

```python
selected = selection.fit_selector(samples, method='CardinalitySelector',
                                  options={'threshold': 30})
```

## 方差筛选 `VarianceSelector`

保留训练方差高于阈值的特征。阈值为零可去掉常量。

- 输入　`in` → `data`。接收 数据表 / 分类样本 / 特征流水线
- 输出　筛后数据 out 与已拟合筛选器 fitted

将建模样本接到 in，在训练分区拟合并对评估分区复用。也可单接一张表，此时在整张输入表上拟合。out 接后续训练，fitted 可接「应用筛选结果」。

底层 API　`hscredit.core.selectors.VarianceSelector`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.threshold` | `0.0` | 方差阈值，默认为0.0 |
| `options.include` | `None` | 默认值为 None 。强制保留的特征列表，这些特征无论如何都会被保留 |
| `options.exclude` | `None` | 默认值为 None 。强制剔除的特征列表，这些特征无论如何都会被剔除 |
| `options.force_drop` | `None` | 默认值为 None 。强制剔除的特征列表，效果与 exclude 合并 |
| `options.n_jobs` | `1` | 并行总预算，默认 -1 自动按物理核与工作量调度； 1 或 None 为串行， |
| `options.bin_params` | `None` | 默认值为 None 。可选的 OptimalBinning 构造参数字典。未传入 binner 时 |

**调用示例**

```python
selected = selection.fit_selector(samples, method='VarianceSelector',
                                  options={'threshold': 0.0})
```

## 相关性筛选 `CorrSelector`

在相关字段中按优先指标保留代表列，限制重复信息。

- 输入　`in` → `data`。接收 数据表 / 分类样本 / 特征流水线
- 输出　筛后数据 out 与已拟合筛选器 fitted

将建模样本接到 in，在训练分区拟合并对评估分区复用。也可单接一张表，此时在整张输入表上拟合。out 接后续训练，fitted 可接「应用筛选结果」。

底层 API　`hscredit.core.selectors.CorrSelector`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.threshold` | `0.7` | 筛选阈值，不同筛选器含义不同 |
| `options.method` | `'spearman'` | 相关性计算方法，默认为'spearman' |
| `options.metric` | `'iv'` | 用于决定保留哪个特征的指标，默认为'iv' |
| `options.weights` | `None` | 特征权重，用于决定保留哪个特征，默认为None |
| `options.bin_params` | 见节点初始配置 | 可选的 OptimalBinning 构造参数字典； binner 优先 |
| `options.include` | `None` | 强制保留的特征列表，这些特征无论如何都会被保留 |

**调用示例**

```python
selected = selection.fit_selector(samples, method='CorrSelector',
                                  options={'threshold': 0.8, 'method': 'spearman'})
```

## VIF筛选 `VIFSelector`

按方差膨胀因子迭代剔除共线字段，max_iter 限制迭代次数。

- 输入　`in` → `data`。接收 数据表 / 分类样本 / 特征流水线
- 输出　筛后数据 out 与已拟合筛选器 fitted

将建模样本接到 in，在训练分区拟合并对评估分区复用。也可单接一张表，此时在整张输入表上拟合。out 接后续训练，fitted 可接「应用筛选结果」。

底层 API　`hscredit.core.selectors.VIFSelector`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.threshold` | `4.0` | 筛选阈值，不同筛选器含义不同 |
| `options.missing` | `-1.0` | 缺失值填充值，默认为-1 |
| `options.max_iter` | `100` | 最大迭代次数，默认为100 |
| `options.include` | `None` | 强制保留的特征列表，这些特征无论如何都会被保留 |
| `options.exclude` | `None` | 强制剔除的特征列表，这些特征无论如何都会被剔除 |
| `options.force_drop` | `None` | 强制剔除的特征列表，效果与 exclude 合并 |

**调用示例**

```python
selected = selection.fit_selector(samples, method='VIFSelector',
                                  options={'threshold': 5.0})
```

## IV值筛选 `IVSelector`

按单变量信息价值衡量分类区分度，threshold 设置保留门槛。

- 输入　`in` → `data`。接收 数据表 / 分类样本 / 特征流水线
- 输出　筛后数据 out 与已拟合筛选器 fitted

将建模样本接到 in，在训练分区拟合并对评估分区复用。也可单接一张表，此时在整张输入表上拟合。out 接后续训练，fitted 可接「应用筛选结果」。

底层 API　`hscredit.core.selectors.IVSelector`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.threshold` | `0.02` | IV 保留阈值， IV >= threshold 的特征被保留，默认为 0.02 |
| `options.regularization` | `1.0` | 计算 WOE/IV 时的加性平滑系数，避免某类别好/坏样本数为 0 |
| `options.include` | `None` | 默认值为 None 。强制保留的特征列表，这些特征无论如何都会被保留 |
| `options.exclude` | `None` | 默认值为 None 。强制剔除的特征列表，这些特征无论如何都会被剔除 |
| `options.force_drop` | `None` | 默认值为 None 。强制剔除的特征列表，效果与 exclude 合并 |
| `options.n_jobs` | `1` | 并行总预算，默认 -1 自动按物理核与工作量调度； 1 或 None 为串行， |

**调用示例**

```python
selected = selection.fit_selector(samples, method='IVSelector',
                                  options={'threshold': 0.02})
```

## KS值筛选 `KSSelector`

计算好坏样本经验分布的最大距离，筛除区分度不足的变量。

- 输入　`in` → `data`。接收 数据表 / 分类样本 / 特征流水线
- 输出　筛后数据 out 与已拟合筛选器 fitted

将建模样本接到 in，在训练分区拟合并对评估分区复用。也可单接一张表，此时在整张输入表上拟合。out 接后续训练，fitted 可接「应用筛选结果」。

底层 API　`hscredit.core.selectors.KSSelector`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.threshold` | `0.1` | KS 保留阈值，范围为 [0, 1]，默认为 0.1；等于阈值时保留 |
| `options.include` | `None` | 默认值为 None 。强制保留的字段，遵循基类约定跳过指标计算 |
| `options.exclude` | `None` | 默认值为 None 。强制剔除的字段，优先于 include，跳过指标计算 |
| `options.force_drop` | `None` | 默认值为 None 。额外强制剔除字段，与 exclude 合并 |
| `options.n_jobs` | `1` | 并行总预算，默认 -1 自动按物理核与工作量调度； 1 或 None 为串行， |
| `options.bin_params` | `None` | 默认值为 None 。可选 OptimalBinning 构造参数，binner 优先 |

**调用示例**

```python
selected = selection.fit_selector(samples, method='KSSelector',
                                  options={'threshold': 0.05})
```

## LIFT筛选 `LiftSelector`

衡量头部样本相对总体的目标改善程度，ratio 控制头部覆盖范围。

- 输入　`in` → `data`。接收 数据表 / 分类样本 / 特征流水线
- 输出　筛后数据 out 与已拟合筛选器 fitted

将建模样本接到 in，在训练分区拟合并对评估分区复用。也可单接一张表，此时在整张输入表上拟合。out 接后续训练，fitted 可接「应用筛选结果」。

底层 API　`hscredit.core.selectors.LiftSelector`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.ratio` | `0.1` | LIFT计算的覆盖率，默认0.10（即LIFT@10%） |
| `options.direction` | `'auto'` | 方向模式，默认'auto' |
| `options.threshold` | `0.5` | 目标方向的改善得分阈值，默认0.5 |
| `options.include` | `None` | 默认值为 None 。强制保留的特征列表 |
| `options.exclude` | `None` | 默认值为 None 。强制剔除的特征列表 |
| `options.force_drop` | `None` | 默认值为 None 。强制剔除的特征列表，效果与 exclude 合并 |

**调用示例**

```python
selected = selection.fit_selector(samples, method='LiftSelector',
                                  options={'ratio': 0.1, 'direction': 'auto'})
```

## PSI筛选 `PSISelector`

比较拟合数据和对照集的字段分布，以 PSI 筛除漂移明显的字段。

- 输入　`in` → `data`。`reference` → `reference`。接收 数据表 / 分类样本 / 特征流水线
- 输出　筛后数据 out 与已拟合筛选器 fitted

将建模样本接到 in，在训练分区拟合并对评估分区复用。也可单接一张表，此时在整张输入表上拟合。out 接后续训练，fitted 可接「应用筛选结果」。 reference 接含相同候选字段的独立对照集。

底层 API　`hscredit.core.selectors.PSISelector`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.threshold` | `0.25` | PSI阈值，默认为0.25 |
| `options.n_splits` | `5` | 默认值为 5 。交叉验证折数，用于计算PSI |
| `options.psi_bins` | `10` | 连续变量分箱数，默认为10；低基数/类别变量按类别对齐 |
| `options.random_state` | `42` | 默认值为 42 。未传 OOT 时交叉分折的随机种子 |
| `options.include` | `None` | 默认值为 None 。强制保留的特征列表，这些特征无论如何都会被保留 |
| `options.exclude` | `None` | 默认值为 None 。强制剔除的特征列表，这些特征无论如何都会被剔除 |

**调用示例**

```python
selected = selection.fit_selector(samples, reference=reference, method='PSISelector',
                                  options={'threshold': 0.25})
```

## 互信息筛选 `MutualInfoSelector`

以特征与目标的互信息筛选可能具有非线性关系的变量。

- 输入　`in` → `data`。接收 数据表 / 分类样本 / 特征流水线
- 输出　筛后数据 out 与已拟合筛选器 fitted

将建模样本接到 in，在训练分区拟合并对评估分区复用。也可单接一张表，此时在整张输入表上拟合。out 接后续训练，fitted 可接「应用筛选结果」。

底层 API　`hscredit.core.selectors.MutualInfoSelector`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.n_neighbors` | `3` | 邻居数，用于估计互信息，默认为3 |
| `options.threshold` | `0.0` | 互信息阈值，默认为0.0 |
| `options.random_state` | `42` | 默认值为 42 。随机种子；None 使用稳定基准 0，负数和超大整数会归一化到合法范围 |
| `options.include` | `None` | 默认值为 None 。强制保留的特征列表，这些特征无论如何都会被保留 |
| `options.exclude` | `None` | 默认值为 None 。强制剔除的特征列表，这些特征无论如何都会被剔除 |
| `options.force_drop` | `None` | 默认值为 None 。强制剔除的特征列表，效果与 exclude 合并 |

**调用示例**

```python
selected = selection.fit_selector(samples, method='MutualInfoSelector',
                                  options={'n_neighbors': 3})
```

## 卡方检验筛选 `Chi2Selector`

用卡方统计量衡量特征与分类目标的关联。

- 输入　`in` → `data`。接收 数据表 / 分类样本 / 特征流水线
- 输出　筛后数据 out 与已拟合筛选器 fitted

将建模样本接到 in，在训练分区拟合并对评估分区复用。也可单接一张表，此时在整张输入表上拟合。out 接后续训练，fitted 可接「应用筛选结果」。

底层 API　`hscredit.core.selectors.Chi2Selector`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.k` | `'all'` | 保留的特征数，默认为'all' |
| `options.threshold` | `0.0` | 得分阈值，默认为0.0 |
| `options.missing` | `-99.0` | 缺失值处理方式。数值则直接填充；字符串 'mean' / 'min' / 'max' 按列统计量填充； |
| `options.include` | `None` | 默认值为 None 。强制保留的特征列表，这些特征无论如何都会被保留 |
| `options.exclude` | `None` | 默认值为 None 。强制剔除的特征列表，这些特征无论如何都会被剔除 |
| `options.force_drop` | `None` | 默认值为 None 。强制剔除的特征列表，效果与 exclude 合并 |

**调用示例**

```python
selected = selection.fit_selector(samples, method='Chi2Selector',
                                  options={'k': 1})
```

## F检验筛选 `FTestSelector`

按类别间与类别内的方差差异计算 F 统计量。

- 输入　`in` → `data`。接收 数据表 / 分类样本 / 特征流水线
- 输出　筛后数据 out 与已拟合筛选器 fitted

将建模样本接到 in，在训练分区拟合并对评估分区复用。也可单接一张表，此时在整张输入表上拟合。out 接后续训练，fitted 可接「应用筛选结果」。

底层 API　`hscredit.core.selectors.FTestSelector`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.k` | `'all'` | 保留的特征数，默认为'all' |
| `options.threshold` | `0.0` | F值阈值，默认为0.0 |
| `options.percentile` | `None` | 保留的特征百分比，默认为None |
| `options.include` | `None` | 默认值为 None 。强制保留的特征列表，这些特征无论如何都会被保留 |
| `options.exclude` | `None` | 默认值为 None 。强制剔除的特征列表，这些特征无论如何都会被剔除 |
| `options.force_drop` | `None` | 默认值为 None 。强制剔除的特征列表，效果与 exclude 合并 |

**调用示例**

```python
selected = selection.fit_selector(samples, method='FTestSelector',
                                  options={'k': 1})
```

## 稳定性感知筛选 `StabilityAwareSelector`

结合训练区分度和跨样本稳定性进行筛选。

- 输入　`in` → `data`。`reference` → `reference`。接收 数据表 / 分类样本 / 特征流水线
- 输出　筛后数据 out 与已拟合筛选器 fitted

将建模样本接到 in，在训练分区拟合并对评估分区复用。也可单接一张表，此时在整张输入表上拟合。out 接后续训练，fitted 可接「应用筛选结果」。 reference 接含相同候选字段的独立对照集。

底层 API　`hscredit.core.selectors.StabilityAwareSelector`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.iv_threshold` | `0.02` | IV下限，默认 0.02 |
| `options.psi_threshold` | `0.25` | PSI上限，默认 0.25 |
| `options.score_threshold` | `0.0` | 综合评分下限，默认 0.0 |
| `options.iv_weight` | `0.6` | IV 在综合评分中的权重，默认 0.6 |
| `options.psi_weight` | `0.4` | PSI 在综合评分中的权重，默认 0.4 |
| `options.psi_bins` | `10` | PSI 分箱数，默认 10 |

**调用示例**

```python
selected = selection.fit_selector(samples, reference=reference, method='StabilityAwareSelector',
                                  options={'iv_threshold': 0.02, 'psi_threshold': 0.25})
```

## RFE筛选 `RFESelector`

用基础估计器逐轮消除低重要性字段，直至达到目标数量。

- 输入　`in` → `data`。接收 数据表 / 分类样本 / 特征流水线
- 输出　筛后数据 out 与已拟合筛选器 fitted

将建模样本接到 in，在训练分区拟合并对评估分区复用。也可单接一张表，此时在整张输入表上拟合。out 接后续训练，fitted 可接「应用筛选结果」。

底层 API　`hscredit.core.selectors.RFESelector`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.n_features_to_select` | `10` | 保留的特征数，默认为10 |
| `options.step` | `1` | 每次剔除的特征数，默认为1 |
| `options.include` | `None` | 强制保留的特征列表，这些特征无论如何都会被保留 |
| `options.exclude` | `None` | 强制剔除的特征列表，这些特征无论如何都会被剔除 |
| `options.force_drop` | `None` | 强制剔除的特征列表，效果与 exclude 合并 |
| `options.n_jobs` | `1` | 并行工作数，默认为 -1；None 沿用旧串行行为 |

**调用示例**

```python
selected = selection.fit_selector(samples, method='RFESelector',
                                  options={'n_features_to_select': 1})
```

## 逐步筛选 `SequentialFeatureSelector`

按交叉验证得分逐步加入或删除变量。

- 输入　`in` → `data`。接收 数据表 / 分类样本 / 特征流水线
- 输出　筛后数据 out 与已拟合筛选器 fitted

将建模样本接到 in，在训练分区拟合并对评估分区复用。也可单接一张表，此时在整张输入表上拟合。out 接后续训练，fitted 可接「应用筛选结果」。

底层 API　`hscredit.core.selectors.SequentialFeatureSelector`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.direction` | `'forward'` | 方向，默认为'forward' |
| `options.n_features_to_select` | `'auto'` | 保留的特征数，默认为'auto' |
| `options.cv` | `5` | 交叉验证折数，默认为5 |
| `options.scoring` | `None` | 评分指标，默认为None |
| `options.include` | `None` | 强制保留的特征列表，这些特征无论如何都会被保留 |
| `options.exclude` | `None` | 强制剔除的特征列表，这些特征无论如何都会被剔除 |

**调用示例**

```python
selected = selection.fit_selector(samples, method='SequentialFeatureSelector',
                                  options={'direction': 'forward', 'n_features_to_select': 1, 'cv': 3})
```

## 逐步回归筛选 `StepwiseSelector`

在逐步回归中用信息准则评价变量的加入或剔除。

- 输入　`in` → `data`。接收 数据表 / 分类样本 / 特征流水线
- 输出　筛后数据 out 与已拟合筛选器 fitted

将建模样本接到 in，在训练分区拟合并对评估分区复用。也可单接一张表，此时在整张输入表上拟合。out 接后续训练，fitted 可接「应用筛选结果」。

底层 API　`hscredit.core.selectors.StepwiseSelector`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.direction` | `'both'` | 选择方向，默认为'both' |
| `options.criterion` | `'aic'` | 筛选准则，默认为'aic' |
| `options.estimator` | `'logit'` | 评估器类型，默认为'logit' |
| `options.max_features` | `None` | 最大特征数量，默认为None（不限制） |
| `options.p_enter` | `0.01` | 前向进入阈值，默认为0.01 |
| `options.p_remove` | `0.01` | 后向剔除阈值，默认为0.01 |

**调用示例**

```python
selected = selection.fit_selector(samples, method='StepwiseSelector',
                                  options={'direction': 'both', 'criterion': 'aic'})
```

## Boruta筛选 `BorutaSelector`

将原变量与随机影子变量的重要性比较，识别稳定有用的特征。

- 输入　`in` → `data`。接收 数据表 / 分类样本 / 特征流水线
- 输出　筛后数据 out 与已拟合筛选器 fitted

将建模样本接到 in，在训练分区拟合并对评估分区复用。也可单接一张表，此时在整张输入表上拟合。out 接后续训练，fitted 可接「应用筛选结果」。

底层 API　`hscredit.core.selectors.BorutaSelector`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.max_iter` | `100` | 最大迭代次数，默认为100 |
| `options.estimator` | `'auto'` | 计算特征重要性或搜索字段组合时使用的分类器 |
| `options.n_estimators` | `100` | 树的数量，默认为100 |
| `options.random_state` | `42` | 默认值为 42 。随机种子 |
| `options.alpha` | `0.05` | 多重检验校正前的显著性水平，默认为0.05 |
| `options.include` | `None` | 强制保留的特征列表，这些特征无论如何都会被保留 |

**调用示例**

```python
selected = selection.fit_selector(samples, method='BorutaSelector',
                                  options={'max_iter': 20})
```

## 特征重要性筛选 `FeatureImportanceSelector`

拟合基础估计器并按训练得到的重要性筛选。

- 输入　`in` → `data`。接收 数据表 / 分类样本 / 特征流水线
- 输出　筛后数据 out 与已拟合筛选器 fitted

将建模样本接到 in，在训练分区拟合并对评估分区复用。也可单接一张表，此时在整张输入表上拟合。out 接后续训练，fitted 可接「应用筛选结果」。

底层 API　`hscredit.core.selectors.FeatureImportanceSelector`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.estimator` | `'random_forest'` | 计算特征重要性或搜索字段组合时使用的分类器 |
| `options.threshold` | `0.0` | 筛选阈值，不同筛选器含义不同 |
| `options.importance_getter` | `'auto'` | 重要性获取方式，默认为'auto' |
| `options.include` | `None` | 强制保留的特征列表，这些特征无论如何都会被保留 |
| `options.exclude` | `None` | 强制剔除的特征列表，这些特征无论如何都会被剔除 |
| `options.force_drop` | `None` | 强制剔除的特征列表，效果与 exclude 合并 |

**调用示例**

```python
selected = selection.fit_selector(samples, method='FeatureImportanceSelector',
                                  options={'estimator': 'random_forest'})
```

## 零重要性筛选 `NullImportanceSelector`

打乱标签反复估计随机重要性，再与真实标签下的重要性比较。

- 输入　`in` → `data`。接收 数据表 / 分类样本 / 特征流水线
- 输出　筛后数据 out 与已拟合筛选器 fitted

将建模样本接到 in，在训练分区拟合并对评估分区复用。也可单接一张表，此时在整张输入表上拟合。out 接后续训练，fitted 可接「应用筛选结果」。

底层 API　`hscredit.core.selectors.NullImportanceSelector`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.n_runs` | `5` | 置换次数，默认为5 |
| `options.cv` | `5` | 交叉验证折数，默认为5 |
| `options.threshold` | `0.0` | 筛选阈值，不同筛选器含义不同 |
| `options.random_state` | `42` | 默认值为 42 。随机种子 |
| `options.include` | `None` | 强制保留的特征列表，这些特征无论如何都会被保留 |
| `options.exclude` | `None` | 强制剔除的特征列表，这些特征无论如何都会被剔除 |

**调用示例**

```python
selected = selection.fit_selector(samples, method='NullImportanceSelector',
                                  options={'n_runs': 3, 'cv': 3})
```

## 评分卡特征粗筛 `ScorecardFeatureSelection`

按评分卡流程组合缺失、集中度、IV 和相关性等筛选步骤。

- 输入　`in` → `data`。接收 数据表 / 分类样本 / 特征流水线
- 输出　筛后数据 out 与已拟合筛选器 fitted

将建模样本接到 in，在训练分区拟合并对评估分区复用。也可单接一张表，此时在整张输入表上拟合。out 接后续训练，fitted 可接「应用筛选结果」。

底层 API　`hscredit.core.selectors.ScorecardFeatureSelection`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.null_threshold` | `0.95` | 缺失率阈值，默认为0.95；设为None可关闭该阶段 |
| `options.corr_threshold` | `0.7` | 相关性阈值，默认为0.7；设为None可关闭该阶段 |
| `options.iv_threshold` | `0.02` | IV阈值，默认为0.02；设为None可关闭该阶段 |
| `options.mode_threshold` | `0.95` | 单一值占比阈值，默认为0.95；设为None可关闭该阶段 |
| `options.corr_method` | `'pearson'` | 相关系数计算方法，默认为'pearson' |
| `options.corr_metric` | `'iv'` | 相关性筛选的保留指标，默认为'iv' |

**调用示例**

```python
selected = selection.fit_selector(samples, method='ScorecardFeatureSelection',
                                  options={'null_threshold': 0.95, 'corr_threshold': 0.8})
```

## 组合特征筛选 `CompositeFeatureSelector`

嵌套多种筛选器，按顺序或保留字段的交集组合。

- 输入　`in` → `data`。`reference` → `reference`。接收 数据表 / 分类样本 / 特征流水线
- 输出　筛后数据 out 与已拟合筛选器 fitted

将建模样本接到 in，在训练分区拟合并对评估分区复用。也可单接一张表，此时在整张输入表上拟合。out 接后续训练，fitted 可接「应用筛选结果」。 reference 接含相同候选字段的独立对照集。

底层 API　`hscredit.core.selectors.CompositeFeatureSelector`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options` | 见节点初始配置 | 传给本节点对应的算法构造器。 |
| `options.strategy` | `'sequential'` | 组合策略，默认为 'sequential' |
| `options.include` | `None` | 强制保留的特征列表 |
| `options.exclude` | `None` | 强制剔除的特征列表 |
| `options.bin_params` | `None` | 可选的 OptimalBinning 构造参数 |
| `options.n_jobs` | `1` | 并行总预算，默认 -1 自动按物理核与工作量调度； 1 或 None 为串行， |
| `options.parallel_backend` | `None` | joblib 后端名称，默认 None 由模块选择；常用 "threading" 、 |

**调用示例**

```python
selected = selection.fit_selector(samples, reference=reference, method='CompositeFeatureSelector',
                                  options={'strategy': 'sequential', 'selectors': [{'method': 'NullSelector'}, {'method': 'VarianceSelector'}]})
```
