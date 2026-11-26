# 分箱器算子

[算子目录与公共示例环境](index.md)

各段代码独立使用公共示例变量。可选算法的可用状态和完整构造参数见本机节点属性。

## 最优分箱（历史节点） `bin_features`

按训练样本的分位点切分，让各箱样本量接近。重复取值可能合并边界。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

输入有标签的建模样本。max_bins 控制箱数上限。在下游模型训练时拟合切点并输出箱编号，可继续接 WOE 编码。

底层 API　`hscredit.core.binning.OptimalBinning`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `method` | `'quantile'` | 分箱方法 可选 quantile、uniform、tree。 |
| `max_bins` | `5` | 最大箱数 |

**调用示例**

```python
binned_samples = flow.bin_features(samples, method='quantile', max_bins=4)
```

## 等距分箱 `UniformBinning`

按取值范围等宽切分，极端值会改变每个区间的跨度。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

输入有标签的建模样本。max_bins 控制箱数上限。在下游模型训练时拟合切点并输出箱编号，可继续接 WOE 编码。

底层 API　`hscredit.core.binning.OptimalBinning`、`hscredit.core.binning.UniformBinning`

固定算法　`method='uniform'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `max_bins` | `5` | 最大箱数 |
| `options.min_n_bins` | `1` | 最小分箱数，默认为2 |
| `options.min_bin_size` | `1` | 每箱最小样本数或占比，默认为0.01；None表示不限制最小样本数 |
| `options.max_bin_size` | `None` | 每箱最大样本数或占比，默认为None（不限制） |
| `options.min_bad_rate` | `0.0` | 每箱最小坏样本率，默认为0.0。坏样本率低于该值的分箱将与相邻 |
| `options.monotonic` | `False` | 坏样本率单调性约束，默认为False |
| `options.missing_separate` | `True` | 是否将缺失值单独分为一箱，默认为True |

**调用示例**

```python
binned_samples = flow.bin_features(samples, method='uniform', max_bins=4)
```

## 等频分箱 `QuantileBinning`

按训练样本的分位点切分，让各箱样本量接近。重复取值可能合并边界。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

输入有标签的建模样本。max_bins 控制箱数上限。在下游模型训练时拟合切点并输出箱编号，可继续接 WOE 编码。

底层 API　`hscredit.core.binning.OptimalBinning`、`hscredit.core.binning.QuantileBinning`

固定算法　`method='quantile'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `max_bins` | `5` | 最大箱数 |
| `options.min_n_bins` | `1` | 最小分箱数，默认为2 |
| `options.quantiles` | `None` | 自定义分位点列表，如[0, 0.2, 0.5, 0.8, 1.0]，默认为None |
| `options.force_numerical` | `False` | 是否强制作为数值型处理，默认为False（自动识别类别型） |
| `options.min_bin_size` | `1` | 每箱最小样本数或占比，默认为0.01；None表示不限制最小样本数 |
| `options.max_bin_size` | `None` | 每箱最大样本数或占比，默认为None（不限制） |
| `options.min_bad_rate` | `0.0` | 每箱最小坏样本率，默认为0.0。坏样本率低于该值的分箱将与相邻 |

**调用示例**

```python
binned_samples = flow.bin_features(samples, method='quantile', max_bins=4)
```

## 决策树分箱 `TreeBinning`

通过监督决策树学习有区分度的阈值，切点依赖训练标签。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

输入有标签的建模样本。max_bins 控制箱数上限。在下游模型训练时拟合切点并输出箱编号，可继续接 WOE 编码。

底层 API　`hscredit.core.binning.OptimalBinning`、`hscredit.core.binning.TreeBinning`

固定算法　`method='tree'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `max_bins` | `5` | 最大箱数 |
| `options.max_depth` | `5` | 决策树最大深度，默认为5（越大切分越细） |
| `options.max_leaf_nodes` | `None` | 最大叶子节点数（约等于最大分箱数上限），默认为None |
| `options.min_samples_leaf` | `0.05` | 叶子节点最小样本数（ <1 为占比， >=1 为绝对数），默认为0.05 |
| `options.min_n_bins` | `1` | 最小分箱数，默认为2 |
| `options.force_numerical` | `False` | 是否强制作为数值型处理，默认为False |
| `options.min_bin_size` | `1` | 每箱最小样本数或占比，默认为0.01；None表示不限制最小样本数 |

**调用示例**

```python
binned_samples = flow.bin_features(samples, method='tree', max_bins=4)
```

## 卡方分箱 `ChiMergeBinning`

按卡方统计量合并类别分布相近的相邻区间。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

输入有标签的建模样本。max_bins 控制箱数上限。在下游模型训练时拟合切点并输出箱编号，可继续接 WOE 编码。

底层 API　`hscredit.core.binning.OptimalBinning`、`hscredit.core.binning.ChiMergeBinning`

固定算法　`method='chi'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `max_bins` | `5` | 最大箱数 |
| `options.min_n_bins` | `1` | 最小分箱数，默认为2 |
| `options.min_chi2_threshold` | `None` | 卡方合并阈值（停止合并的下限），默认为 None 。 |
| `options.significance_level` | `0.05` | 显著性水平，用于在 min_chi2_threshold 为 None 时 |
| `options.min_bin_size` | `1` | 每箱最小样本数或占比，默认为0.01；None表示不限制最小样本数 |
| `options.max_bin_size` | `None` | 每箱最大样本数或占比，默认为None（不限制） |
| `options.min_bad_rate` | `0.0` | 每箱最小坏样本率，默认为0.0。坏样本率低于该值的分箱将与相邻 |

**调用示例**

```python
binned_samples = flow.bin_features(samples, method='chi', max_bins=4)
```

## 最优 KS分箱 `BestKSBinning`

选择能拉开好坏样本累计分布差异的切点。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

输入有标签的建模样本。max_bins 控制箱数上限。在下游模型训练时拟合切点并输出箱编号，可继续接 WOE 编码。

底层 API　`hscredit.core.binning.OptimalBinning`、`hscredit.core.binning.BestKSBinning`

固定算法　`method='best_ks'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `max_bins` | `5` | 最大箱数 |
| `options.min_n_bins` | `1` | 最小分箱数，默认为2 |
| `options.min_bin_size` | `1` | 每箱最小样本数或占比，默认为0.01；None表示不限制最小样本数 |
| `options.max_bin_size` | `None` | 每箱最大样本数或占比，默认为None（不限制） |
| `options.min_bad_rate` | `0.0` | 每箱最小坏样本率，默认为0.0。坏样本率低于该值的分箱将与相邻 |
| `options.monotonic` | `False` | 坏样本率单调性约束，默认为False |
| `options.missing_separate` | `True` | 是否将缺失值单独分为一箱，默认为True |

**调用示例**

```python
binned_samples = flow.bin_features(samples, method='best_ks', max_bins=4)
```

## 最优 IV分箱 `BestIVBinning`

搜索能提高信息价值的切点。可在独立评估集检查 IV 稳定性。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

输入有标签的建模样本。max_bins 控制箱数上限。在下游模型训练时拟合切点并输出箱编号，可继续接 WOE 编码。

底层 API　`hscredit.core.binning.OptimalBinning`、`hscredit.core.binning.BestIVBinning`

固定算法　`method='best_iv'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `max_bins` | `5` | 最大箱数 |
| `options.min_n_bins` | `1` | 最小分箱数，默认为2 |
| `options.min_bin_size` | `1` | 每箱最小样本数或占比，默认为0.01；None表示不限制最小样本数 |
| `options.max_bin_size` | `None` | 每箱最大样本数或占比，默认为None（不限制） |
| `options.min_bad_rate` | `0.0` | 每箱最小坏样本率，默认为0.0。坏样本率低于该值的分箱将与相邻 |
| `options.monotonic` | `False` | 坏样本率单调性约束，默认为False |
| `options.missing_separate` | `True` | 是否将缺失值单独分为一箱，默认为True |

**调用示例**

```python
binned_samples = flow.bin_features(samples, method='best_iv', max_bins=4)
```

## MDLP分箱 `MDLPBinning`

根据标签信息增益和最小描述长度准则判断是否继续切分。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

输入有标签的建模样本。max_bins 控制箱数上限。在下游模型训练时拟合切点并输出箱编号，可继续接 WOE 编码。

底层 API　`hscredit.core.binning.OptimalBinning`、`hscredit.core.binning.MDLPBinning`

固定算法　`method='mdlp'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `max_bins` | `5` | 最大箱数 |
| `options.min_n_bins` | `1` | 最小分箱数，默认为2 |
| `options.min_samples_split` | `2` | 分割内部节点所需的最小样本数，默认为2 |
| `options.min_samples_leaf` | `2` | 叶子节点所需的最小样本数，默认为2 |
| `options.max_candidates` | `32` | 每次评估的最大候选切分点数，默认为32 |
| `options.min_iv_gain` | `0.0001` | 最小IV增益阈值，默认为0.0001（降低以允许更多分箱） |
| `options.force_min_bins` | `True` | 是否强制满足最小分箱数，默认为True |

**调用示例**

```python
binned_samples = flow.bin_features(samples, method='mdlp', max_bins=4)
```

## 运筹优化分箱 `ORBinning`

在候选预分箱上求解带箱数和箱大小约束的优化问题。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

输入有标签的建模样本。max_bins 控制箱数上限。在下游模型训练时拟合切点并输出箱编号，可继续接 WOE 编码。

底层 API　`hscredit.core.binning.OptimalBinning`、`hscredit.core.binning.ORBinning`

固定算法　`method='or_tools'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `max_bins` | `5` | 最大箱数 |
| `options.min_n_bins` | `1` | 最小分箱数，默认为2 |
| `options.min_bin_size` | `1` | 每箱最小样本数或占比，默认为0.01；None表示不限制最小样本数 |
| `options.max_bin_size` | `None` | 每箱最大样本数或占比，默认为None（不限制） |
| `options.min_bad_rate` | `0.0` | 每箱最小坏样本率，默认为0.0。坏样本率低于该值的分箱将与相邻 |
| `options.monotonic` | `False` | 坏样本率单调性约束，默认为False |
| `options.objective` | `None` | or_tools、cp_sat、genetic 的优化目标名称或回调，默认 None 使用对应方法的原生默认目标。 |

**调用示例**

```python
binned_samples = flow.bin_features(samples, method='or_tools', max_bins=4)
```

## 约束规划分箱 `CPSATBinning`

用约束规划求解预分箱组合，适合需要显式优化目标和约束的场景。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

输入有标签的建模样本。max_bins 控制箱数上限。在下游模型训练时拟合切点并输出箱编号，可继续接 WOE 编码。

底层 API　`hscredit.core.binning.OptimalBinning`、`hscredit.core.binning.CPSATBinning`

固定算法　`method='cp_sat'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `max_bins` | `5` | 最大箱数 |
| `options.min_n_bins` | `1` | 最小分箱数，默认为2 |
| `options.min_bin_size` | `1` | 每箱最小样本数或占比，默认为0.01；None表示不限制最小样本数 |
| `options.max_bin_size` | `None` | 每箱最大样本数或占比，默认为None（不限制） |
| `options.min_bad_rate` | `0.0` | 每箱最小坏样本率，默认为0.0。坏样本率低于该值的分箱将与相邻 |
| `options.monotonic` | `False` | 坏样本率单调性约束，默认为False |
| `options.objective` | `None` | or_tools、cp_sat、genetic 的优化目标名称或回调，默认 None 使用对应方法的原生默认目标。 |

**调用示例**

```python
binned_samples = flow.bin_features(samples, method='cp_sat', max_bins=4)
```

## CART分箱 `CartBinning`

用 CART 提取连续变量的树切点，形成监督预分箱。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

输入有标签的建模样本。max_bins 控制箱数上限。在下游模型训练时拟合切点并输出箱编号，可继续接 WOE 编码。

底层 API　`hscredit.core.binning.OptimalBinning`、`hscredit.core.binning.CartBinning`

固定算法　`method='cart'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `max_bins` | `5` | 最大箱数 |
| `options.min_n_bins` | `1` | 最小分箱数，默认为2 |
| `options.min_bin_size` | `1` | 每箱最小样本数或占比，默认为0.01；None表示不限制最小样本数 |
| `options.max_bin_size` | `None` | 每箱最大样本数或占比，默认为None（不限制） |
| `options.min_bad_rate` | `0.0` | 每箱最小坏样本率，默认为0.0。坏样本率低于该值的分箱将与相邻 |
| `options.min_event_rate_diff` | `0.0` | 相邻箱最小坏样本率差异，默认为0 |
| `options.max_pvalue` | `None` | 最大 p-value 阈值，默认为None |

**调用示例**

```python
binned_samples = flow.bin_features(samples, method='cart', max_bins=4)
```

## KMeans 聚类分箱 `KMeansBinning`

根据训练取值的聚类中心确定区间边界，适合检查取值自然聚集。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

输入有标签的建模样本。max_bins 控制箱数上限。在下游模型训练时拟合切点并输出箱编号，可继续接 WOE 编码。

底层 API　`hscredit.core.binning.OptimalBinning`、`hscredit.core.binning.KMeansBinning`

固定算法　`method='kmeans'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `max_bins` | `5` | 最大箱数 |
| `options.min_n_bins` | `1` | 最小分箱数，默认为2 |
| `options.min_bin_size` | `1` | 每箱最小样本数或占比，默认为0.01；None表示不限制最小样本数 |
| `options.max_bin_size` | `None` | 每箱最大样本数或占比，默认为None（不限制） |
| `options.min_bad_rate` | `0.0` | 每箱最小坏样本率，默认为0.0。坏样本率低于该值的分箱将与相邻 |
| `options.monotonic` | `False` | 坏样本率单调性约束，默认为False |
| `options.special_codes` | `None` | 特殊值列表，默认为None |

**调用示例**

```python
binned_samples = flow.bin_features(samples, method='kmeans', max_bins=4)
```

## 单调分箱 `MonotonicBinning`

合并相邻预分箱以满足坏样本率或 WOE 的趋势约束。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

输入有标签的建模样本。max_bins 控制箱数上限。在下游模型训练时拟合切点并输出箱编号，可继续接 WOE 编码。

底层 API　`hscredit.core.binning.OptimalBinning`、`hscredit.core.binning.MonotonicBinning`

固定算法　`method='monotonic'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `max_bins` | `5` | 最大箱数 |
| `options.monotonic` | `False` | 坏样本率单调性约束，默认为False |
| `options.init_method` | `'quantile'` | 初始分箱方法，默认为'quantile' |
| `options.init_n_bins` | `20` | 初始分箱数，默认为20 |
| `options.min_n_bins` | `1` | 最小分箱数，默认为2 |
| `options.min_bin_size` | `1` | 每箱最小样本数或占比，默认为0.01；None表示不限制最小样本数 |
| `options.max_bin_size` | `None` | 每箱最大样本数或占比，默认为None（不限制） |

**调用示例**

```python
binned_samples = flow.bin_features(samples, method='monotonic', max_bins=4)
```

## 遗传算法分箱 `GeneticBinning`

用遗传搜索在候选切点组合中优化目标，计算量受搜索规模影响。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

输入有标签的建模样本。max_bins 控制箱数上限。在下游模型训练时拟合切点并输出箱编号，可继续接 WOE 编码。

底层 API　`hscredit.core.binning.OptimalBinning`、`hscredit.core.binning.GeneticBinning`

固定算法　`method='genetic'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `max_bins` | `5` | 最大箱数 |
| `options.population_size` | `50` | 种群大小，默认为50 |
| `options.generations` | `100` | 迭代代数，默认为100 |
| `options.mutation_rate` | `0.1` | 变异率，默认为0.1 |
| `options.crossover_rate` | `0.8` | 交叉率，默认为0.8 |
| `options.elitism_rate` | `0.1` | 精英保留率（每代直接保留的最优个体比例），默认为0.1 |
| `options.objective` | `None` | or_tools、cp_sat、genetic 的优化目标名称或回调，默认 None 使用对应方法的原生默认目标。 |

**调用示例**

```python
binned_samples = flow.bin_features(samples, method='genetic', max_bins=4)
```

## 平滑分箱 `SmoothBinning`

按平滑后的箱内统计量合并区间，减轻低频箱的坏率波动。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

输入有标签的建模样本。max_bins 控制箱数上限。在下游模型训练时拟合切点并输出箱编号，可继续接 WOE 编码。

底层 API　`hscredit.core.binning.OptimalBinning`、`hscredit.core.binning.SmoothBinning`

固定算法　`method='smooth'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `max_bins` | `5` | 最大箱数 |
| `options.smoothing_param` | `0.5` | 平滑强度参数（越大越向先验收缩），默认为0.5 |
| `options.min_n_bins` | `1` | 最小分箱数，默认为2 |
| `options.min_bin_size` | `1` | 每箱最小样本数或占比，默认为0.01；None表示不限制最小样本数 |
| `options.max_bin_size` | `None` | 每箱最大样本数或占比，默认为None（不限制） |
| `options.min_bad_rate` | `0.0` | 每箱最小坏样本率，默认为0.0。坏样本率低于该值的分箱将与相邻 |
| `options.prior_bad_rate` | `None` | 先验坏样本率，默认为None（使用全局坏样本率） |

**调用示例**

```python
binned_samples = flow.bin_features(samples, method='smooth', max_bins=4)
```

## 核密度分箱 `KernelDensityBinning`

从核密度曲线的谷值寻找能分隔样本聚集区的边界。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

输入有标签的建模样本。max_bins 控制箱数上限。在下游模型训练时拟合切点并输出箱编号，可继续接 WOE 编码。

底层 API　`hscredit.core.binning.OptimalBinning`、`hscredit.core.binning.KernelDensityBinning`

固定算法　`method='kernel_density'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `max_bins` | `5` | 最大箱数 |
| `options.kernel` | `'gaussian'` | 核密度估计的核函数类型，默认为 'gaussian' （高斯核，最常用且平滑） |
| `options.bandwidth` | `'adaptive_reference'` | 核密度估计带宽，默认为 'adaptive_reference' 。可取以下枚举值或具体数值： |
| `options.min_peak_height` | `0.05` | 最小峰高（相对于最大密度），默认为0.05 |
| `options.min_peak_distance` | `0.05` | 峰之间的最小距离（相对于数据范围），默认为0.05 |
| `options.min_n_bins` | `1` | 最小分箱数，默认为2 |
| `options.min_bin_size` | `1` | 每箱最小样本数或占比，默认为0.01；None表示不限制最小样本数 |

**调用示例**

```python
binned_samples = flow.bin_features(samples, method='kernel_density', max_bins=4)
```

## 最优 LIFT分箱 `BestLiftBinning`

按提升度差异寻找切点，适合识别头部或尾部风险区间。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

输入有标签的建模样本。max_bins 控制箱数上限。在下游模型训练时拟合切点并输出箱编号，可继续接 WOE 编码。

底层 API　`hscredit.core.binning.OptimalBinning`、`hscredit.core.binning.BestLiftBinning`

固定算法　`method='best_lift'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `max_bins` | `5` | 最大箱数 |
| `options.min_n_bins` | `1` | 最小分箱数，默认为2 |
| `options.min_bin_size` | `1` | 每箱最小样本数或占比，默认为0.01；None表示不限制最小样本数 |
| `options.max_bin_size` | `None` | 每箱最大样本数或占比，默认为None（不限制） |
| `options.min_bad_rate` | `0.0` | 每箱最小坏样本率，默认为0.0。坏样本率低于该值的分箱将与相邻 |
| `options.min_lift` | `0.0` | 兼容参数，仅允许0。覆盖全部样本的分箱器不能丢弃其他箱； |
| `options.monotonic` | `False` | 坏样本率单调性约束，默认为False |

**调用示例**

```python
binned_samples = flow.bin_features(samples, method='best_lift', max_bins=4)
```

## 目标坏率分箱 `TargetBadRateBinning`

按指定坏率区间或合并策略生成分箱。先确认目标坏率范围与训练样本匹配。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

输入有标签的建模样本。max_bins 控制箱数上限。在下游模型训练时拟合切点并输出箱编号，可继续接 WOE 编码。

底层 API　`hscredit.core.binning.OptimalBinning`、`hscredit.core.binning.TargetBadRateBinning`

固定算法　`method='target_bad_rate'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `max_bins` | `5` | 最大箱数 |
| `options.target_bad_rates` | `None` | 默认值为 None 。目标坏样本率边界列表，例如 [0.05, 0.10, 0.20] |
| `options.min_n_bins` | `1` | 最小分箱数，默认为2 |
| `options.min_bin_size` | `1` | 每箱最小样本数或占比，默认为0.01；None表示不限制最小样本数 |
| `options.max_bin_size` | `None` | 每箱最大样本数或占比，默认为None（不限制） |
| `options.min_bad_rate` | `0.0` | 每箱最小坏样本率，默认为0.0。坏样本率低于该值的分箱将与相邻 |
| `options.strict_mode` | `True` | 是否严格模式（严格限制边界），默认为True |

**调用示例**

```python
binned_samples = flow.bin_features(samples, method='target_bad_rate', max_bins=4)
```

## 自定义分箱器 `custom_binner`

接入已绑定的样本或筛选流水线，输出可接到 WOE 编码。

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
    return flow.bin_features(samples, max_bins=5)
"""
result = custom.run_operator('custom_binner', code, samples=samples)
```
