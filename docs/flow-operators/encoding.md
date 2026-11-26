# 编码器算子

[算子目录与公共示例环境](index.md)

各段代码独立使用公共示例变量。可选算法的可用状态和完整构造参数见本机节点属性。

## WOE 编码（历史节点） `woe_encode`

旧版流水线将类别或箱编号映射为证据权重。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

regularization 对低频类别做平滑，转换规则随下游训练模型保存。

底层 API　`hscredit.core.encoders.WOEEncoder`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `regularization` | `1.0` | 平滑系数 |

**调用示例**

```python
encoded_samples = flow.woe_encode(samples, regularization=1.0)
```

## WOE 编码 `WOEEncoder`

按好坏样本分布把类别或分箱编号转换为 WOE，平滑参数限制稀有箱的极端权重。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

features 选择要处理的列，options 传底层编码器参数。将结果接到模型节点，训练得到的映射随模型复用。

底层 API　`hscredit.core.encoders.WOEEncoder`

固定算法　`encoder='WOEEncoder'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options.regularization` | `1.0` | 正则化参数，防止除零，默认为1.0 |
| `options.woe_clip` | `5.0` | WOE值截断阈值，默认为5.0 |
| `options.handle_unknown` | `'value'` | 处理未知类别的方式，默认为'value' |
| `options.handle_missing` | `'value'` | 处理缺失值的方式，默认为'value' |
| `options.drop_invariant` | `False` | 是否删除方差为0的列，默认为False |
| `options.n_jobs` | `1` | 并行总预算，默认 -1 自动按物理核与工作量调度； 1 或 None 为串行， |

**调用示例**

```python
encoded_samples = flow.encode_features(samples, encoder='WOEEncoder',
                                       features=['age_year'], options={'regularization': 1.0})
```

## 目标编码 `TargetEncoder`

用训练目标的平滑统计量编码各类别。留出集复用训练得到的映射。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

features 选择要处理的列，options 传底层编码器参数。将结果接到模型节点，训练得到的映射随模型复用。

底层 API　`hscredit.core.encoders.TargetEncoder`

固定算法　`encoder='TargetEncoder'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options.smoothing` | `1.0` | 平滑参数，值越大收缩到全局均值的程度越大，默认为1.0 |
| `options.min_samples_leaf` | `1` | 每个类别的最小样本数，少于该值则使用全局均值，默认为1 |
| `options.noise` | `None` | 添加的高斯噪声标准差，用于防止过拟合，默认为None |
| `options.handle_unknown` | `'value'` | 处理未知类别的方式，默认为'value' |
| `options.handle_missing` | `'value'` | 处理缺失值的方式，默认为'value' |
| `options.drop_invariant` | `False` | 是否删除方差为0的列，默认为False |

**调用示例**

```python
encoded_samples = flow.encode_features(samples, encoder='TargetEncoder',
                                       features=['age_year'], options={'smoothing': 10.0})
```

## 计数编码 `CountEncoder`

用训练集中各取值的出现次数或频率替换类别。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

features 选择要处理的列，options 传底层编码器参数。将结果接到模型节点，训练得到的映射随模型复用。

底层 API　`hscredit.core.encoders.CountEncoder`

固定算法　`encoder='CountEncoder'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options.normalize` | `False` | 是否返回频率，默认为False |
| `options.min_group_size` | `None` | 将频次低于此值的类别合并为"其他"，默认为None |
| `options.handle_unknown` | `'value'` | 处理未知类别的方式，默认为'value' |
| `options.handle_missing` | `'value'` | 处理缺失值的方式，默认为'value' |
| `options.drop_invariant` | `False` | 是否删除方差为0的列，默认为False |
| `options.n_jobs` | `1` | 并行总预算，默认 -1 自动按物理核与工作量调度； 1 或 None 为串行， |

**调用示例**

```python
encoded_samples = flow.encode_features(samples, encoder='CountEncoder',
                                       features=['age_year'], options={'normalize': True})
```

## 独热编码 `OneHotEncoder`

把类别展开为独立指示列。高基数字段会增加输出维数。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

features 选择要处理的列，options 传底层编码器参数。将结果接到模型节点，训练得到的映射随模型复用。

底层 API　`hscredit.core.encoders.OneHotEncoder`

固定算法　`encoder='OneHotEncoder'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options.use_cat_names` | `True` | 是否使用类别值作为列名后缀 |
| `options.drop` | `None` | 是否删除某一列以避免多重共线性 |
| `options.handle_unknown` | `'ignore'` | 处理未知类别的方式 |
| `options.handle_missing` | `'value'` | 处理缺失值的方式 |
| `options.n_jobs` | `1` | 并行总预算，默认 -1 自动按物理核与工作量调度； 1 或 None 为串行， |
| `options.parallel_backend` | `None` | joblib 后端名称，默认 None 由模块选择；常用 "threading" 、 |

**调用示例**

```python
encoded_samples = flow.encode_features(samples, encoder='OneHotEncoder',
                                       features=['age_year'], options={'use_cat_names': True})
```

## 序数编码 `OrdinalEncoder`

为训练中的类别分配整数编码。在评估分区沿用同一类别映射。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

features 选择要处理的列，options 传底层编码器参数。将结果接到模型节点，训练得到的映射随模型复用。

底层 API　`hscredit.core.encoders.OrdinalEncoder`

固定算法　`encoder='OrdinalEncoder'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options.handle_unknown` | `'value'` | 处理未知类别的方式，默认为'value' |
| `options.mapping` | `None` | 自定义映射字典，如{'col': {'a': 1, 'b': 2}}，默认为None |
| `options.handle_missing` | `'value'` | 处理缺失值的方式，默认为'value' |
| `options.drop_invariant` | `False` | 是否删除方差为0的列，默认为False |
| `options.n_jobs` | `1` | 并行总预算，默认 -1 自动按物理核与工作量调度； 1 或 None 为串行， |
| `options.parallel_backend` | `None` | joblib 后端名称，默认 None 由模块选择；常用 "threading" 、 |

**调用示例**

```python
encoded_samples = flow.encode_features(samples, encoder='OrdinalEncoder',
                                       features=['age_year'], options={'handle_unknown': 'value'})
```

## 分位数编码 `QuantileEncoder`

按类别估计目标的分位数，用分位统计量表示该类别。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

features 选择要处理的列，options 传底层编码器参数。将结果接到模型节点，训练得到的映射随模型复用。

底层 API　`hscredit.core.encoders.QuantileEncoder`

固定算法　`encoder='QuantileEncoder'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options.quantile` | `0.5` | 分位数，范围[0, 1]，默认为0.5（中位数） |
| `options.smoothing` | `1.0` | 平滑参数，默认为1.0 |
| `options.m` | `1.0` | 先验权重参数，默认为1.0 |
| `options.handle_unknown` | `'value'` | 处理未知类别的方式，默认为'value' |
| `options.handle_missing` | `'value'` | 处理缺失值的方式，默认为'value' |
| `options.drop_invariant` | `False` | 是否删除方差为0的列，默认为False |

**调用示例**

```python
encoded_samples = flow.encode_features(samples, encoder='QuantileEncoder',
                                       features=['age_year'], options={'quantile': 0.5})
```

## CatBoost 编码 `CatBoostEncoder`

用有序目标统计对类别编码，减少当前行标签直接进入自身编码的影响。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

features 选择要处理的列，options 传底层编码器参数。将结果接到模型节点，训练得到的映射随模型复用。

底层 API　`hscredit.core.encoders.CatBoostEncoder`

固定算法　`encoder='CatBoostEncoder'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options.sigma` | `None` | 添加的高斯噪声标准差，默认为None |
| `options.handle_unknown` | `'value'` | 处理未知类别的方式，默认为'value' |
| `options.handle_missing` | `'value'` | 处理缺失值的方式，默认为'value' |
| `options.drop_invariant` | `False` | 是否删除方差为0的列，默认为False |
| `options.random_state` | `None` | 随机种子，默认为None |
| `options.n_jobs` | `1` | 并行总预算，默认 -1 自动按物理核与工作量调度； 1 或 None 为串行， |

**调用示例**

```python
encoded_samples = flow.encode_features(samples, encoder='CatBoostEncoder',
                                       features=['age_year'])
```

## XGBoost 编码 `XGBoostGBMEncoder`

以指定提升树引擎学习特征转换，模型类型由节点固定。 本节点使用 xgboost。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

features 选择要处理的列，options 传底层编码器参数。将结果接到模型节点，训练得到的映射随模型复用。

底层 API　`hscredit.core.encoders.GBMEncoder`

固定算法　`encoder='GBMEncoder'`，`model_type='xgboost'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options.n_estimators` | `100` | 树的数量，默认为100 |
| `options.max_depth` | `5` | 树的最大深度，默认为5 |
| `options.learning_rate` | `0.1` | 学习率，默认为0.1 |
| `options.subsample` | `0.8` | 样本采样比例，默认为0.8 |
| `options.colsample_bytree` | `0.8` | 特征采样比例，默认为0.8 |
| `options.min_child_samples` | `20` | 叶子节点最小样本数，默认为20 |

**调用示例**

```python
encoded_samples = flow.encode_features(samples, encoder='GBMEncoder', model_type='xgboost',
                                       features=['age_year'])
```

## LightGBM 编码 `LightGBMGBMEncoder`

以指定提升树引擎学习特征转换，模型类型由节点固定。 本节点使用 lightgbm。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

features 选择要处理的列，options 传底层编码器参数。将结果接到模型节点，训练得到的映射随模型复用。

底层 API　`hscredit.core.encoders.GBMEncoder`

固定算法　`encoder='GBMEncoder'`，`model_type='lightgbm'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options.n_estimators` | `100` | 树的数量，默认为100 |
| `options.max_depth` | `5` | 树的最大深度，默认为5 |
| `options.learning_rate` | `0.1` | 学习率，默认为0.1 |
| `options.subsample` | `0.8` | 样本采样比例，默认为0.8 |
| `options.colsample_bytree` | `0.8` | 特征采样比例，默认为0.8 |
| `options.min_child_samples` | `20` | 叶子节点最小样本数，默认为20 |

**调用示例**

```python
encoded_samples = flow.encode_features(samples, encoder='GBMEncoder', model_type='lightgbm',
                                       features=['age_year'])
```

## CatBoost 编码 `CatBoostGBMEncoder`

以指定提升树引擎学习特征转换，模型类型由节点固定。 本节点使用 catboost。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

features 选择要处理的列，options 传底层编码器参数。将结果接到模型节点，训练得到的映射随模型复用。

底层 API　`hscredit.core.encoders.GBMEncoder`

固定算法　`encoder='GBMEncoder'`，`model_type='catboost'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options.n_estimators` | `100` | 树的数量，默认为100 |
| `options.max_depth` | `5` | 树的最大深度，默认为5 |
| `options.learning_rate` | `0.1` | 学习率，默认为0.1 |
| `options.subsample` | `0.8` | 样本采样比例，默认为0.8 |
| `options.colsample_bytree` | `0.8` | 特征采样比例，默认为0.8 |
| `options.min_child_samples` | `20` | 叶子节点最小样本数，默认为20 |

**调用示例**

```python
encoded_samples = flow.encode_features(samples, encoder='GBMEncoder', model_type='catboost',
                                       features=['age_year'])
```

## 高基数编码 `CardinalityEncoder`

保留高频类别，将其余取值合并为低频类别。

- 输入　`in` → `samples`。接收 分类样本 / 特征流水线
- 输出　特征流水线

features 选择要处理的列，options 传底层编码器参数。将结果接到模型节点，训练得到的映射随模型复用。

底层 API　`hscredit.core.encoders.CardinalityEncoder`

固定算法　`encoder='CardinalityEncoder'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `options.max_categories` | `10` | 每列最大类别数（含 other，不含缺失及特殊值），默认为10 |
| `options.other_label` | `'other'` | 合并后的标签名称，默认为 'other' |
| `options.special_values` | `None` | 需要独立成类的特殊值列表，默认为None |
| `options.handle_unknown` | `'other'` | 处理未知类别的方式，默认为 'other' |
| `options.handle_missing` | `'value'` | 处理缺失值的方式，默认为 'value' |
| `options.drop_invariant` | `False` | 是否删除方差为0的列，默认为False |

**调用示例**

```python
encoded_samples = flow.encode_features(samples, encoder='CardinalityEncoder',
                                       features=['age_year'], options={'max_categories': 8})
```

## 自定义编码器 `custom_encoder`

接入已绑定的样本或分箱流水线，输出可接到分类模型训练。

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
    return flow.woe_encode(samples)
"""
result = custom.run_operator('custom_encoder', code, samples=samples)
```
