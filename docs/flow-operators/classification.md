# 分类模型算子

[算子目录与公共示例环境](index.md)

各段代码独立使用公共示例变量。可选算法的可用状态和完整构造参数见本机节点属性。

## 分类模型训练（历史节点） `train_model`

以特征的线性组合估计坏样本概率，适合作为可解释的基线模型。

- 输入　`in` 训练集 / 分类建模样本（分类样本 / 特征流水线 / 待绑定标签的双分区 / 数据表）。`test` 独立评估集（分表时）（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　分类模型或规则制品

输入分类建模样本或特征流水线，沿用主标签。输出可接概率校准、评分转换或分类评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `model` | `'logistic'` | 训练模型 |

**调用示例**

```python
classifier = flow.train_model(samples, model='logistic', params={'C': 0.5})
```

## 图模型训练（历史节点） `train_graph`

拟合指定的 PyG 学习器。

- 输入　`in` 固定图划分（训练、验证与测试图目标）。`tuning` 验证搜索（可选）（固定验证集搜索配置）
- 输出　图学习器及保留的划分

连接图划分和可选搜索配置。模型参数可设置 loss、residual 和 normalization。

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | 见节点初始配置 | 传给底层模型构造器。 |
| `learner` | `'GraphSAGE'` | 图学习器 可选 GCN、GraphSAGE、GAT、GATv2、GIN、GINE、PNA、SGC、GravNet、GraphTransformer、GPS、SGFormer、DUALFormer、KAAGAT、WLKS、Polynormer、HGT、HAN、RelGNN。 |

**调用示例**

```python
trained = flow.train_graph(parts, learner='GraphSAGE', params={'max_epochs': 12}, tuning=search)
```

## 自定义分类模型 `custom_classifier`

接入训练与评估样本或特征流水线，模型可接概率校准、评分转换或分类评估。

- 输入　`samples` 训练与评估样本（分类样本 / 特征流水线）
- 输出　`out` 分类模型（分类模型或规则制品）

在右栏保留入口签名 def run(samples):，按端口返回约定的 Python 对象。

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `code` | 见节点编辑器 | 使用本类别预定义的 run 签名，完整示例见下方。 |

**调用示例**

```python
code = """def run(samples):
    from hscredit.web import flow_operators as flow
    return flow.train_model(samples, model="logistic")
"""
result = custom.run_operator('custom_classifier', code, samples=samples)
```

## 决策树 `DecisionTreeClassifier`

学习树状分类切分。限制树深可避免稀疏叶节点。

- 输入　`in` 训练集 / 分类建模样本（分类样本 / 特征流水线 / 待绑定标签的双分区 / 数据表）。`test` 独立评估集（分表时）（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　分类模型或规则制品

输入分类建模样本或特征流水线，沿用主标签。输出可接概率校准、评分转换或分类评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`hscredit.core.models.DecisionTreeClassifier`

固定算法　`model='decisiontreeclassifier'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `params.max_depth` | `5` | 树的最大深度。 |
| `params.min_samples_leaf` | `10` | 叶节点最少训练样本数。 |

**调用示例**

```python
classifier = flow.train_model(samples, model='decisiontreeclassifier', params={'max_depth': 4})
```

## 极端随机树 `ExtraTrees`

聚合多棵随机切分的分类树，以平均预测降低单棵树的波动。

- 输入　`in` 训练集 / 分类建模样本（分类样本 / 特征流水线 / 待绑定标签的双分区 / 数据表）。`test` 独立评估集（分表时）（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　分类模型或规则制品

输入分类建模样本或特征流水线，沿用主标签。输出可接概率校准、评分转换或分类评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`hscredit.core.models.ExtraTrees`

固定算法　`model='extra_trees'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `params.n_estimators` | `100` | 基学习器或集成成员数。 |
| `params.max_depth` | `6` | 树的最大深度。 |
| `params.min_samples_leaf` | `5` | 叶节点最少训练样本数。 |

**调用示例**

```python
classifier = flow.train_model(samples, model='extra_trees', params={'n_estimators': 80})
```

## 梯度提升树 `GradientBoosting`

逐轮叠加弱学习器改善分类损失，轮数与学习率应结合观察。

- 输入　`in` 训练集 / 分类建模样本（分类样本 / 特征流水线 / 待绑定标签的双分区 / 数据表）。`test` 独立评估集（分表时）（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　分类模型或规则制品

输入分类建模样本或特征流水线，沿用主标签。输出可接概率校准、评分转换或分类评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`hscredit.core.models.GradientBoosting`

固定算法　`model='gradient_boosting'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `params.n_estimators` | `100` | 基学习器或集成成员数。 |
| `params.max_depth` | `3` | 树的最大深度。 |
| `params.learning_rate` | `0.1` | 每轮更新的步长。 |

**调用示例**

```python
classifier = flow.train_model(samples, model='gradient_boosting', params={'learning_rate': 0.05})
```

## 逻辑回归 `LogisticRegression`

以特征的线性组合估计坏样本概率，适合作为可解释的基线模型。

- 输入　`in` 训练集 / 分类建模样本（分类样本 / 特征流水线 / 待绑定标签的双分区 / 数据表）。`test` 独立评估集（分表时）（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　分类模型或规则制品

输入分类建模样本或特征流水线，沿用主标签。输出可接概率校准、评分转换或分类评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`hscredit.core.models.LogisticRegression`

固定算法　`model='logistic'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `params.C` | `1.0` | 正则化强度的倒数。 |
| `params.max_iter` | `1000` | 最大迭代次数。 |

**调用示例**

```python
classifier = flow.train_model(samples, model='logistic', params={'C': 0.5})
```

## 概率校准模型 `ProbabilityCalibrator`

训练带概率校准的分类估计器，calib_ratio 控制内部校准留出比例。

- 输入　`in` 训练集 / 分类建模样本（分类样本 / 特征流水线 / 待绑定标签的双分区 / 数据表）。`test` 独立评估集（分表时）（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　分类模型或规则制品

输入分类建模样本或特征流水线，沿用主标签。输出可接概率校准、评分转换或分类评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`hscredit.core.models.ProbabilityCalibrator`

固定算法　`model='probabilitycalibrator'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `params.method` | `'platt'` | 校准映射的方法。 |
| `params.calib_ratio` | `0.2` | 内部校准样本占比。 |

**调用示例**

```python
classifier = flow.train_model(samples, model='probabilitycalibrator', params={'calib_ratio': 0.2})
```

## 随机森林 `RandomForest`

对抽样训练的分类树做集成，捕捉特征间的非线性交互。

- 输入　`in` 训练集 / 分类建模样本（分类样本 / 特征流水线 / 待绑定标签的双分区 / 数据表）。`test` 独立评估集（分表时）（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　分类模型或规则制品

输入分类建模样本或特征流水线，沿用主标签。输出可接概率校准、评分转换或分类评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`hscredit.core.models.RandomForest`

固定算法　`model='random_forest'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `params.n_estimators` | `100` | 基学习器或集成成员数。 |
| `params.max_depth` | `6` | 树的最大深度。 |
| `params.min_samples_leaf` | `5` | 叶节点最少训练样本数。 |

**调用示例**

```python
classifier = flow.train_model(samples, model='random_forest', params={'n_estimators': 100})
```

## 支持向量机 `SVM`

使用支持向量机学习分类边界，C 调节对分类误差的惩罚。

- 输入　`in` 训练集 / 分类建模样本（分类样本 / 特征流水线 / 待绑定标签的双分区 / 数据表）。`test` 独立评估集（分表时）（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　分类模型或规则制品

输入分类建模样本或特征流水线，沿用主标签。输出可接概率校准、评分转换或分类评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`hscredit.core.models.SVM`

固定算法　`model='svm'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `params.C` | `1.0` | 正则化强度的倒数。 |
| `params.kernel` | `'rbf'` | 核函数类型。 |

**调用示例**

```python
classifier = flow.train_model(samples, model='svm', params={'C': 0.5})
```

## CatBoost `CatBoost`

用 CatBoost 提升树学习分类概率，depth 控制树结构。

- 输入　`in` 训练集 / 分类建模样本（分类样本 / 特征流水线 / 待绑定标签的双分区 / 数据表）。`test` 独立评估集（分表时）（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　分类模型或规则制品

输入分类建模样本或特征流水线，沿用主标签。输出可接概率校准、评分转换或分类评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`hscredit.core.models.CatBoost`

固定算法　`model='catboost'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `params.iterations` | `100` | 提升迭代次数。 |
| `params.depth` | `4` | 树深度。 |
| `params.learning_rate` | `0.05` | 每轮更新的步长。 |

**调用示例**

```python
classifier = flow.train_model(samples, model='catboost', params={'depth': 4})
```

## LightGBM `LightGBM`

用 LightGBM 提升树建模，叶节点数影响可表达的交互复杂度。

- 输入　`in` 训练集 / 分类建模样本（分类样本 / 特征流水线 / 待绑定标签的双分区 / 数据表）。`test` 独立评估集（分表时）（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　分类模型或规则制品

输入分类建模样本或特征流水线，沿用主标签。输出可接概率校准、评分转换或分类评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`hscredit.core.models.LightGBM`

固定算法　`model='lightgbm'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `params.n_estimators` | `100` | 基学习器或集成成员数。 |
| `params.num_leaves` | `15` | 每棵树的最大叶数。 |
| `params.learning_rate` | `0.05` | 每轮更新的步长。 |

**调用示例**

```python
classifier = flow.train_model(samples, model='lightgbm', params={'num_leaves': 15})
```

## NGBoost `NGBoost`

通过自然梯度提升拟合分类分布，输出类别概率。

- 输入　`in` 训练集 / 分类建模样本（分类样本 / 特征流水线 / 待绑定标签的双分区 / 数据表）。`test` 独立评估集（分表时）（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　分类模型或规则制品

输入分类建模样本或特征流水线，沿用主标签。输出可接概率校准、评分转换或分类评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`hscredit.core.models.NGBoost`

固定算法　`model='ngboost'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `params.n_estimators` | `100` | 基学习器或集成成员数。 |
| `params.learning_rate` | `0.05` | 每轮更新的步长。 |

**调用示例**

```python
classifier = flow.train_model(samples, model='ngboost', params={'learning_rate': 0.03})
```

## XGBoost `XGBoost`

用 XGBoost 提升树估计风险概率，可通过树深和学习率控制复杂度。

- 输入　`in` 训练集 / 分类建模样本（分类样本 / 特征流水线 / 待绑定标签的双分区 / 数据表）。`test` 独立评估集（分表时）（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　分类模型或规则制品

输入分类建模样本或特征流水线，沿用主标签。输出可接概率校准、评分转换或分类评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`hscredit.core.models.XGBoost`

固定算法　`model='xgboost'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `params.n_estimators` | `100` | 基学习器或集成成员数。 |
| `params.max_depth` | `4` | 树的最大深度。 |
| `params.learning_rate` | `0.05` | 每轮更新的步长。 |

**调用示例**

```python
classifier = flow.train_model(samples, model='xgboost', params={'max_depth': 3})
```

## FTTransformer `FTTransformer`

将表格字段编码为特征 token，通过注意力学习字段间交互。

- 输入　`in` 训练集 / 分类建模样本（分类样本 / 特征流水线 / 待绑定标签的双分区 / 数据表）。`test` 独立评估集（分表时）（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　分类模型或规则制品

输入分类建模样本或特征流水线，沿用主标签。输出可接概率校准、评分转换或分类评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`hscredit.core.models.FTTransformer`

固定算法　`model='fttransformer'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `params.max_epochs` | `30` | 最大训练轮数。 |
| `params.batch_size` | `256` | 每批训练样本量。 |
| `params.learning_rate` | `0.001` | 每轮更新的步长。 |

**调用示例**

```python
classifier = flow.train_model(samples, model='fttransformer', params={'max_epochs': 5})
```

## ResNet `ResNet`

以残差连接训练表格神经网络，保留深层非线性变换和输入信息。

- 输入　`in` 训练集 / 分类建模样本（分类样本 / 特征流水线 / 待绑定标签的双分区 / 数据表）。`test` 独立评估集（分表时）（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　分类模型或规则制品

输入分类建模样本或特征流水线，沿用主标签。输出可接概率校准、评分转换或分类评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`hscredit.core.models.ResNet`

固定算法　`model='resnet'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `params.max_epochs` | `30` | 最大训练轮数。 |
| `params.batch_size` | `256` | 每批训练样本量。 |
| `params.learning_rate` | `0.001` | 每轮更新的步长。 |

**调用示例**

```python
classifier = flow.train_model(samples, model='resnet', params={'max_epochs': 5})
```

## TabM `TabM`

使用 TabM 表格神经网络学习多预测分支的集成表示。

- 输入　`in` 训练集 / 分类建模样本（分类样本 / 特征流水线 / 待绑定标签的双分区 / 数据表）。`test` 独立评估集（分表时）（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　分类模型或规则制品

输入分类建模样本或特征流水线，沿用主标签。输出可接概率校准、评分转换或分类评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`hscredit.core.models.TabM`

固定算法　`model='tabm'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `params.max_epochs` | `30` | 最大训练轮数。 |
| `params.batch_size` | `256` | 每批训练样本量。 |
| `params.learning_rate` | `0.001` | 每轮更新的步长。 |

**调用示例**

```python
classifier = flow.train_model(samples, model='tabm', params={'max_epochs': 5})
```

## TabNet `TabNet`

使用 TabNet 的分步注意力机制选择特征并学习表格表示。

- 输入　`in` 训练集 / 分类建模样本（分类样本 / 特征流水线 / 待绑定标签的双分区 / 数据表）。`test` 独立评估集（分表时）（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　分类模型或规则制品

输入分类建模样本或特征流水线，沿用主标签。输出可接概率校准、评分转换或分类评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`hscredit.core.models.TabNet`

固定算法　`model='tabnet'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `params.max_epochs` | `30` | 最大训练轮数。 |
| `params.batch_size` | `256` | 每批训练样本量。 |
| `params.learning_rate` | `0.02` | 每轮更新的步长。 |

**调用示例**

```python
classifier = flow.train_model(samples, model='tabnet', params={'max_epochs': 5})
```

## TabPFN `TabPFN`

使用表格预训练模型完成预测。运行时需要本机具备相应依赖与模型资源。

- 输入　`in` 训练集 / 分类建模样本（分类样本 / 特征流水线 / 待绑定标签的双分区 / 数据表）。`test` 独立评估集（分表时）（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　分类模型或规则制品

输入分类建模样本或特征流水线，沿用主标签。输出可接概率校准、评分转换或分类评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`hscredit.core.models.TabPFN`

固定算法　`model='tabpfn'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `params.n_estimators` | `4` | 基学习器或集成成员数。 |
| `params.device` | `'cpu'` | 模型的执行设备。 |

**调用示例**

```python
classifier = flow.train_model(samples, model='tabpfn', params={'n_estimators': 4})
```

## 规则集分类器 `RulesClassifier`

使用规则集合建立分类器，top_n 控制选入模型的规则数量。

- 输入　`in` 训练集 / 分类建模样本（分类样本 / 特征流水线 / 待绑定标签的双分区 / 数据表）。`test` 独立评估集（分表时）（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　分类模型或规则制品

输入分类建模样本或特征流水线，沿用主标签。输出可接概率校准、评分转换或分类评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`hscredit.core.models.RulesClassifier`

固定算法　`model='rulesclassifier'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `params.min_lift` | `1.1` | 规则的最低提升度。 |
| `params.top_n` | `10` | 保留规则的数量。 |

**调用示例**

```python
classifier = flow.train_model(samples, model='rulesclassifier', params={'top_n': 5})
```

## 概率评分卡 `ProbabilityScoreCard`

把基础估计器的风险概率映射到评分刻度，适合按分数制定策略。

- 输入　`in` 训练集 / 分类建模样本（分类样本 / 特征流水线 / 待绑定标签的双分区 / 数据表）。`test` 独立评估集（分表时）（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　分类模型或规则制品

输入分类建模样本或特征流水线，沿用主标签。输出可接概率校准、评分转换或分类评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`hscredit.core.models.ProbabilityScoreCard`

固定算法　`model='probabilityscorecard'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `params.pdo` | `20` | 赔率翻倍对应的分差。 |
| `params.base_score` | `600` | 基准分。 |

**调用示例**

```python
classifier = flow.train_model(samples, model='probabilityscorecard', params={'pdo': 30})
```

## 整数评分卡 `RoundScoreCard`

按取整后的基础分和分箱分值计分，便于逐项核对部署分数。

- 输入　`in` 训练集 / 分类建模样本（分类样本 / 特征流水线 / 待绑定标签的双分区 / 数据表）。`test` 独立评估集（分表时）（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　分类模型或规则制品

输入分类建模样本或特征流水线，沿用主标签。输出可接概率校准、评分转换或分类评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`hscredit.core.models.RoundScoreCard`

固定算法　`model='roundscorecard'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `params.pdo` | `60` | 赔率翻倍对应的分差。 |
| `params.base_score` | `750` | 基准分。 |

**调用示例**

```python
classifier = flow.train_model(samples, model='roundscorecard', params={'pdo': 50})
```

## WOE 评分卡 `ScoreCard`

训练可拆解为基础分和特征贡献分的评分卡。

- 输入　`in` 训练集 / 分类建模样本（分类样本 / 特征流水线 / 待绑定标签的双分区 / 数据表）。`test` 独立评估集（分表时）（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　分类模型或规则制品

输入分类建模样本或特征流水线，沿用主标签。输出可接概率校准、评分转换或分类评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`hscredit.core.models.ScoreCard`

固定算法　`model='scorecard'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `params.pdo` | `60` | 赔率翻倍对应的分差。 |
| `params.base_score` | `750` | 基准分。 |

**调用示例**

```python
classifier = flow.train_model(samples, model='scorecard', params={'base_score': 650})
```

## FTTransformer 预训练＋分类 `FTTransformerSemiClassifier`

将表格字段编码为特征 token，通过注意力学习字段间交互。

- 输入　`samples` 训练集 / 分类建模样本（分类样本 / 特征流水线 / 待绑定标签的双分区 / 数据表）。`test` 独立评估集（分表时）（数据表）。`unlabeled` 无标签预训练集（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　分类模型或规则制品

输入分类建模样本或特征流水线，沿用主标签。输出可接概率校准、评分转换或分类评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。 将另一个字段结构相同的独立无标签分区接到 unlabeled，先预训练再用有标签样本拟合。

底层 API　`hscredit.core.models.FTTransformer`

固定算法　`model='fttransformer'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `pretrain_epochs` | `10` | 预训练轮数 |
| `pretraining_ratio` | `0.5` | 预训练遮盖比例 |
| `pretrain_params` | `{}` | 传给半监督模型的 pretrain 方法。 |
| `params.max_epochs` | `30` | 最大训练轮数。 |
| `params.batch_size` | `256` | 每批训练样本量。 |
| `params.learning_rate` | `0.001` | 每轮更新的步长。 |

**调用示例**

```python
classifier = flow.train_model(samples, model='fttransformer', params={'max_epochs': 5},
                                 unlabeled=unlabeled, pretrain_epochs=3)
```

## ResNet 预训练＋分类 `ResNetSemiClassifier`

以残差连接训练表格神经网络，保留深层非线性变换和输入信息。

- 输入　`samples` 训练集 / 分类建模样本（分类样本 / 特征流水线 / 待绑定标签的双分区 / 数据表）。`test` 独立评估集（分表时）（数据表）。`unlabeled` 无标签预训练集（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　分类模型或规则制品

输入分类建模样本或特征流水线，沿用主标签。输出可接概率校准、评分转换或分类评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。 将另一个字段结构相同的独立无标签分区接到 unlabeled，先预训练再用有标签样本拟合。

底层 API　`hscredit.core.models.ResNet`

固定算法　`model='resnet'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `pretrain_epochs` | `10` | 预训练轮数 |
| `pretraining_ratio` | `0.5` | 预训练遮盖比例 |
| `pretrain_params` | `{}` | 传给半监督模型的 pretrain 方法。 |
| `params.max_epochs` | `30` | 最大训练轮数。 |
| `params.batch_size` | `256` | 每批训练样本量。 |
| `params.learning_rate` | `0.001` | 每轮更新的步长。 |

**调用示例**

```python
classifier = flow.train_model(samples, model='resnet', params={'max_epochs': 5},
                                 unlabeled=unlabeled, pretrain_epochs=3)
```

## TabM 预训练＋分类 `TabMSemiClassifier`

使用 TabM 表格神经网络学习多预测分支的集成表示。

- 输入　`samples` 训练集 / 分类建模样本（分类样本 / 特征流水线 / 待绑定标签的双分区 / 数据表）。`test` 独立评估集（分表时）（数据表）。`unlabeled` 无标签预训练集（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　分类模型或规则制品

输入分类建模样本或特征流水线，沿用主标签。输出可接概率校准、评分转换或分类评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。 将另一个字段结构相同的独立无标签分区接到 unlabeled，先预训练再用有标签样本拟合。

底层 API　`hscredit.core.models.TabM`

固定算法　`model='tabm'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `pretrain_epochs` | `10` | 预训练轮数 |
| `pretraining_ratio` | `0.5` | 预训练遮盖比例 |
| `pretrain_params` | `{}` | 传给半监督模型的 pretrain 方法。 |
| `params.max_epochs` | `30` | 最大训练轮数。 |
| `params.batch_size` | `256` | 每批训练样本量。 |
| `params.learning_rate` | `0.001` | 每轮更新的步长。 |

**调用示例**

```python
classifier = flow.train_model(samples, model='tabm', params={'max_epochs': 5},
                                 unlabeled=unlabeled, pretrain_epochs=3)
```

## TabNet 预训练＋分类 `TabNetSemiClassifier`

使用 TabNet 的分步注意力机制选择特征并学习表格表示。

- 输入　`samples` 训练集 / 分类建模样本（分类样本 / 特征流水线 / 待绑定标签的双分区 / 数据表）。`test` 独立评估集（分表时）（数据表）。`unlabeled` 无标签预训练集（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　分类模型或规则制品

输入分类建模样本或特征流水线，沿用主标签。输出可接概率校准、评分转换或分类评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。 将另一个字段结构相同的独立无标签分区接到 unlabeled，先预训练再用有标签样本拟合。

底层 API　`hscredit.core.models.TabNet`

固定算法　`model='tabnet'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `pretrain_epochs` | `10` | 预训练轮数 |
| `pretraining_ratio` | `0.5` | 预训练遮盖比例 |
| `pretrain_params` | `{}` | 传给半监督模型的 pretrain 方法。 |
| `params.max_epochs` | `30` | 最大训练轮数。 |
| `params.batch_size` | `256` | 每批训练样本量。 |
| `params.learning_rate` | `0.02` | 每轮更新的步长。 |

**调用示例**

```python
classifier = flow.train_model(samples, model='tabnet', params={'max_epochs': 5},
                                 unlabeled=unlabeled, pretrain_epochs=3)
```

## TabPFN 预训练＋分类 `TabPFNSemiClassifier`

使用表格预训练模型完成预测。运行时需要本机具备相应依赖与模型资源。

- 输入　`samples` 训练集 / 分类建模样本（分类样本 / 特征流水线 / 待绑定标签的双分区 / 数据表）。`test` 独立评估集（分表时）（数据表）。`unlabeled` 无标签预训练集（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　分类模型或规则制品

输入分类建模样本或特征流水线，沿用主标签。输出可接概率校准、评分转换或分类评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。 将另一个字段结构相同的独立无标签分区接到 unlabeled，先预训练再用有标签样本拟合。

底层 API　`hscredit.core.models.TabPFN`

固定算法　`model='tabpfn'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `pretrain_epochs` | `10` | 预训练轮数 |
| `pretraining_ratio` | `0.5` | 预训练遮盖比例 |
| `pretrain_params` | `{}` | 传给半监督模型的 pretrain 方法。 |
| `params.n_estimators` | `4` | 基学习器或集成成员数。 |
| `params.device` | `'cpu'` | 模型的执行设备。 |

**调用示例**

```python
classifier = flow.train_model(samples, model='tabpfn', params={'n_estimators': 4},
                                 unlabeled=unlabeled, pretrain_epochs=3)
```

## GCN `GCN`

对含自环的邻接矩阵做度归一化，聚合相邻节点表示。 适合将邻接同质性作为比较基线。

- 输入　`in` 固定图划分（训练、验证与测试图目标）。`tuning` 验证搜索（可选）（固定验证集搜索配置）
- 输出　图学习器及保留的划分

适用于同构图的节点、边、子图、整图分类。将「图目标划分」接到 in，可将「图超参数搜索」接到 tuning。输出可接「图模型报告」。支持由订单表构建的加权时序图，根据构图节点配置进行订单节点或用户图分类及回归。

底层 API　`hscredit.core.models.GCN`

固定算法　`learner='GCN'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | 见节点初始配置 | 传给底层模型构造器。 |

**调用示例**

```python
trained = flow.train_graph(parts, learner='GCN', params={'max_epochs': 12}, tuning=search)
```

## GraphSAGE `GraphSAGE`

分别变换本节点特征和邻居聚合结果，在独立新图上复用学到的聚合器。 本实现使用给定图的完整邻域，operator_kwargs 可传 aggr。

- 输入　`in` 固定图划分（训练、验证与测试图目标）。`tuning` 验证搜索（可选）（固定验证集搜索配置）
- 输出　图学习器及保留的划分

适用于同构图的节点、边、子图、整图分类。将「图目标划分」接到 in，可将「图超参数搜索」接到 tuning。输出可接「图模型报告」。

底层 API　`hscredit.core.models.GraphSAGE`

固定算法　`learner='GraphSAGE'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | 见节点初始配置 | 传给底层模型构造器。 |

**调用示例**

```python
trained = flow.train_graph(parts, learner='GraphSAGE', params={'max_epochs': 12}, tuning=search)
```

## GAT `GAT`

对邻接边计算注意力，按权重更新每个目标节点。 heads 指定注意力头数，各头取均值，输出维度为 hidden_dim。

- 输入　`in` 固定图划分（训练、验证与测试图目标）。`tuning` 验证搜索（可选）（固定验证集搜索配置）
- 输出　图学习器及保留的划分

适用于同构图的节点、边、子图、整图分类。将「图目标划分」接到 in，可将「图超参数搜索」接到 tuning。输出可接「图模型报告」。

底层 API　`hscredit.core.models.GAT`

固定算法　`learner='GAT'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | 见节点初始配置 | 传给底层模型构造器。 |

**调用示例**

```python
trained = flow.train_graph(parts, learner='GAT', params={'max_epochs': 12}, tuning=search)
```

## GATv2 `GATv2`

使用 GATv2 动态注意力，根据源节点与目的节点的组合计算邻居权重。 heads 控制并行注意力头数，dropout 用于注意力系数和层间正则化。

- 输入　`in` 固定图划分（训练、验证与测试图目标）。`tuning` 验证搜索（可选）（固定验证集搜索配置）
- 输出　图学习器及保留的划分

适用于同构图的节点、边、子图、整图分类。将「图目标划分」接到 in，可将「图超参数搜索」接到 tuning。输出可接「图模型报告」。

底层 API　`hscredit.core.models.GATv2`

固定算法　`learner='GATv2'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | 见节点初始配置 | 传给底层模型构造器。 |

**调用示例**

```python
trained = flow.train_graph(parts, learner='GATv2', params={'max_epochs': 12}, tuning=search)
```

## GIN `GIN`

对邻居表示求和，再用多层感知机编码自身及邻居特征。 在 operator_kwargs 设置 train_eps=True 可学习自身特征的系数。

- 输入　`in` 固定图划分（训练、验证与测试图目标）。`tuning` 验证搜索（可选）（固定验证集搜索配置）
- 输出　图学习器及保留的划分

适用于同构图的节点、边、子图、整图分类。将「图目标划分」接到 in，可将「图超参数搜索」接到 tuning。输出可接「图模型报告」。

底层 API　`hscredit.core.models.GIN`

固定算法　`learner='GIN'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | 见节点初始配置 | 传给底层模型构造器。 |

**调用示例**

```python
trained = flow.train_graph(parts, learner='GIN', params={'max_epochs': 12}, tuning=search)
```

## GINE `GINE`

将消息边的特征纳入 GIN 的邻域聚合。 edge_attr 与消息边按行对齐，默认从其最后一维推断 edge_dim。

- 输入　`in` 固定图划分（训练、验证与测试图目标）。`tuning` 验证搜索（可选）（固定验证集搜索配置）
- 输出　图学习器及保留的划分

适用于同构图的节点、边、子图、整图分类。将「图目标划分」接到 in，可将「图超参数搜索」接到 tuning。输出可接「图模型报告」。

底层 API　`hscredit.core.models.GINE`

固定算法　`learner='GINE'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | 见节点初始配置 | 传给底层模型构造器。 |

**调用示例**

```python
trained = flow.train_graph(parts, learner='GINE', params={'max_epochs': 12}, tuning=search)
```

## PNA `PNA`

按多种统计量聚合邻居，并用训练图的入度直方图缩放消息。 operator_kwargs 接收 aggregators 和 scalers 等 PNAConv 参数。

- 输入　`in` 固定图划分（训练、验证与测试图目标）。`tuning` 验证搜索（可选）（固定验证集搜索配置）
- 输出　图学习器及保留的划分

适用于同构图的节点、边、子图、整图分类。将「图目标划分」接到 in，可将「图超参数搜索」接到 tuning。输出可接「图模型报告」。

底层 API　`hscredit.core.models.PNA`

固定算法　`learner='PNA'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | 见节点初始配置 | 传给底层模型构造器。 |

**调用示例**

```python
trained = flow.train_graph(parts, learner='PNA', params={'max_epochs': 12}, tuning=search)
```

## SGC `SGC`

执行 K 步归一化图传播并线性投影。 K 通过 operator_kwargs 传入，默认每一层传播两步。

- 输入　`in` 固定图划分（训练、验证与测试图目标）。`tuning` 验证搜索（可选）（固定验证集搜索配置）
- 输出　图学习器及保留的划分

适用于同构图的节点、边、子图、整图分类。将「图目标划分」接到 in，可将「图超参数搜索」接到 tuning。输出可接「图模型报告」。

底层 API　`hscredit.core.models.SGC`

固定算法　`learner='SGC'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | 见节点初始配置 | 传给底层模型构造器。 |

**调用示例**

```python
trained = flow.train_graph(parts, learner='SGC', params={'max_epochs': 12}, tuning=search)
```

## GravNet `GravNet`

将节点投影到可学习空间，在近邻上聚合特征。 operator_kwargs 的 k 指定近邻数。整图任务按 batch 建立邻域。PyG 2.7 安装与 Torch 匹配的 torch-cluster。

- 输入　`in` 固定图划分（训练、验证与测试图目标）。`tuning` 验证搜索（可选）（固定验证集搜索配置）
- 输出　图学习器及保留的划分

适用于同构图的节点、边、子图、整图分类。将「图目标划分」接到 in，可将「图超参数搜索」接到 tuning。输出可接「图模型报告」。

底层 API　`hscredit.core.models.GravNet`

固定算法　`learner='GravNet'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | 见节点初始配置 | 传给底层模型构造器。 |

**调用示例**

```python
trained = flow.train_graph(parts, learner='GravNet', params={'max_epochs': 12}, tuning=search)
```

## GraphTransformer `GraphTransformer`

在已有邻接边上计算多头点积注意力，聚合目的节点的邻域。 operator_kwargs 可传 beta=True，在根节点与消息表示之间学习门控。

- 输入　`in` 固定图划分（训练、验证与测试图目标）。`tuning` 验证搜索（可选）（固定验证集搜索配置）
- 输出　图学习器及保留的划分

适用于同构图的节点、边、子图、整图分类。将「图目标划分」接到 in，可将「图超参数搜索」接到 tuning。输出可接「图模型报告」。

底层 API　`hscredit.core.models.GraphTransformer`

固定算法　`learner='GraphTransformer'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | 见节点初始配置 | 传给底层模型构造器。 |

**调用示例**

```python
trained = flow.train_graph(parts, learner='GraphTransformer', params={'max_epochs': 12}, tuning=search)
```

## GPS `GPS`

结合局部 GraphSAGE 消息传递与图内全局注意力。 hidden_dim 须能被 heads 整除。整图任务用 batch 标记全局注意力的边界。位置或结构编码可事先拼入 x。

- 输入　`in` 固定图划分（训练、验证与测试图目标）。`tuning` 验证搜索（可选）（固定验证集搜索配置）
- 输出　图学习器及保留的划分

适用于同构图的节点、边、子图、整图分类。将「图目标划分」接到 in，可将「图超参数搜索」接到 tuning。输出可接「图模型报告」。

底层 API　`hscredit.core.models.GPS`

固定算法　`learner='GPS'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | 见节点初始配置 | 传给底层模型构造器。 |

**调用示例**

```python
trained = flow.train_graph(parts, learner='GPS', params={'max_epochs': 12}, tuning=search)
```

## SGFormer `SGFormer`

用 PyG SGFormer 融合全局注意力和局部图卷积分支。 num_layers 指定封装堆叠的模块数；模块内深度由 trans_num_layers 和 gnn_num_layers 控制。

- 输入　`in` 固定图划分（训练、验证与测试图目标）。`tuning` 验证搜索（可选）（固定验证集搜索配置）
- 输出　图学习器及保留的划分

适用于同构图的节点、边、子图、整图分类。将「图目标划分」接到 in，可将「图超参数搜索」接到 tuning。输出可接「图模型报告」。

底层 API　`hscredit.core.models.SGFormer`

固定算法　`learner='SGFormer'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | 见节点初始配置 | 传给底层模型构造器。 |

**调用示例**

```python
trained = flow.train_graph(parts, learner='SGFormer', params={'max_epochs': 12}, tuning=search)
```

## DUALFormer `DUALFormer`

在每个图内对特征通道计算全局注意力，再沿原图做局部传播。多个图可共用一个批次。

- 输入　`in` 固定图划分（训练、验证与测试图目标）。`tuning` 验证搜索（可选）（固定验证集搜索配置）
- 输出　图学习器及保留的划分

适用于同构图的节点、边、子图、整图分类。将「图目标划分」接到 in，可将「图超参数搜索」接到 tuning。输出可接「图模型报告」。

底层 API　`hscredit.core.models.DUALFormer`

固定算法　`learner='DUALFormer'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | 见节点初始配置 | 传给底层模型构造器。 |

**调用示例**

```python
trained = flow.train_graph(parts, learner='DUALFormer', params={'max_epochs': 12}, tuning=search)
```

## KAAGAT `KAAGAT`

KAA-GAT 在每个注意力头内学习端点特征的 B 样条打分，再按入边归一化并聚合邻居。

- 输入　`in` 固定图划分（训练、验证与测试图目标）。`tuning` 验证搜索（可选）（固定验证集搜索配置）
- 输出　图学习器及保留的划分

适用于同构图的节点、边、子图、整图分类。将「图目标划分」接到 in，可将「图超参数搜索」接到 tuning。输出可接「图模型报告」。

底层 API　`hscredit.core.models.KAAGAT`

固定算法　`learner='KAAGAT'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | 见节点初始配置 | 传给底层模型构造器。 |

**调用示例**

```python
trained = flow.train_graph(parts, learner='KAAGAT', params={'max_epochs': 12}, tuning=search)
```

## WLKS `WLKS`

用 WLKS-{0,D} 提取结构特征，以 PyTorch 分类头学习子图类别。

- 输入　`in` 固定图划分（训练、验证与测试图目标）。`tuning` 验证搜索（可选）（固定验证集搜索配置）
- 输出　图学习器及保留的划分

适用于同构图的子图、整图分类。将「图目标划分」接到 in，可将「图超参数搜索」接到 tuning。输出可接「图模型报告」。

底层 API　`hscredit.core.models.WLKS`

固定算法　`learner='WLKS'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | 见节点初始配置 | 传给底层模型构造器。 |

**调用示例**

```python
trained = flow.train_graph(parts, learner='WLKS', params={'max_epochs': 12}, tuning=search)
```

## Polynormer `Polynormer`

用局部多项式表示进行编码，可启用图内的线性全局注意力。 operator_kwargs 接收 local_layers、global_layers、beta 及 global_attention。PyG 2.7 的局部分支默认启用。

- 输入　`in` 固定图划分（训练、验证与测试图目标）。`tuning` 验证搜索（可选）（固定验证集搜索配置）
- 输出　图学习器及保留的划分

适用于同构图的节点、边、子图、整图分类。将「图目标划分」接到 in，可将「图超参数搜索」接到 tuning。输出可接「图模型报告」。

底层 API　`hscredit.core.models.Polynormer`

固定算法　`learner='Polynormer'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | 见节点初始配置 | 传给底层模型构造器。 |

**调用示例**

```python
trained = flow.train_graph(parts, learner='Polynormer', params={'max_epochs': 12}, tuning=search)
```

## HGT `HGT`

按节点类型投影特征，按规范关系计算异构 Transformer 注意力。 hidden_dim 须能被 heads 整除。节点分类选择 target_type，边分类选择 target_edge_type。

- 输入　`in` 固定图划分（训练、验证与测试图目标）。`tuning` 验证搜索（可选）（固定验证集搜索配置）
- 输出　图学习器及保留的划分

适用于异构图的节点、边、子图、整图分类。将「图目标划分」接到 in，可将「图超参数搜索」接到 tuning。输出可接「图模型报告」。

底层 API　`hscredit.core.models.HGT`

固定算法　`learner='HGT'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | 见节点初始配置 | 传给底层模型构造器。 |

**调用示例**

```python
trained = flow.train_graph(parts, learner='HGT', params={'max_epochs': 12}, tuning=search)
```

## HAN `HAN`

分别聚合不同关系的邻居，并通过语义注意力合并表示。 可将业务元路径预先构造为边类型。hidden_dim 须能被 heads 整除。

- 输入　`in` 固定图划分（训练、验证与测试图目标）。`tuning` 验证搜索（可选）（固定验证集搜索配置）
- 输出　图学习器及保留的划分

适用于异构图的节点、边、子图、整图分类。将「图目标划分」接到 in，可将「图超参数搜索」接到 tuning。输出可接「图模型报告」。

底层 API　`hscredit.core.models.HAN`

固定算法　`learner='HAN'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | 见节点初始配置 | 传给底层模型构造器。 |

**调用示例**

```python
trained = flow.train_graph(parts, learner='HAN', params={'max_epochs': 12}, tuning=search)
```

## RelGNN `RelGNN`

关系型异构图的复合消息传递。将实体到记录的聚合和记录到实体的注意力合并为一层。

- 输入　`in` 固定图划分（训练、验证与测试图目标）。`tuning` 验证搜索（可选）（固定验证集搜索配置）
- 输出　图学习器及保留的划分

适用于异构图的节点、边、子图、整图分类。将「图目标划分」接到 in，可将「图超参数搜索」接到 tuning。输出可接「图模型报告」。

底层 API　`hscredit.core.models.RelGNN`

固定算法　`learner='RelGNN'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | 见节点初始配置 | 传给底层模型构造器。 |

**调用示例**

```python
trained = flow.train_graph(parts, learner='RelGNN', params={'max_epochs': 12}, tuning=search)
```
