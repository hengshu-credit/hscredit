# 回归模型算子

[算子目录与公共示例环境](index.md)

各段代码独立使用公共示例变量。可选算法的可用状态和完整构造参数见本机节点属性。

## 回归模型训练（历史节点） `train_regression`

以残差连接训练表格神经网络，保留深层非线性变换和输入信息。

- 输入　`train` 训练集 / 回归建模样本（数据表 / 回归样本 / 待绑定标签的双分区）。`test` 评估集（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　回归模型制品

输入带连续目标的回归样本，或分别接入训练表和评估表。输出可接回归评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `model` | `'resnet'` | 回归模型 可选 resnet、fttransformer、tabm、tabnet、tabpfn。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |

**调用示例**

```python
regressor = flow.train_regression(reg_samples, model='resnet', params={'max_epochs': 5})
```

## 自定义回归模型 `custom_regressor`

分别连接经过同一回归标签定义的训练与评估分区，自动沿用目标和候选特征。

- 输入　`train` 训练集（数据表）。`test` 评估集（数据表）
- 输出　`out` 回归模型（回归模型制品）

在右栏保留入口签名 def run(train, test):，按端口返回约定的 Python 对象。

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `code` | 见节点编辑器 | 使用本类别预定义的 run 签名，完整示例见下方。 |

**调用示例**

```python
code = """def run(train, test):
    from hscredit.web import flow_operators as flow
    return flow.train_regression(train, test, model="LinearRegression")
"""
result = custom.run_operator('custom_regressor', code, train=reg_train, test=reg_test)
```

## 线性回归 `LinearRegression`

按最小二乘拟合连续目标，适合衡量线性基线误差。

- 输入　`train` 训练集 / 回归建模样本（数据表 / 回归样本 / 待绑定标签的双分区）。`test` 评估集（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　回归模型制品

输入带连续目标的回归样本，或分别接入训练表和评估表。输出可接回归评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`sklearn.linear_model.LinearRegression`

固定算法　`model='LinearRegression'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `params.fit_intercept` | `True` | 控制是否拟合截距。 |

**调用示例**

```python
regressor = flow.train_regression(reg_samples, model='LinearRegression', params={'fit_intercept': True})
```

## 岭回归 `Ridge`

用 L2 正则化收缩回归系数，适合输入变量相关的场景。

- 输入　`train` 训练集 / 回归建模样本（数据表 / 回归样本 / 待绑定标签的双分区）。`test` 评估集（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　回归模型制品

输入带连续目标的回归样本，或分别接入训练表和评估表。输出可接回归评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`sklearn.linear_model.Ridge`

固定算法　`model='Ridge'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `params.alpha` | `1.0` | 正则化惩罚系数。 |

**调用示例**

```python
regressor = flow.train_regression(reg_samples, model='Ridge', params={'alpha': 2.0})
```

## Lasso 回归 `Lasso`

用 L1 正则化产生稀疏的回归系数。

- 输入　`train` 训练集 / 回归建模样本（数据表 / 回归样本 / 待绑定标签的双分区）。`test` 评估集（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　回归模型制品

输入带连续目标的回归样本，或分别接入训练表和评估表。输出可接回归评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`sklearn.linear_model.Lasso`

固定算法　`model='Lasso'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `params.alpha` | `1.0` | 正则化惩罚系数。 |
| `params.max_iter` | `1000` | 最大迭代次数。 |

**调用示例**

```python
regressor = flow.train_regression(reg_samples, model='Lasso', params={'alpha': 0.1})
```

## 弹性网回归 `ElasticNet`

同时施加 L1 与 L2 惩罚。l1_ratio 控制两者的混合。

- 输入　`train` 训练集 / 回归建模样本（数据表 / 回归样本 / 待绑定标签的双分区）。`test` 评估集（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　回归模型制品

输入带连续目标的回归样本，或分别接入训练表和评估表。输出可接回归评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`sklearn.linear_model.ElasticNet`

固定算法　`model='ElasticNet'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `params.alpha` | `1.0` | 正则化惩罚系数。 |
| `params.l1_ratio` | `0.5` | L1 惩罚在混合惩罚中的比例。 |
| `params.max_iter` | `1000` | 最大迭代次数。 |

**调用示例**

```python
regressor = flow.train_regression(reg_samples, model='ElasticNet', params={'l1_ratio': 0.3})
```

## 决策树回归 `DecisionTreeRegressor`

按特征阈值递归切分后估计叶节点的连续响应。

- 输入　`train` 训练集 / 回归建模样本（数据表 / 回归样本 / 待绑定标签的双分区）。`test` 评估集（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　回归模型制品

输入带连续目标的回归样本，或分别接入训练表和评估表。输出可接回归评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`sklearn.tree.DecisionTreeRegressor`

固定算法　`model='DecisionTreeRegressor'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `params.max_depth` | `6` | 树的最大深度。 |
| `params.min_samples_leaf` | `1` | 叶节点最少训练样本数。 |

**调用示例**

```python
regressor = flow.train_regression(reg_samples, model='DecisionTreeRegressor', params={'max_depth': 4})
```

## 随机森林回归 `RandomForestRegressor`

对多棵回归树的连续预测取集成结果。

- 输入　`train` 训练集 / 回归建模样本（数据表 / 回归样本 / 待绑定标签的双分区）。`test` 评估集（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　回归模型制品

输入带连续目标的回归样本，或分别接入训练表和评估表。输出可接回归评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`sklearn.ensemble.RandomForestRegressor`

固定算法　`model='RandomForestRegressor'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `params.n_estimators` | `100` | 基学习器或集成成员数。 |
| `params.max_depth` | `6` | 树的最大深度。 |
| `params.min_samples_leaf` | `1` | 叶节点最少训练样本数。 |

**调用示例**

```python
regressor = flow.train_regression(reg_samples, model='RandomForestRegressor', params={'n_estimators': 80})
```

## 极端随机树回归 `ExtraTreesRegressor`

利用随机阈值和树集成估计非线性连续响应。

- 输入　`train` 训练集 / 回归建模样本（数据表 / 回归样本 / 待绑定标签的双分区）。`test` 评估集（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　回归模型制品

输入带连续目标的回归样本，或分别接入训练表和评估表。输出可接回归评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`sklearn.ensemble.ExtraTreesRegressor`

固定算法　`model='ExtraTreesRegressor'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `params.n_estimators` | `100` | 基学习器或集成成员数。 |
| `params.max_depth` | `6` | 树的最大深度。 |
| `params.min_samples_leaf` | `1` | 叶节点最少训练样本数。 |

**调用示例**

```python
regressor = flow.train_regression(reg_samples, model='ExtraTreesRegressor', params={'n_estimators': 80})
```

## 梯度提升树回归 `GradientBoostingRegressor`

逐步拟合回归残差，学习率控制每轮模型更新。

- 输入　`train` 训练集 / 回归建模样本（数据表 / 回归样本 / 待绑定标签的双分区）。`test` 评估集（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　回归模型制品

输入带连续目标的回归样本，或分别接入训练表和评估表。输出可接回归评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`sklearn.ensemble.GradientBoostingRegressor`

固定算法　`model='GradientBoostingRegressor'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `params.n_estimators` | `100` | 基学习器或集成成员数。 |
| `params.learning_rate` | `0.05` | 每轮更新的步长。 |
| `params.max_depth` | `3` | 树的最大深度。 |

**调用示例**

```python
regressor = flow.train_regression(reg_samples, model='GradientBoostingRegressor', params={'learning_rate': 0.05})
```

## 支持向量回归 `SVR`

用支持向量回归拟合连续响应，epsilon 定义误差容忍带。

- 输入　`train` 训练集 / 回归建模样本（数据表 / 回归样本 / 待绑定标签的双分区）。`test` 评估集（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　回归模型制品

输入带连续目标的回归样本，或分别接入训练表和评估表。输出可接回归评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`sklearn.svm.SVR`

固定算法　`model='SVR'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `params.C` | `1.0` | 正则化强度的倒数。 |
| `params.epsilon` | `0.1` | 回归误差容忍带。 |
| `params.kernel` | `'rbf'` | 核函数类型。 |

**调用示例**

```python
regressor = flow.train_regression(reg_samples, model='SVR', params={'epsilon': 0.2})
```

## XGBoost 回归 `XGBRegressor`

用 XGBoost 提升树最小化回归损失。

- 输入　`train` 训练集 / 回归建模样本（数据表 / 回归样本 / 待绑定标签的双分区）。`test` 评估集（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　回归模型制品

输入带连续目标的回归样本，或分别接入训练表和评估表。输出可接回归评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`xgboost.XGBRegressor`

固定算法　`model='XGBRegressor'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `params.n_estimators` | `100` | 基学习器或集成成员数。 |
| `params.learning_rate` | `0.05` | 每轮更新的步长。 |
| `params.max_depth` | `4` | 树的最大深度。 |

**调用示例**

```python
regressor = flow.train_regression(reg_samples, model='XGBRegressor', params={'n_estimators': 80})
```

## LightGBM 回归 `LGBMRegressor`

用 LightGBM 的树集成拟合连续目标。

- 输入　`train` 训练集 / 回归建模样本（数据表 / 回归样本 / 待绑定标签的双分区）。`test` 评估集（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　回归模型制品

输入带连续目标的回归样本，或分别接入训练表和评估表。输出可接回归评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`lightgbm.LGBMRegressor`

固定算法　`model='LGBMRegressor'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `params.n_estimators` | `100` | 基学习器或集成成员数。 |
| `params.learning_rate` | `0.05` | 每轮更新的步长。 |
| `params.num_leaves` | `31` | 每棵树的最大叶数。 |

**调用示例**

```python
regressor = flow.train_regression(reg_samples, model='LGBMRegressor', params={'n_estimators': 80})
```

## CatBoost 回归 `CatBoostRegressor`

用 CatBoost 提升树拟合连续目标，iterations 控制迭代轮数。

- 输入　`train` 训练集 / 回归建模样本（数据表 / 回归样本 / 待绑定标签的双分区）。`test` 评估集（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　回归模型制品

输入带连续目标的回归样本，或分别接入训练表和评估表。输出可接回归评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`catboost.CatBoostRegressor`

固定算法　`model='CatBoostRegressor'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `params.iterations` | `100` | 提升迭代次数。 |
| `params.depth` | `4` | 树深度。 |
| `params.learning_rate` | `0.05` | 每轮更新的步长。 |

**调用示例**

```python
regressor = flow.train_regression(reg_samples, model='CatBoostRegressor', params={'iterations': 80})
```

## NGBoost 回归 `NGBRegressor`

用自然梯度提升学习连续目标的条件分布，并生成点预测。

- 输入　`train` 训练集 / 回归建模样本（数据表 / 回归样本 / 待绑定标签的双分区）。`test` 评估集（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　回归模型制品

输入带连续目标的回归样本，或分别接入训练表和评估表。输出可接回归评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`ngboost.NGBRegressor`

固定算法　`model='NGBRegressor'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `params.n_estimators` | `100` | 基学习器或集成成员数。 |
| `params.learning_rate` | `0.05` | 每轮更新的步长。 |

**调用示例**

```python
regressor = flow.train_regression(reg_samples, model='NGBRegressor', params={'n_estimators': 80})
```

## FTTransformer 回归 `FTTransformerRegressor`

将表格字段编码为特征 token，通过注意力学习字段间交互。

- 输入　`train` 训练集 / 回归建模样本（数据表 / 回归样本 / 待绑定标签的双分区）。`test` 评估集（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　回归模型制品

输入带连续目标的回归样本，或分别接入训练表和评估表。输出可接回归评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`hscredit.core.models.FTTransformer`

固定算法　`model='fttransformer'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `params.max_epochs` | `30` | 最大训练轮数。 |
| `params.batch_size` | `256` | 每批训练样本量。 |
| `params.learning_rate` | `0.001` | 每轮更新的步长。 |

**调用示例**

```python
regressor = flow.train_regression(reg_samples, model='fttransformer', params={'max_epochs': 5})
```

## ResNet 回归 `ResNetRegressor`

以残差连接训练表格神经网络，保留深层非线性变换和输入信息。

- 输入　`train` 训练集 / 回归建模样本（数据表 / 回归样本 / 待绑定标签的双分区）。`test` 评估集（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　回归模型制品

输入带连续目标的回归样本，或分别接入训练表和评估表。输出可接回归评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`hscredit.core.models.ResNet`

固定算法　`model='resnet'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `params.max_epochs` | `30` | 最大训练轮数。 |
| `params.batch_size` | `256` | 每批训练样本量。 |
| `params.learning_rate` | `0.001` | 每轮更新的步长。 |

**调用示例**

```python
regressor = flow.train_regression(reg_samples, model='resnet', params={'max_epochs': 5})
```

## TabM 回归 `TabMRegressor`

使用 TabM 表格神经网络学习多预测分支的集成表示。

- 输入　`train` 训练集 / 回归建模样本（数据表 / 回归样本 / 待绑定标签的双分区）。`test` 评估集（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　回归模型制品

输入带连续目标的回归样本，或分别接入训练表和评估表。输出可接回归评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`hscredit.core.models.TabM`

固定算法　`model='tabm'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `params.max_epochs` | `30` | 最大训练轮数。 |
| `params.batch_size` | `256` | 每批训练样本量。 |
| `params.learning_rate` | `0.001` | 每轮更新的步长。 |

**调用示例**

```python
regressor = flow.train_regression(reg_samples, model='tabm', params={'max_epochs': 5})
```

## TabNet 回归 `TabNetRegressor`

使用 TabNet 的分步注意力机制选择特征并学习表格表示。

- 输入　`train` 训练集 / 回归建模样本（数据表 / 回归样本 / 待绑定标签的双分区）。`test` 评估集（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　回归模型制品

输入带连续目标的回归样本，或分别接入训练表和评估表。输出可接回归评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`hscredit.core.models.TabNet`

固定算法　`model='tabnet'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `params.max_epochs` | `30` | 最大训练轮数。 |
| `params.batch_size` | `256` | 每批训练样本量。 |
| `params.learning_rate` | `0.02` | 每轮更新的步长。 |

**调用示例**

```python
regressor = flow.train_regression(reg_samples, model='tabnet', params={'max_epochs': 5})
```

## TabPFN 回归 `TabPFNRegressor`

使用表格预训练模型完成预测。运行时需要本机具备相应依赖与模型资源。

- 输入　`train` 训练集 / 回归建模样本（数据表 / 回归样本 / 待绑定标签的双分区）。`test` 评估集（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　回归模型制品

输入带连续目标的回归样本，或分别接入训练表和评估表。输出可接回归评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。

底层 API　`hscredit.core.models.TabPFN`

固定算法　`model='tabpfn'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `params.n_estimators` | `4` | 基学习器或集成成员数。 |
| `params.device` | `'cpu'` | 模型的执行设备。 |

**调用示例**

```python
regressor = flow.train_regression(reg_samples, model='tabpfn', params={'n_estimators': 4})
```

## FTTransformer 预训练＋回归 `FTTransformerSemiRegressor`

将表格字段编码为特征 token，通过注意力学习字段间交互。

- 输入　`train` 训练集 / 回归建模样本（数据表 / 回归样本 / 待绑定标签的双分区）。`test` 独立评估集（数据表）。`unlabeled` 无标签预训练集（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　回归模型制品

输入带连续目标的回归样本，或分别接入训练表和评估表。输出可接回归评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。 将另一个字段结构相同的独立无标签分区接到 unlabeled，先预训练再用有标签样本拟合。

底层 API　`hscredit.core.models.FTTransformer`

固定算法　`model='fttransformer'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `pretrain_epochs` | `10` | 预训练轮数 |
| `pretraining_ratio` | `0.5` | 预训练遮盖比例 |
| `pretrain_params` | `{}` | 传给半监督模型的 pretrain 方法。 |
| `params.max_epochs` | `30` | 最大训练轮数。 |
| `params.batch_size` | `256` | 每批训练样本量。 |
| `params.learning_rate` | `0.001` | 每轮更新的步长。 |

**调用示例**

```python
regressor = flow.train_regression(reg_samples, model='fttransformer', params={'max_epochs': 5},
                                 unlabeled=unlabeled, pretrain_epochs=3)
```

## ResNet 预训练＋回归 `ResNetSemiRegressor`

以残差连接训练表格神经网络，保留深层非线性变换和输入信息。

- 输入　`train` 训练集 / 回归建模样本（数据表 / 回归样本 / 待绑定标签的双分区）。`test` 独立评估集（数据表）。`unlabeled` 无标签预训练集（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　回归模型制品

输入带连续目标的回归样本，或分别接入训练表和评估表。输出可接回归评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。 将另一个字段结构相同的独立无标签分区接到 unlabeled，先预训练再用有标签样本拟合。

底层 API　`hscredit.core.models.ResNet`

固定算法　`model='resnet'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `pretrain_epochs` | `10` | 预训练轮数 |
| `pretraining_ratio` | `0.5` | 预训练遮盖比例 |
| `pretrain_params` | `{}` | 传给半监督模型的 pretrain 方法。 |
| `params.max_epochs` | `30` | 最大训练轮数。 |
| `params.batch_size` | `256` | 每批训练样本量。 |
| `params.learning_rate` | `0.001` | 每轮更新的步长。 |

**调用示例**

```python
regressor = flow.train_regression(reg_samples, model='resnet', params={'max_epochs': 5},
                                 unlabeled=unlabeled, pretrain_epochs=3)
```

## TabM 预训练＋回归 `TabMSemiRegressor`

使用 TabM 表格神经网络学习多预测分支的集成表示。

- 输入　`train` 训练集 / 回归建模样本（数据表 / 回归样本 / 待绑定标签的双分区）。`test` 独立评估集（数据表）。`unlabeled` 无标签预训练集（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　回归模型制品

输入带连续目标的回归样本，或分别接入训练表和评估表。输出可接回归评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。 将另一个字段结构相同的独立无标签分区接到 unlabeled，先预训练再用有标签样本拟合。

底层 API　`hscredit.core.models.TabM`

固定算法　`model='tabm'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `pretrain_epochs` | `10` | 预训练轮数 |
| `pretraining_ratio` | `0.5` | 预训练遮盖比例 |
| `pretrain_params` | `{}` | 传给半监督模型的 pretrain 方法。 |
| `params.max_epochs` | `30` | 最大训练轮数。 |
| `params.batch_size` | `256` | 每批训练样本量。 |
| `params.learning_rate` | `0.001` | 每轮更新的步长。 |

**调用示例**

```python
regressor = flow.train_regression(reg_samples, model='tabm', params={'max_epochs': 5},
                                 unlabeled=unlabeled, pretrain_epochs=3)
```

## TabNet 预训练＋回归 `TabNetSemiRegressor`

使用 TabNet 的分步注意力机制选择特征并学习表格表示。

- 输入　`train` 训练集 / 回归建模样本（数据表 / 回归样本 / 待绑定标签的双分区）。`test` 独立评估集（数据表）。`unlabeled` 无标签预训练集（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　回归模型制品

输入带连续目标的回归样本，或分别接入训练表和评估表。输出可接回归评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。 将另一个字段结构相同的独立无标签分区接到 unlabeled，先预训练再用有标签样本拟合。

底层 API　`hscredit.core.models.TabNet`

固定算法　`model='tabnet'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `pretrain_epochs` | `10` | 预训练轮数 |
| `pretraining_ratio` | `0.5` | 预训练遮盖比例 |
| `pretrain_params` | `{}` | 传给半监督模型的 pretrain 方法。 |
| `params.max_epochs` | `30` | 最大训练轮数。 |
| `params.batch_size` | `256` | 每批训练样本量。 |
| `params.learning_rate` | `0.02` | 每轮更新的步长。 |

**调用示例**

```python
regressor = flow.train_regression(reg_samples, model='tabnet', params={'max_epochs': 5},
                                 unlabeled=unlabeled, pretrain_epochs=3)
```

## TabPFN 预训练＋回归 `TabPFNSemiRegressor`

使用表格预训练模型完成预测。运行时需要本机具备相应依赖与模型资源。

- 输入　`train` 训练集 / 回归建模样本（数据表 / 回归样本 / 待绑定标签的双分区）。`test` 独立评估集（数据表）。`unlabeled` 无标签预训练集（数据表）。`tuning` 搜索配置（可选）（搜索配置）。`labels` 标签定义（可选）（标签规则）
- 输出　回归模型制品

输入带连续目标的回归样本，或分别接入训练表和评估表。输出可接回归评估。 params 配置构造参数，fit_params 配置训练方法参数，tuning 可连接搜索配置。 将另一个字段结构相同的独立无标签分区接到 unlabeled，先预训练再用有标签样本拟合。

底层 API　`hscredit.core.models.TabPFN`

固定算法　`model='tabpfn'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `params` | `{}` | 传给底层模型构造器。 |
| `fit_params` | `{}` | 传给 fit 方法。样本权重可填训练分区字段名。 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |
| `features` | `[]` | 显式选择本步骤使用的候选列。 |
| `pretrain_epochs` | `10` | 预训练轮数 |
| `pretraining_ratio` | `0.5` | 预训练遮盖比例 |
| `pretrain_params` | `{}` | 传给半监督模型的 pretrain 方法。 |
| `params.n_estimators` | `4` | 基学习器或集成成员数。 |
| `params.device` | `'cpu'` | 模型的执行设备。 |

**调用示例**

```python
regressor = flow.train_regression(reg_samples, model='tabpfn', params={'n_estimators': 4},
                                 unlabeled=unlabeled, pretrain_epochs=3)
```
