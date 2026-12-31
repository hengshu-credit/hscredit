# 模型调参算子

[算子目录与公共示例环境](index.md)

各段代码独立使用公共示例变量。可选算法的可用状态和完整构造参数见本机节点属性。

## 超参数搜索 `configure_search`

为模型声明候选参数空间和选模指标，接入模型后才开始搜索。

- 输入　无上游端口
- 输出　搜索配置

cv 为折数，设为 None 时按 validation_fraction 在训练分区内留出。键名须属于接入模型的构造参数。

底层 API　`hscredit.core.models.ModelTuner`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `search_space` | `{}` | 键为模型参数，值为候选列表或搜索维度配置。 |
| `sampler` | `'tpe'` | 采样方法 |
| `sampler_kwargs` | `{}` | 传给采样器构造方法的关键字参数。 |
| `hub_package` | `'samplers/auto_sampler'` | OptunaHub 包路径 |
| `hub_class` | `'AutoSampler'` | 采样器类名 |
| `n_trials` | `10` | 最多尝试的参数组合数。 |
| `cv` | `3` | 训练集内部的折数，None 表示单次留出。 |
| `validation_fraction` | `0.2` | 单次留出时分配给内部验证的样本比例。 |
| `metric` | `'auto'` | 选模指标 |
| `metric_params` | `{}` | 传给选模指标的参数。 |
| `metric_code` | 见节点编辑器 | 选择自定义指标时，定义接收真实值和预测值的 metric 函数。 |
| `metric_direction` | `'minimize'` | 自定义指标选择较大或较小的结果。 可选 minimize、maximize。 |

**调用示例**

```python
search = flow.configure_search(search_space={'C': [0.1, 1.0]}, sampler='grid', cv=3)
classifier = flow.train_model(samples, model='logistic', tuning=search)
```

## 图超参数搜索 `graph_search`

在同一验证集比较图模型超参数。

- 输入　无上游端口
- 输出　固定验证集搜索配置

接到图学习器的 tuning 端口。网格搜索最多 64 组。Optuna 可从列表或 int、float 区间采样，默认 20 次，最多 64 次。自动选模默认分类用 log_loss，回归用 rmse。误差、log_loss 和 brier 越小越好，其他指标越大越好。auc、ks 适用于二分类。

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `search_method` | `'grid'` | 搜索方法 可选 grid、optuna。 |
| `candidates` | `None` | 未填写时按搜索方法选择默认学习率空间。 |
| `n_trials` | `None` | 最多尝试的参数组合数。 |
| `metric` | `'auto'` | 验证指标 可选 auto、accuracy、macro_f1、f1、log_loss、brier、auc、ks、rmse、mae、mse、r2。 |

**调用示例**

```python
search = flow.graph_search(search_method='optuna', n_trials=12, metric='brier',
    candidates={'hidden_dim': [16, 32], 'learning_rate': {'type': 'float', 'low': 0.001, 'high': 0.02, 'log': True}})
```

## 自定义模型调参 `custom_tuning`

返回包含搜索空间的配置字典，接到模型的搜索配置端口。

- 输入　无上游端口
- 输出　`out` 搜索配置（搜索配置）

在右栏保留入口签名 def run():，按端口返回约定的 Python 对象。

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `code` | 见节点编辑器 | 使用本类别预定义的 run 签名，完整示例见下方。 |

**调用示例**

```python
code = """def run():
    return {"search_space": {"C": [0.1, 1.0, 10.0]}}
"""
result = custom.run_operator('custom_tuning', code)
```
