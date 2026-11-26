# 评分转换算子

[算子目录与公共示例环境](index.md)

各段代码独立使用公共示例变量。可选算法的可用状态和完整构造参数见本机节点属性。

## 概率转评分（历史节点） `score_model`

用对数赔率刻度映射分数，base_score 与 pdo 定义基准和尺度。

- 输入　`in` → `artifact`。接收 分类模型或规则制品
- 输出　分类模型或规则制品

输入已拟合的分类模型制品，使用训练分区建立概率到分数的映射，再接评估节点。direction 控制分数随风险的方向。

底层 API　`hscredit.core.models.ProbabilityScoreCard`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `base_score` | `600` | 基准分 |
| `pdo` | `20` | 赔率翻倍分差 |

**调用示例**

```python
scorecard = flow.score_model(classifier, method='standard', options={'direction': 'descending'})
```

## 标准评分转换 `StandardScoreTransformer`

用对数赔率刻度映射分数，base_score 与 pdo 定义基准和尺度。

- 输入　`in` → `artifact`。接收 分类模型或规则制品
- 输出　分类模型或规则制品

输入已拟合的分类模型制品，使用训练分区建立概率到分数的映射，再接评估节点。direction 控制分数随风险的方向。

底层 API　`hscredit.core.models.ProbabilityScoreCard`

固定算法　`method='standard'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.direction` | `'descending'` | 评分方向，默认'descending'(信用分模式) |
| `options.lower` | `None` | 评分下界，默认None(不限制) |
| `options.upper` | `None` | 评分上界，默认None(不限制) |
| `options.base_odds` | `0.05` | 基准坏好比 p/(1-p)，默认0.05，对应坏样本率0.05/1.05； |
| `options.base_score` | `600` | 基准分数，默认600 |
| `options.pdo` | `20` | Point of Double Odds，默认20 |

**调用示例**

```python
scorecard = flow.score_model(classifier, method='standard', options={'direction': 'descending'})
```

## 线性评分转换 `LinearScoreTransformer`

在线性刻度上将概率映射为分数，可设置输出上下界。

- 输入　`in` → `artifact`。接收 分类模型或规则制品
- 输出　分类模型或规则制品

输入已拟合的分类模型制品，使用训练分区建立概率到分数的映射，再接评估节点。direction 控制分数随风险的方向。

底层 API　`hscredit.core.models.ProbabilityScoreCard`

固定算法　`method='linear'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.direction` | `'descending'` | 评分方向，默认'ascending'(欺诈分模式) |
| `options.lower` | `None` | 评分下界，默认0 |
| `options.upper` | `None` | 评分上界，默认100 |
| `options.decimal` | `0` | 评分精度，默认0 |
| `options.clip` | `True` | 是否截断，默认True |

**调用示例**

```python
scorecard = flow.score_model(classifier, method='linear', options={'direction': 'descending'})
```

## 分位数评分转换 `QuantileScoreTransformer`

按训练概率的分位分布建立评分映射，适用于关注相对排序的场景。

- 输入　`in` → `artifact`。接收 分类模型或规则制品
- 输出　分类模型或规则制品

输入已拟合的分类模型制品，使用训练分区建立概率到分数的映射，再接评估节点。direction 控制分数随风险的方向。

底层 API　`hscredit.core.models.ProbabilityScoreCard`

固定算法　`method='quantile'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.direction` | `'descending'` | 评分方向，默认'ascending'(欺诈分模式) |
| `options.lower` | `None` | 评分下界，默认0 |
| `options.upper` | `None` | 评分上界，默认100 |
| `options.n_quantiles` | `100` | 分位数数量，默认100 |
| `options.decimal` | `0` | 评分精度，默认0 |
| `options.clip` | `True` | 是否截断，默认True |

**调用示例**

```python
scorecard = flow.score_model(classifier, method='quantile', options={'direction': 'descending'})
```

## Box-Cox 评分转换 `BoxCoxScoreTransformer`

对概率做 Box-Cox 变换后映射到评分区间，检查训练与评估的分数分布。

- 输入　`in` → `artifact`。接收 分类模型或规则制品
- 输出　分类模型或规则制品

输入已拟合的分类模型制品，使用训练分区建立概率到分数的映射，再接评估节点。direction 控制分数随风险的方向。

底层 API　`hscredit.core.models.ProbabilityScoreCard`

固定算法　`method='boxcox'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.direction` | `'descending'` | 评分方向，默认'descending'(信用分模式) |
| `options.lower` | `None` | 评分下界，默认300 |
| `options.upper` | `None` | 评分上界，默认1000 |
| `options.lmbda` | `None` | Box-Cox λ 参数，默认None(从数据自动估计) |
| `options.shift` | `1e-06` | odds 偏移量，防止 odds=0 时 Box-Cox 失败，默认1e-6 |
| `options.decimal` | `0` | 评分精度(小数位数)，默认0(整数) |

**调用示例**

```python
scorecard = flow.score_model(classifier, method='boxcox', options={'direction': 'descending'})
```

## 自定义评分转换 `custom_score`

接入分类或校准模型，评分模型可接到分类与规则评估。

- 输入　`artifact` 分类模型（分类模型或规则制品）
- 输出　`out` 评分模型（分类模型或规则制品）

在右栏保留入口签名 def run(artifact):，按端口返回约定的 Python 对象。

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `code` | 见节点编辑器 | 使用本类别预定义的 run 签名，完整示例见下方。 |

**调用示例**

```python
code = """def run(artifact):
    from hscredit.web import flow_operators as flow
    return flow.score_model(artifact, base_score=600, pdo=20)
"""
result = custom.run_operator('custom_score', code, artifact=classifier)
```
