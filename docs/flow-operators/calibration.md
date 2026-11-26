# 概率校准算子

[算子目录与公共示例环境](index.md)

各段代码独立使用公共示例变量。可选算法的可用状态和完整构造参数见本机节点属性。

## 二分类概率校准（历史节点） `calibrate_model`

用 S 形函数校准基础模型的概率。

- 输入　`artifact` → `artifact`。`calibration` → `calibration`。接收 分类模型或规则制品 / 数据表
- 输出　分类模型或规则制品

artifact 接分类模型，calibration 接含两类样本的独立校准分区。复用训练标签定义，评估分区继续用于检验校准效果。

底层 API　`hscredit.core.models.ProbabilityCalibrator`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `method` | `'platt'` | 校准方法 可选 platt、isotonic、beta、histogram。 |

**调用示例**

```python
calibrated = flow.calibrate_model(classifier, calibration, method='platt')
```

## Platt 校准 `PlattCalibrator`

用 S 形函数校准基础模型的概率。

- 输入　`artifact` → `artifact`。`calibration` → `calibration`。接收 分类模型或规则制品 / 数据表
- 输出　分类模型或规则制品

artifact 接分类模型，calibration 接含两类样本的独立校准分区。复用训练标签定义，评估分区继续用于检验校准效果。

底层 API　`hscredit.core.models.ProbabilityCalibrator`

固定算法　`method='platt'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.n_bins` | `10` | 默认值为 10 。校准指标与可靠性曲线分箱数，必须为正整数 |
| `options.strategy` | `'uniform'` | 默认值为 'uniform' 。 "uniform" 等宽分箱或 "quantile" 等频分箱 |
| `options.C` | `1.0` | 逻辑回归正则化强度的倒数，必须为有限正数，值越小正则化越强。 默认 1.0。 |

**调用示例**

```python
calibrated = flow.calibrate_model(classifier, calibration, method='platt')
```

## 保序校准 `IsotonicCalibrator`

用单调非参数映射校准概率，校准样本需覆盖模型的主要分数区间。

- 输入　`artifact` → `artifact`。`calibration` → `calibration`。接收 分类模型或规则制品 / 数据表
- 输出　分类模型或规则制品

artifact 接分类模型，calibration 接含两类样本的独立校准分区。复用训练标签定义，评估分区继续用于检验校准效果。

底层 API　`hscredit.core.models.ProbabilityCalibrator`

固定算法　`method='isotonic'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.n_bins` | `10` | 默认值为 10 。校准指标与可靠性曲线分箱数，必须为正整数 |
| `options.strategy` | `'uniform'` | 默认值为 'uniform' 。 "uniform" 等宽分箱或 "quantile" 等频分箱 |
| `options.out_of_bounds` | `'clip'` | 超出校准训练范围时的处理：'clip' 裁剪、'nan' 返回缺失、'raise' 报错。 默认 'clip'。 |

**调用示例**

```python
calibrated = flow.calibrate_model(classifier, calibration, method='isotonic')
```

## Beta 校准 `BetaCalibrator`

用 Beta 校准函数校正概率分布的偏移。

- 输入　`artifact` → `artifact`。`calibration` → `calibration`。接收 分类模型或规则制品 / 数据表
- 输出　分类模型或规则制品

artifact 接分类模型，calibration 接含两类样本的独立校准分区。复用训练标签定义，评估分区继续用于检验校准效果。

底层 API　`hscredit.core.models.ProbabilityCalibrator`

固定算法　`method='beta'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.n_bins` | `10` | 校准指标和可靠性曲线分箱数，正整数，默认 10。 |
| `options.strategy` | `'uniform'` | 评估分箱策略，'uniform' 等宽或 'quantile' 等频，默认 'uniform'。 |

**调用示例**

```python
calibrated = flow.calibrate_model(classifier, calibration, method='beta')
```

## 直方图校准 `HistogramCalibrator`

将预测概率分箱，用各箱的观测比例校准预测。

- 输入　`artifact` → `artifact`。`calibration` → `calibration`。接收 分类模型或规则制品 / 数据表
- 输出　分类模型或规则制品

artifact 接分类模型，calibration 接含两类样本的独立校准分区。复用训练标签定义，评估分区继续用于检验校准效果。

底层 API　`hscredit.core.models.ProbabilityCalibrator`

固定算法　`method='histogram'`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `options.n_bins` | `10` | 默认值为 10 。校准指标与可靠性曲线分箱数，必须为正整数 |
| `options.strategy` | `'quantile'` | 默认值为 'quantile' 。 "uniform" 等宽分箱或 "quantile" 等频分箱 |

**调用示例**

```python
calibrated = flow.calibrate_model(classifier, calibration, method='histogram')
```

## 自定义概率校准 `custom_calibration`

连接分类模型和独立于训练、评估的数据分区，校准结果可接到评分转换或分类评估。

- 输入　`artifact` 分类模型（分类模型或规则制品）。`calibration` 独立校准集（数据表）
- 输出　`out` 校准模型（分类模型或规则制品）

在右栏保留入口签名 def run(artifact, calibration):，按端口返回约定的 Python 对象。

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `code` | 见节点编辑器 | 使用本类别预定义的 run 签名，完整示例见下方。 |

**调用示例**

```python
code = """def run(artifact, calibration):
    from hscredit.web import flow_operators as flow
    return flow.calibrate_model(artifact, calibration, method="platt")
"""
result = custom.run_operator('custom_calibration', code, artifact=classifier, calibration=calibration)
```
