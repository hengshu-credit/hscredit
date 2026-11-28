# 数据挖掘算子

[算子目录与公共示例环境](index.md)

各段代码独立使用公共示例变量。可选算法的可用状态和完整构造参数见本机节点属性。

## 单特征规则挖掘 `mine_rules`

在训练样本中按单特征分箱生成候选规则，并按提升度与覆盖样本量筛选。

- 输入　`in` → `samples`。接收 分类样本
- 输出　候选规则集

min_lift 限定最低提升度，min_samples 限定命中样本量，top_n 限定候选数。没有规则时检查阈值和输入分布。

底层 API　`hscredit.report.mining.SingleFeatureRuleMiner`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `method` | `'quantile'` | 规则分箱方法 可选 uniform、quantile、tree、chi、best_ks、best_iv、mdlp、or_tools、cp_sat、cart、kmeans、monotonic、genetic、smooth、kernel_density、best_lift、target_bad_rate。 |
| `max_bins` | `5` | 最大箱数 |
| `options` | `{}` | 传给本节点对应的算法构造器。 |
| `min_lift` | `1.0` | 最小 LIFT |
| `min_samples` | `10` | 最小命中数 |
| `top_n` | `5` | 按规则挖掘排序保留的候选条数。 |
| `options.exclude_cols` | `None` | 默认值为 None 。需要排除的列名列表 |
| `options.min_n_bins` | `1` | 最小分箱数，默认2。同binning模块的min_n_bins |
| `options.min_bin_size` | `1` | 每箱最小样本数或占比，默认0.05 |
| `options.max_bin_size` | `None` | 每箱最大样本数或占比，默认None |
| `options.monotonic` | `False` | 坏样本率单调性约束，默认False |
| `options.min_chi2_threshold` | `3.841` | 卡方分箱合并阈值，默认3.841 (p=0.05, df=1) |

**调用示例**

```python
mined_rules = flow.mine_rules(samples, min_lift=1.0, min_samples=10, top_n=5)
```

## 手工树规则挖掘 `mine_tree_rules`

手工调整二叉树或多叉树，在训练样本筛选有效叶规则。

- 输入　`in` → `data`。接收 数据表 / 分类样本
- 输出　`out` 有效规则（候选规则集）。`all` 全部叶规则（候选规则集）

全部叶规则可接跨样本评估；有效规则按训练命中数和 LIFT 筛选，接规则集策略即可发布。

底层 API　`hscredit.report.mining.ManualTreeExtractor`、`hscredit.report.mining.MultiwayTreeExtractor`

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `mode` | `'binary'` | 树类型 可选 binary、multiway。 |
| `max_depth` | `3` | 最大树深 |
| `min_samples_leaf` | `20` | 叶节点最少样本数 |
| `min_lift` | `1` | 有效规则最小训练 LIFT |
| `top_n` | `5` | 按规则挖掘排序保留的候选条数。 |
| `tree_edits` | `[]` | 手工分裂与剪枝 |
| `seed` | `42` | 固定抽样或训练的伪随机序列。 |

**调用示例**

```python
rules = flow.mine_tree_rules(samples, mode='binary', min_lift=1.0)
```

## 自定义数据挖掘 `custom_mining`

接入训练与评估样本，候选规则可接到规则集策略。

- 输入　`samples` 训练与评估样本（分类样本 / 特征流水线）
- 输出　`out` 候选规则（候选规则集）

在右栏保留入口签名 def run(samples):，按端口返回约定的 Python 对象。

| 配置项 | 初始值 | 作用 |
| --- | --- | --- |
| `code` | 见节点编辑器 | 使用本类别预定义的 run 签名，完整示例见下方。 |

**调用示例**

```python
code = """def run(samples):
    from hscredit.web import flow_operators as flow
    return flow.mine_rules(samples)
"""
result = custom.run_operator('custom_mining', code, samples=samples)
```
