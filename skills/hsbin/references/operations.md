# hsbin 操作参考

## 公共信封

所有操作使用 `version="1"`。`inputs` 保存数据或 artifact 来源，`parameters` 只保存 hscredit 业务参数，`output` 控制产物目录、名称、格式和覆盖策略。

```json
{
  "version": "1",
  "operation": "feature_bin_stats",
  "inputs": {
    "data": {"kind": "file", "path": "data/sample.xlsx", "sheet_name": "建模样本"}
  },
  "parameters": {
    "feature": ["score", "age"],
    "target": "target",
    "method": "quantile",
    "max_n_bins": 5,
    "n_jobs": 1
  },
  "output": {
    "directory": "outputs",
    "name": "变量分箱统计",
    "overwrite": false
  },
  "environment": {"mode": "isolated", "reuse": true}
}
```

## 表格分析

| operation | 主要输入 | 产物 |
|---|---|---|
| `feature_bin_stats` | `data`，单个或多个 `feature` / `features`，`target` 或 `overdue+dpds` | 分箱统计 Excel，可选规则 JSON 及各字段的分箱器 |
| `feature_bin_stats_2d` | `data`，两个 `features`，`target` 或 `overdue+dpds` | 二维交叉分箱统计 Excel，可选二维分箱器 |
| `benchmark_binning_methods` | `data`，一个数值 `feature`，可选 `methods` 及目标配置 | 方法对比 Excel，未传目标时默认 `MOB1` 和 `[3,0]` |
| `feature_binning_summary` | `data`; `feature`, `methods`, 目标配置 | 摘要和各方法明细 Excel |
| `feature_group_binning_summary` | `data`; 上述参数，加 `date` 或 `group` | 分组摘要和明细 Excel |
| `feature_efficiency_analysis` | `data`; `feature`, 目标配置，可选日期/分组 | 手工/自动表、规则 JSON、比较图和趋势图 |

一维统计可同时传数值、类别字段。设置 `return_rules=true` 会额外导出按特征组织的规则 JSON，`return_binner=true` 会为各个字段保存独立制品，`summary.binners` 将字段对应到文件名。二维统计设置 `return_binner=true` 会额外保存一个联合分箱器。复用时传 `inputs.binner`，一维场景也可传 `parameters.binner={"score":{"input":"已拟合评分分箱器"}}`。

一维拟合、统计、方法对比和摘要支持底层算法专属参数，如等频分箱的 `quantiles`。多个方法使用不同配置时，摘要可传 `bin_params={"quantile":{"max_n_bins":4},"tree":{"max_n_bins":6}}`。

如下请求在一个工作簿中先写入分组摘要，再按字段、方法和分组写入明细。只需多字段合并在一张表时，直接使用 `feature_bin_stats`。

```json
{
  "version": "1",
  "operation": "feature_group_binning_summary",
  "inputs": {"data": {"kind": "file", "path": "data/sample.xlsx", "sheet_name": "建模样本"}},
  "parameters": {
    "features": ["score", "age"], "methods": ["quantile", "tree"],
    "date": "apply_date", "freq": "M", "target": "target", "n_jobs": 1
  },
  "output": {"directory": "outputs", "name": "月度分箱对比"}
}
```

表格分析的多标签逾期分析使用一次请求。`overdue` 和 `dpds` 都使用列表，由 hscredit 展开全部组合并生成一个 Excel。不要按单个逾期字段或单个阈值拆分请求。运行结果在原表格摘要之外通过 `summary.label_combinations` 返回实际组合。

使用 `overdue_operator` 指定 `>`、`>=`、`<` 或 `<=`，表格分析默认 `>`。`del_grey=True` 时，`>` 剔除 `(0, dpd]`，`>=` 剔除 `(0, dpd)`，`<`、`<=` 不剔灰。`summary.overdue_operator` 记录本次组合使用的比较符；`bin_overdues_plot` 保留 `>=` 的历史默认值。

`summary.label_combinations` 中的阈值与计算值一致：整数小数和数值字符串会规范化，组合式表格分析去重阈值。`feature_efficiency_analysis` 使用统一参数 `dpds`（标量或列表），同时支持 `target` 字典，也返回比较符和标签组合。原始数据 `bin_overdues_plot` 按逾期列和阈值一一对应记录，保留重复阈值；现成分箱表绘图不追加推测的比较符。

## 分箱器生命周期

| operation | 必要参数 | 说明 |
|---|---|---|
| `optimal_binning_fit` | `inputs.data`; `features`, `target` | 拟合并输出 artifact、转换结果和分箱表 |
| `optimal_binning_fit_transform` | 同上 | 拟合并转换；与 fit 使用同一安全契约 |
| `optimal_binning_transform` | `inputs.data`, `inputs.binner`; 可选 `features`, `metric` | 使用已拟合一维分箱器 |
| `optimal_binning_2d_fit` | `inputs.data`; 两个 `features`, `target` | 拟合二维分箱器并输出 artifact |
| `optimal_binning_2d_transform` | `inputs.data`, `inputs.binner`; 可选 `metric` | 使用已拟合二维分箱器 |

拟合时可用 `inputs.y` 传入独立的一维目标，优先于表中的目标列。使用 CSV、Excel 或 Parquet 标签文件时可设置 `columns=["target"]`。`metric` 原样传给 hscredit。不要把默认 `indices` 解释为 WOE，也不要在没有明确请求时改为 `woe`。

下面展示复用可信分箱器的完整请求。请将示例中的制品路径替换为上一次拟合回执 `artifacts` 中的实际路径。

```json
{
  "version": "1",
  "operation": "optimal_binning_transform",
  "inputs": {
    "data": {"kind": "file", "path": "data/sample.xlsx", "sheet_name": "建模样本"},
    "binner": {"kind": "file", "path": "artifacts/binner.joblib", "trusted": true}
  },
  "parameters": {"metric": "indices"},
  "output": {"directory": "outputs", "name": "复用分箱规则"}
}
```

## 绘图

| operation | 输入形式 | 产物 |
|---|---|---|
| `bin_plot` | 原始 `inputs.data` 或预先计算的 `inputs.bin_table` | PNG/SVG，`result=true` 另附绘图用统计表 Excel |
| `bin_trend_plot` | DataFrame、特征、目标和日期/分组 | PNG/SVG |
| `bin_overdues_plot` | 原始逾期数据或 `inputs.bin_table` | PNG/SVG |
| `bin_2d_plot` | 原始数据或 `inputs.binner` | PNG/SVG |

图片格式由 `output.format` 选择，默认 `png`。显式 `anchor` 必须原样传递。输出路径由运行时注入，`parameters.save` 不允许使用。

## 输入边界

- Excel 使用 `sheet_name`；CSV 可使用 `encoding` 和 `separator`。
- Parquet 使用基础依赖 pyarrow。文件和内存 DataFrame 支持 `columns` 字段投影，`max_rows` 与 `max_frame_bytes` 超限时拒绝执行，文件另支持 `max_file_bytes`。
- `object_ref` 只在同进程 Python 调用中可用，不能由独立 CLI JSON 自行解析。
- Pickle/joblib 可能执行代码，未设置 `trusted=true` 时必须拒绝。可信制品可附加 `sha256` 校验，`metadata_policy` 可设为 `warn`、`strict` 或 `ignore`。

自定义标签使用 `target=列名/Series/ndarray/list/callable/{标签名: 数据或callable}`。CLI 可通过 `inputs.target` 或字典值 `{"input": "输入名"}` 引用对象；lambda 通过同进程 object_ref 提供，不执行代码字符串。`del_grey=True` 剔除非 0/1 值，否则按负样本 0 计算。旧 `target_col`、`dpd` 和逾期配置字典已移除。
