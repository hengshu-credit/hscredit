# hsreport 操作参考

## 工作簿输出与章节校验

报告保存位置统一由 `output.directory` 与 `output.name` 管理，运行时通过公开 API 的 `save` 参数写入暂存文件。不要在 `parameters` 中传入 `save`、`excel_path`、`excel_writer` 或 `output_dir`。报告工作表使用 `sheet`；文件输入的 Excel 页选择仍使用 `inputs.*.sheet_name`。

默认条件格式按指标取色：样本占比、金额占比、通过率使用黄绿，规则命中率与坏样本率使用珊瑚红。显式 `condition_color` 优先。将所有逾期字段、阈值和数据集放入同一次请求，保留各标签独立有效样本口径。

在 `artifacts` 中按 `type="excel"` 取工作簿，`summary.sheets` 给出发布前重新打开确认的工作表名。特征和模型报告均支持 `return_result=true` 与 `mode="strict"` 或 `"best_effort"`，具体执行情况见 `summary.mode`、`summary.complete`、`summary.sections` 及 `warnings`。严格模式下必需章节失败会阻止发布。模型报告还支持 `transactional=true`，同一次交付中包含报告状态 JSON。

## auto_feature_analysis

需要 `inputs.data`。常用参数包括 `features`、`target`、`overdue`、`dpds`、`date`、`amount`、`feature_map`、`pictures`、`bin_params`、`condition_color` 和并行配置。同一份报告的所有特征放入一个 `features` 列表。

```json
{
  "version": "1",
  "operation": "auto_feature_analysis",
  "inputs": {
    "data": {"kind": "file", "path": "data/sample.xlsx", "sheet_name": "建模样本"}
  },
  "parameters": {
    "features": ["score", "age"],
    "target": "target",
    "date": "apply_date",
    "amount": "amount",
    "n_jobs": 1
  },
  "output": {"directory": "outputs", "name": "特征分析报告", "overwrite": false},
  "environment": {"mode": "isolated", "reuse": true}
}
```

产物是 Excel；报告生成的独立 PNG/SVG 也进入 manifest。

多标签逾期分析使用一次 `auto_feature_analysis` 请求：`overdue` 和 `dpds` 都使用列表，报告按两者的全部组合展开字段分析，并只生成一个 Excel。不要按单个逾期字段或单个阈值拆分请求。运行结果的 `summary.label_combinations` 返回实际组合，`summary.feature_summary` 返回“变量综合统计”关键列的受限预览。

`overdue_operator` 支持 `>`、`>=`、`<`、`<=`。`auto_feature_analysis` 的显式比较符优先于 `bin_params`，缺省为 `>`，最终值记录于 `summary.overdue_operator`。`del_grey=True` 时，`>` 剔除 `(0, dpd]`，`>=` 剔除 `(0, dpd)`，`<`、`<=` 不剔灰。

`summary.label_combinations` 返回规范化并去重后的实际阈值组合。“变量综合统计”及单标签图形使用第一个标签，开启剔灰时均基于该标签的有效样本；各标签分箱及样本分布独立剔灰。

## auto_model_report

需要 `inputs.model`，并在 `inputs` 中提供一个或多个数据集。`parameters.datasets` 的值是 `inputs` 键。每个键可指向文件、DataFrame 或同进程的 `(X, y)`。按需使用 `include_sample_records=false` 排除订单示例，用 `explain_config` 配置模型解释。字段信息表可通过 `feature_info={"input":"字段信息"}` 引用单独的输入表。

```json
{
  "version": "1",
  "operation": "auto_model_report",
  "inputs": {
    "model": {"kind": "file", "path": "artifacts/model.joblib", "trusted": true},
    "train": {"kind": "file", "path": "data/train.parquet"},
    "test": {"kind": "file", "path": "data/test.parquet"}
  },
  "parameters": {
    "datasets": {"训练集": "train", "测试集": "test"},
    "target": "target",
    "with_plots": true,
    "verbose": false,
    "n_jobs": 1
  },
  "output": {"directory": "outputs", "name": "模型分析报告", "overwrite": false},
  "environment": {"mode": "isolated", "reuse": true}
}
```

`target` 与 `overdue+dpds` 互斥；模型报告显式 `y` 保留优先级。不要在 Skill 层重新生成预测或标签。

通过逾期配置生成标签时，摘要返回 `overdue_operator`、`label_combinations` 和 `label_datasets`。比较符取模型报告的最终配置，比较符由独立参数指定，`target` 字典仅用于自定义标签；`label_datasets` 只包含实际生成逾期标签的数据集，排除显式提供外部 `y` 的数据集。

## swap_out_report

需要 `inputs.data` 和 `parameters.rules`。规则可用表达式字符串、`{"expr":"score < 560","name":"低分"}` 配置或 `{"input":"r"}` 引用同进程的 Rule 对象。多条规则放进一个列表，可另用 `prior_rules` 指定先验规则。

传入 `overdue + dpds` 时，`overdue_operator` 默认为 `>`；运行摘要通过 `overdue_operator` 和 `label_combinations` 记录实际标签定义。

```json
{
  "version": "1",
  "operation": "swap_out_report",
  "inputs": {
    "data": {"kind": "file", "path": "data/strategy.csv"}
  },
  "parameters": {
    "rules": ["score < 560", "age < 25"],
    "target": "target",
    "features": ["score", "age"],
    "amount": "amount",
    "date": "apply_date",
    "methods": "quantile",
    "n_jobs": 1
  },
  "output": {"directory": "outputs", "name": "策略迭代报告", "overwrite": false},
  "environment": {"mode": "isolated", "reuse": true}
}
```

默认同时生成“策略迭代”和“变量分箱”工作表。使用 `sheet` 自定义策略页名时以回执中的实际工作表为准。

## 安全边界

- Pickle/joblib 模型必须 `trusted=true`，可附加 `sha256` 校验和 `metadata_policy` 元数据检查策略。
- DataFrame 输入支持 `columns`、`max_rows` 和 `max_frame_bytes`，文件另支持 `max_file_bytes`。超限会报错，不能用于抽样。独立文件提供标签时，用 `columns` 选择一列，并保证与分析数据逐行对应。
- 输出参数不允许出现在 `parameters`。
- 请求不能指定安装包、包索引、Git URL、Python 文件或 shell 命令。
- 大表只返回摘要和受限预览，完整结果留在 Excel。

自定义标签使用 `target=列名/Series/ndarray/list/callable/{标签名: 数据或callable}`。CLI 可通过 `inputs.target` 或字典值 `{"input": "输入名"}` 引用对象；lambda 通过同进程 object_ref 提供，不执行代码字符串。`del_grey=True` 剔除非 0/1 值，否则按负样本 0 计算。旧 `target_col`、`dpd` 和逾期配置字典已移除。
