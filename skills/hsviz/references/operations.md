# hsviz 操作

`plot` 支持的绘图名见[请求定义](../schemas/request.schema.json)。`anchor`、`figsize`、`title`、`dpi` 等选项以所选绘图函数的签名为准。使用 `output.directory`、`output.name` 和 `output.format`，不传 `save` 或 `save_dir`。

## 从同一份数据取两列绘制 ROC

```json
{
  "version": "1", "operation": "plot",
  "inputs": {"data": {"kind":"file","path":"examples/hscredit_yyp.xlsx"}},
  "parameters": {"plot":"roc_plot","kwargs":{"y_true":"FPD","y_score":"衡枢鉴真分老客版","show_auc":true}},
  "output": {"directory":"outputs","name":"评分ROC","format":"png"}
}
```

也可分别提供 `inputs.y_true` 和 `inputs.y_score`，每个输入为一维对象或单列文件。多列源文件可在输入配置中用 `columns` 选择一列。KS 图用 `score` 与 `target`。`hist_plot` 支持单列 `inputs.score`，也可传 `inputs.data` 并在 `kwargs.score` 指定列名。

## 多特征、模型及交互图

- 批量趋势使用 `inputs.data`，将 `parameters` 设为 `{"plot":"batch_bin_trend_plot","kwargs":{"features":["衡枢鉴真分老客版","近六个月非银多头机构数","青云24"],"target":"FPD","date":"放款时间","freq":"M","max_features":3}}`。每个入选字段输出一个文件。
- `plot_model_feature_importance` 使用 `inputs.model`、`inputs.X`。分标签解释时传 `inputs.y`，选择 `importance_source="shap"` 时按平均绝对贡献排序。
- `plot_model_sample_shap` 使用 `inputs.model`、`inputs.sample`、`inputs.background_data`。样本需符合单样本结构，`prediction_method` 和 `class_index` 指定解释的模型输出。正贡献表示提高所解释的预测量。
- `plot_tree`、`plot_graph` 和 `plot_embeddings` 默认导出静态图。选择 `kwargs.backend="pyecharts"` 或直接用 `plot_tree_pyecharts` 时，输出格式为 `html`。模型、图对象及树对象须符合对应函数的输入要求，所选后端需有相应依赖。

模型文件仅在来源确认可信后传 `trusted=true`。同进程对象用 `object_ref` 并设置 `environment.mode="current"`。
