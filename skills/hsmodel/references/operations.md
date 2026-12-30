# hsmodel 操作

| 操作 | 输入与选项 | 默认产物 |
|---|---|---|
| `model_fit` | `inputs.data`，`model`、`model_params`、`fit_params`、`prediction_params` | 训练集预测 Excel、模型制品 |
| `model_predict` | `inputs.model`、`inputs.data`，`method` 默认 `predict_proba`，也可用模型支持的 `predict` 或 `predict_score` | 预测 Excel |
| `model_evaluate` | 已训练模型、数据与目标，可传 `report_params` | 模型评估 Excel |
| `compare_models` | `models` 映射、训练数据与目标，可另传含目标列的 `inputs.test` | 模型对比 Excel |
| `model_tune` | 训练数据与目标，`model_type`、`n_trials`、`metric`、`search_space` 等 | 调参历史 Excel、调参器和最佳模型两份制品 |
| `model_calibrate` | 已训练模型、校准数据与目标，`method` 默认 `platt`，可传 `calibrator_params` | 校准概率 Excel、校准模型制品 |
| `model_explain` | 已训练模型、数据，`importance_type`、`top_n`、`normalize` | 解释表 Excel |
| `component_create` | `component` 及 `params` | 组件制品、描述 JSON |
| `loss_info` | `loss` 及 `params`，默认 `FocalLoss` | 同组件创建，附名称与类名摘要 |

## 训练与推理

```json
{
  "version": "1", "operation": "model_fit",
  "inputs": {"data": {"kind": "file", "path": "examples/hscredit_yyp.xlsx"}},
  "parameters": {
    "model": "LogisticRegression", "model_params": {"max_iter": 300},
    "target": "FPD", "features": ["衡枢鉴真分老客版", "近六个月非银多头机构数", "青云24"]
  },
  "output": {"directory": "outputs", "name": "信贷模型"}
}
```

训练默认保存模型并调用支持的 `predict`、`predict_proba`。用 `save_model`、`predict`、`predict_proba` 分别关闭。评分卡 `ScoreCard` 和 `RoundScoreCard` 拟合须显式传 `fit_params.input_type` 为 `raw` 或 `woe`。可选模型见[请求定义](../schemas/request.schema.json)。隔离模式会按训练或调参所选模型准备 Boosting 扩展。可在技能目录运行 `python scripts/run.py --prepare --boost --tune` 预建完整的 Boosting 调参环境。

后续操作使用回执中的模型制品路径，或在同进程直接传模型对象。模型比较示例采用同进程对象，`lr` 与 `rf` 均须已拟合。

```json
{
  "version": "1", "operation": "compare_models",
  "inputs": {
    "data": {"kind": "object_ref", "ref": "train"},
    "lr": {"kind": "object_ref", "ref": "lr"},
    "rf": {"kind": "object_ref", "ref": "rf"}
  },
  "parameters": {
    "models": {"逻辑回归": {"input": "lr"}, "随机森林": {"input": "rf"}},
    "target": "FPD", "features": ["衡枢鉴真分老客版", "近六个月非银多头机构数", "青云24"]
  },
  "environment": {"mode": "current", "install_missing": false},
  "output": {"directory": "outputs", "name": "模型对比"}
}
```

## 调参

`model_tune` 需要 `tune` 依赖组。默认 `tuner="AutoTuner"`、`model_type="lr"`、`n_trials=10`。指定 `tuner="ModelTuner"` 时用 `model` 选择模型。`tuner_params` 可配置 `cv`、`random_state` 和保留策略，精简保留时无法读取已释放的逐折模型。

本操作使用内存 Study，不接受 `storage`、`artifact_dir`、`retention="disk"` 或恢复已有调参器。持久化研究请在 Python 或 Notebook 中设置存储，再使用独立命令 `hscredit dashboard sqlite:///hscredit.db` 查看看板。
