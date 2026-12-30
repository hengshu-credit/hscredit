# hsselect 操作

`selector_fit` 默认使用 `IVSelector`。完整的 24 种筛选器名见[请求定义](../schemas/request.schema.json)，包括基础、相关性、重要性、稳定性和组合筛选器。

## 组合筛选

```json
{
  "version": "1", "operation": "selector_fit",
  "inputs": {"data": {"kind": "file", "path": "examples/hscredit_yyp.xlsx"}},
  "parameters": {
    "features": ["衡枢鉴真分老客版", "近六个月非银多头机构数", "青云24"],
    "target": "FPD",
    "selector": "CompositeFeatureSelector",
    "selector_params": {
      "strategy": "sequential",
      "selectors": [
        {"component": "NullSelector", "params": {"threshold": 0.95}},
        {"component": "IVSelector", "params": {"threshold": 0.02}}
      ]
    }
  },
  "output": {"directory": "outputs", "name": "特征筛选"}
}
```

`strategy` 可选 `sequential` 或 `intersection`。支持构造器的 `include`、`exclude`、`force_drop`、`n_jobs` 等参数须放入 `selector_params`。估计器、分箱器、外部对照表可用 `{"input":"输入名"}` 引用。具体选项取决于筛选器。

## 逾期标签

按 MOB6 > 30 筛选时，在 `parameters` 中使用 `"overdue":["MOB6"],"dpds":[30]`。以下示例使用演示数据中的 MOB1。

```json
{
  "version": "1", "operation": "selector_fit",
  "inputs": {"data": {"kind": "file", "path": "examples/hscredit_yyp.xlsx"}},
  "parameters": {
    "selector": "IVSelector", "features": ["衡枢鉴真分老客版", "近六个月非银多头机构数", "青云24"],
    "overdue": ["MOB1"], "dpds": [7], "overdue_operator": ">", "handle_missing_target": "drop"
  },
  "output": {"directory": "outputs", "name": "逾期特征筛选"}
}
```

每次拟合使用一个逾期列和一个阈值，不能与 `target` 或 `inputs.y` 混用。支持 `>`、`>=`、`<`、`<=`，默认严格大于。缺失标签默认剔除，也可用 `positive`、`negative`、`raise`，`del_grey` 单独控制剔灰。筛选和输出使用有效样本，回执说明实际标签及样本数。候选集排除原逾期列、`target`、FPD、MOB 和 DPD 等标准结果列，其他贷后字段应在选列时排除。显式设置 `target_rm=false` 时保留生成的二分类标签。

## 无标签和目标列

只查缺失率时用 `{"selector":"NullSelector","features":["商品类别","青云24"]}` 作为 `parameters`，无须构造标签。训练监督筛选器时目标列名默认 `target`，可在 `parameters.target` 指定。`inputs.y` 接收同进程向量或单列文件，优先于表内目标列。不要把目标列包含在候选字段列表中。

默认只把选中特征写到 Excel。显式传入 `selector_params.target_rm=false` 可保留原表中已有的目标列。回执 `selected` 只列特征名，`report` 和 JSON 制品含“筛选汇总”和“筛选明细”。
